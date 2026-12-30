"""Current journey CSV validator, metrics calculator, and rule-based Q&A.

Never invents missing values. All numbers are calculated in Python.
Keeps existing Qwen routing completely untouched.
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import lightgbm as lgb

from clean_uds import clean_uds_frame_causal

_JOURNEY_ROUTER = None
_JOURNEY_ROUTER_LOADED = False
_CONF_CUT = 0.22


def _predict_journey_category(q: str) -> tuple[str | None, float]:
    """Use the separate offline multilingual router if present; else (None, 0.0)."""
    global _JOURNEY_ROUTER, _JOURNEY_ROUTER_LOADED
    if not _JOURNEY_ROUTER_LOADED:
        _JOURNEY_ROUTER_LOADED = True
        p = Path("journey_router/model.joblib")
        if p.exists():
            import joblib
            _JOURNEY_ROUTER = joblib.load(p)
    if _JOURNEY_ROUTER is None:
        return None, 0.0
    probs = _JOURNEY_ROUTER.predict_proba([q.lower()])[0]
    idx = int(probs.argmax())
    return str(_JOURNEY_ROUTER.classes_[idx]), float(probs[idx])

ALLOWED_CARS = {
    "bmw_i3": "BMW i3",
    "vw_id3": "VW ID.3",
    "cupra_born": "CUPRA Born",
}
NUMERIC_COLS = [
    "t",
    "velocity",
    "battery_voltage",
    "battery_current",
    "battery_temperature",
    "hv_battery_temp_inlet",
    "hv_battery_temp_outlet",
    "hv_soc",
    "ambient_air_temp",
]
EXPECTED_UNITS = {
    "t": "elapsed seconds (s)",
    "velocity": "km/h",
    "battery_voltage": "V",
    "battery_current": "A (negative = discharging)",
    "battery_temperature": "°C",
    "hv_battery_temp_inlet": "°C",
    "hv_battery_temp_outlet": "°C",
    "hv_soc": "% (0–100)",
    "ambient_air_temp": "°C",
}


def load_and_validate_csv(file_or_path) -> tuple[pd.DataFrame | None, list[str], dict]:
    """Validate uploaded CSV. Returns (df_or_None, errors, info)."""
    errors: list[str] = []
    info: dict = {}
    try:
        df = pd.read_csv(file_or_path)
    except Exception as exc:
        return None, [f"Could not read CSV: {exc}"], info

    if df.empty:
        return None, ["Uploaded CSV is empty."], info
    df.columns = [str(c).strip() for c in df.columns]
    if "t" not in df.columns:
        return None, ["Missing required timestamp column `t` (elapsed seconds)."], info

    known = [c for c in NUMERIC_COLS if c in df.columns]
    for col in known:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df["t"].isna().any():
        errors.append("Column `t` contains non-numeric or missing timestamps.")
        df = df.dropna(subset=["t"])
    if df.empty:
        return None, errors or ["No valid timestamp rows found."], info

    if df["t"].duplicated().any():
        n_dup = int(df["t"].duplicated().sum())
        errors.append(f"Found {n_dup} duplicate timestamp(s) in `t`; keeping first occurrence.")
        df = df.drop_duplicates(subset=["t"], keep="first")

    df = df.sort_values("t").reset_index(drop=True)
    if len(df) < 2:
        info["rows"] = len(df)
        info["duration_s"] = 0.0
        info["median_dt_s"] = None
        info["gaps"] = 0
        info["present_cols"] = known
        return df, errors + ["Trip is very short (fewer than 2 rows); rate-based metrics are unavailable."], info

    dt = df["t"].diff().dropna()
    med_dt = float(dt.median())
    n_gaps = int((dt > med_dt * 2.5).sum()) if med_dt > 0 else 0
    if med_dt <= 0:
        errors.append("Timestamps in `t` do not increase strictly.")
    if n_gaps:
        errors.append(f"Detected {n_gaps} time gap(s) larger than 2.5x the median step ({med_dt:.1f} s).")

    if "hv_soc" in df.columns:
        bad_soc = ((df["hv_soc"] < 0) | (df["hv_soc"] > 100)).sum()
        if bad_soc:
            errors.append(f"Column `hv_soc` has {int(bad_soc)} value(s) outside 0–100%.")

    info = {
        "rows": len(df),
        "duration_s": float(df["t"].max() - df["t"].min()),
        "median_dt_s": med_dt,
        "gaps": n_gaps,
        "present_cols": known,
    }
    return df, errors, info


def _temp_col(df: pd.DataFrame) -> str | None:
    if "battery_temperature" in df.columns and df["battery_temperature"].notna().any():
        return "battery_temperature"
    if "hv_battery_temp_inlet" in df.columns and df["hv_battery_temp_inlet"].notna().any():
        return "hv_battery_temp_inlet"
    return None


def _cleaned_temp(df: pd.DataFrame, col: str) -> pd.Series:
    if col == "hv_battery_temp_inlet":
        tmp = df.copy()
        if "trip" not in tmp.columns:
            tmp["trip"] = "uploaded"
        cleaned, _ = clean_uds_frame_causal(tmp, cols=(col,))
        return cleaned[col]
    return df[col]


def compute_summary(df: pd.DataFrame, car_model: str) -> dict:
    dt = df["t"].diff().fillna(0).clip(lower=0)
    duration_s = float(df["t"].max() - df["t"].min()) if len(df) >= 2 else 0.0
    out: dict = {"duration_s": duration_s, "rows": len(df)}

    if "velocity" in df.columns and df["velocity"].notna().any():
        v = df["velocity"].fillna(0)
        out["distance_km"] = float((v * dt / 3600.0).sum())
        out["avg_speed_kmh"] = float(df["velocity"].mean())
        out["top_speed_kmh"] = float(df["velocity"].max())
    else:
        out["distance_km"] = out["avg_speed_kmh"] = out["top_speed_kmh"] = None

    # Energy (only when both voltage and current exist; BMW sign: negative = discharging)
    has_vi = (
        car_model == "bmw_i3"
        and "battery_voltage" in df.columns
        and "battery_current" in df.columns
        and df["battery_voltage"].notna().any()
        and df["battery_current"].notna().any()
    )
    if has_vi:
        power_kw = df["battery_voltage"] * df["battery_current"] / 1000.0
        net_kwh = float((-power_kw.fillna(0) * dt / 3600.0).sum())
        out["energy_kwh"] = net_kwh
        out["consumption_kwh_per_km"] = (
            net_kwh / out["distance_km"] if (out["distance_km"] and out["distance_km"] > 0) else None
        )
    else:
        out["energy_kwh"] = out["consumption_kwh_per_km"] = None

    if car_model != "bmw_i3" and "hv_soc" in df.columns and df["hv_soc"].notna().any():
        out["soc_now"] = float(df["hv_soc"].dropna().iloc[-1])
        out["soc_start"] = float(df["hv_soc"].dropna().iloc[0])
    else:
        out["soc_now"] = out["soc_start"] = None

    tcol = _temp_col(df)
    if tcol:
        ts = _cleaned_temp(df, tcol).dropna()
        if len(ts):
            out["temp_col"] = tcol
            out["temp_start"] = float(ts.iloc[0])
            out["temp_end"] = float(ts.iloc[-1])
            out["temp_min"] = float(ts.min())
            out["temp_max"] = float(ts.max())
            out["temp_delta"] = float(ts.iloc[-1] - ts.iloc[0])
    return out


def detect_unusual_readings(df: pd.DataFrame) -> list[str]:
    """Label unusual readings as possible issues (never diagnoses)."""
    flags: list[str] = []
    tcol = _temp_col(df)
    if tcol:
        raw_t = df[tcol].dropna()
        bad_range = int(((raw_t < -40) | (raw_t > 100)).sum())
        if bad_range:
            flags.append(f"Possible sensor glitch: {bad_range} `{tcol}` reading(s) outside -40 to 100 °C.")
        cleaned = _cleaned_temp(df, tcol)
        n_jump = int((cleaned.isna() & df[tcol].notna()).sum()) - bad_range
        if n_jump > 0:
            flags.append(f"Possible dropout/jump: {n_jump} `{tcol}` reading(s) masked by causal cleaner.")
    if "battery_voltage" in df.columns and df["battery_voltage"].notna().any():
        v = df["battery_voltage"].dropna()
        zeros = int((v == 0).sum())
        if zeros:
            flags.append(f"Possible voltage dropout: {zeros} reading(s) at 0 V.")
        # Do NOT apply flatline voltage rule when battery_current is missing
        if "battery_current" in df.columns and df["battery_current"].notna().sum() >= 2:
            curr = df["battery_current"].dropna()
            if len(v) >= 5 and v.min() > 0 and v.min() == v.max() and curr.max() > curr.min():
                flags.append("Possible stuck voltage sensor: constant voltage while current changes.")
    return flags


def estimate_remaining(df: pd.DataFrame, car_model: str) -> dict:
    """Estimate 10-min SoC drop and extrapolate remaining time/range.

    Strictly labeled as extrapolations not validated down to 0% SoC.
    Returns an explicit reason if no estimate is possible.
    """
    if car_model == "bmw_i3":
        return {"ok": False, "reason": "Not available for BMW i3 (this dataset has no state of charge / SoC column)."}
    if "hv_soc" not in df.columns or df["hv_soc"].notna().sum() < 2:
        return {"ok": False, "reason": "Missing column `hv_soc` (state of charge) or fewer than 2 valid readings."}
    if len(df) < 2:
        return {"ok": False, "reason": "Trip is too short to compute a drain rate."}

    soc_valid = df.dropna(subset=["hv_soc"])
    elapsed_min = float(soc_valid["t"].iloc[-1] - soc_valid["t"].iloc[0]) / 60.0
    if elapsed_min <= 0:
        return {"ok": False, "reason": "Elapsed time must be greater than 0."}

    soc_now = float(soc_valid["hv_soc"].iloc[-1])
    soc_drop = float(soc_valid["hv_soc"].iloc[0] - soc_now)
    avg_speed = float(df["velocity"].mean()) if ("velocity" in df.columns and df["velocity"].notna().any()) else None
    if avg_speed is not None and avg_speed <= 1.0:
        return {"ok": False, "reason": "Vehicle appears stopped (average speed <= 1 km/h). No driving range/time estimate is possible."}
    if soc_drop <= 0:
        return {"ok": False, "reason": "Battery SoC is not falling over the uploaded journey (charging or flat). No drain estimate is possible."}

    rate_pct_per_min = soc_drop / elapsed_min
    rem_min = soc_now / rate_pct_per_min
    rem_km = (rem_min / 60.0) * avg_speed if avg_speed is not None else None

    metrics_path = Path("results_remaining/metrics.json")
    test_err = None
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        test_err = {
            "baseline_mae_pct": m["baseline_recent_rate_mae_pct"],
            "lgb_mae_pct": m["lightgbm_mae_pct"],
            "winner": m["winner"],
            "test_trips": m["test_trips"],
        }

    return {
        "ok": True,
        "soc_now": soc_now,
        "rate_pct_per_min": rate_pct_per_min,
        "est_drop_10m_pct": rate_pct_per_min * 10.0,
        "est_remaining_min": rem_min,
        "est_remaining_km": rem_km,
        "test_err": test_err,
        "note": "Extrapolation only — not validated down to 0% SoC (no training trips reached 0%).",
    }


def _forecast_30s(df: pd.DataFrame, car_model: str, target: str) -> str:
    if target == "power":
        if car_model != "bmw_i3":
            return "30-second power forecast is not available for VW ID.3 or CUPRA Born (missing `battery_current`)."
        req = ["velocity", "battery_temperature"]
        missing = [c for c in req if c not in df.columns or df[c].isna().all()]
        if missing:
            return f"Cannot forecast power — missing column(s): {', '.join(missing)}."
        d = df.copy()
        d["velocity_avg"] = d["velocity"].rolling(10, min_periods=1).mean()
        d["battery_temperature_avg"] = d["battery_temperature"].rolling(10, min_periods=1).mean()
        m = lgb.Booster(model_file="results/batt_power_kw/42/lgb_model.txt")
        row = d.iloc[[-1]]
        cur = float(df["battery_voltage"].iloc[-1] * df["battery_current"].iloc[-1] / 1000.0) if ("battery_voltage" in df.columns and "battery_current" in df.columns) else None
        if cur is None:
            return "Cannot forecast power — missing `battery_voltage` or `battery_current`."
        pred = cur + float(m.predict(row[m.feature_name()], num_threads=1)[0])
        return f"30-second battery power forecast (BMW LightGBM): {pred:.2f} kW (current: {cur:.2f} kW)."

    # Temperature forecast
    if car_model == "bmw_i3":
        req = ["velocity", "battery_temperature", "battery_voltage", "battery_current"]
        missing = [c for c in req if c not in df.columns or df[c].isna().all()]
        if missing:
            return f"Cannot forecast temperature — missing column(s): {', '.join(missing)}."
        d = df.copy()
        d["batt_power_kw"] = d["battery_voltage"] * d["battery_current"] / 1000.0
        for col in ["battery_temperature", "velocity", "batt_power_kw"]:
            d[col + "_avg"] = d[col].rolling(10, min_periods=1).mean()
        m = lgb.Booster(model_file="results/battery_temperature/42/lgb_model.txt")
        row = d.iloc[[-1]]
        cur = float(row["battery_temperature"].iloc[0])
        pred = cur + float(m.predict(row[m.feature_name()], num_threads=1)[0])
        return f"30-second battery temperature forecast (BMW LightGBM): {pred:.3f} °C (current: {cur:.3f} °C)."

    req = ["velocity", "battery_voltage", "hv_battery_temp_inlet", "hv_battery_temp_outlet", "hv_soc", "ambient_air_temp"]
    missing = [c for c in req if c not in df.columns or df[c].isna().all()]
    if missing:
        return f"Cannot forecast temperature — missing column(s): {', '.join(missing)}."
    d = df.copy()
    d["velocity_avg"] = d["velocity"].rolling(2, min_periods=1).mean()
    m = lgb.Booster(model_file=f"results_uds/{car_model}/42/lgb_model.txt")
    row = d.iloc[[-1]]
    cur = float(row["hv_battery_temp_inlet"].iloc[0])
    pred = cur + float(m.predict(row[m.feature_name()], num_threads=1)[0])
    return f"30-second battery inlet temperature forecast ({ALLOWED_CARS[car_model]} LightGBM): {pred:.3f} °C (current: {cur:.3f} °C)."


def _fmt_time(minutes: float) -> str:
    if minutes >= 60:
        hrs = minutes / 60.0
        return f"about {hrs:.1f} more hours"
    return f"about {minutes:.0f} more minutes"


def answer_journey_structured(df: pd.DataFrame, question: str, car_model: str) -> tuple[str, str]:
    """Return (short_everyday_answer, technical_details) for the uploaded journey."""
    q = question.strip().lower()
    if not q:
        return "", ""
    s = compute_summary(df, car_model)

    if re.search(r"\b(?:how many more (?:km|kilometers?)|remaining range|range left|km left|how far.*left)\b", q):
        est = estimate_remaining(df, car_model)
        if not est["ok"]:
            if car_model == "bmw_i3":
                return (
                    "I can't work out remaining range because this BMW i3 file has no battery percentage data.",
                    "Missing `hv_soc` column (not present in BMW i3 dataset). Estimates are not tested down to 0% battery.",
                )
            return (
                "I can't estimate remaining range right now.",
                f"{est['reason']} Estimates are not tested down to 0% battery.",
            )
        if est["est_remaining_km"] is None:
            return (
                "I can't work out remaining range because this file has no speed data.",
                "Missing `velocity` column. Estimates are not tested down to 0% battery.",
            )
        details = (
            f"SoC: {est['soc_now']:.1f}%, drain rate: {est['rate_pct_per_min']:.3f}%/min. "
            f"Extrapolation only — not tested down to 0% battery."
        )
        if est["test_err"]:
            e = est["test_err"]
            details += (
                f" 10-min SoC drop test MAE: recent-rate baseline {e['baseline_mae_pct']:.2f}% "
                f"vs LightGBM {e['lgb_mae_pct']:.2f}% ({e['test_trips']} held-out trips)."
            )
        return f"You have about {est['est_remaining_km']:.0f} km left. This is a rough estimate.", details

    if re.search(r"\b(?:how long.*battery|remaining.*time|time left|battery last|last.*battery)\b", q):
        est = estimate_remaining(df, car_model)
        if not est["ok"]:
            if car_model == "bmw_i3":
                return (
                    "I can't work out how long the battery will last because this BMW i3 file has no battery percentage data.",
                    "Missing `hv_soc` column (not present in BMW i3 dataset). Estimates are not tested down to 0% battery.",
                )
            return (
                "I can't estimate how long the battery will last right now.",
                f"{est['reason']} Estimates are not tested down to 0% battery.",
            )
        details = (
            f"SoC: {est['soc_now']:.1f}%, drain rate: {est['rate_pct_per_min']:.3f}%/min. "
            f"Extrapolation only — not tested down to 0% battery."
        )
        if est["test_err"]:
            e = est["test_err"]
            details += (
                f" 10-min SoC drop test MAE: recent-rate baseline {e['baseline_mae_pct']:.2f}% "
                f"vs LightGBM {e['lgb_mae_pct']:.2f}% ({e['test_trips']} held-out trips)."
            )
        return f"You can drive for {_fmt_time(est['est_remaining_min'])}. This is a rough estimate.", details

    if re.search(r"\b(?:distance|how far)\b", q):
        if s["distance_km"] is None:
            return "I can't work out distance because this file has no speed data.", "Missing `velocity` column."
        return f"You've driven {s['distance_km']:.1f} km.", "Calculated from speed integrated over elapsed time `t`."

    if re.search(r"\b(?:duration|how long)\b", q):
        mins = s["duration_s"] / 60.0
        return f"This trip lasted about {mins:.0f} minutes.", f"Elapsed time from `t`: {s['duration_s']:.0f} s."

    if re.search(r"\b(?:speed|fast)\b", q):
        if s["avg_speed_kmh"] is None:
            return "I can't work out speed because this file has no speed data.", "Missing `velocity` column."
        return (
            f"Your average speed was {s['avg_speed_kmh']:.0f} km/h and your top speed was {s['top_speed_kmh']:.0f} km/h.",
            "Computed from `velocity` mean and max.",
        )

    if re.search(r"\b(?:energy|consumption|kwh)\b", q):
        if car_model != "bmw_i3":
            return (
                "I can't work out energy used because this file has no battery current data.",
                f"Missing `battery_current` for {ALLOWED_CARS[car_model]}.",
            )
        if s["energy_kwh"] is None:
            return (
                "I can't work out energy used because this file is missing voltage or current data.",
                "Requires `battery_voltage` and `battery_current`.",
            )
        cons = f"{s['consumption_kwh_per_km']:.3f} kWh/km" if s["consumption_kwh_per_km"] is not None else "unavailable"
        return (
            f"You've used {s['energy_kwh']:.2f} kWh.",
            f"Net discharge (negative `battery_current` = discharging). Average consumption: {cons}.",
        )

    if re.search(r"\b(?:battery level|soc|charge)\b", q):
        if car_model == "bmw_i3":
            return (
                "I can't show the battery percentage because this BMW i3 file doesn't include it.",
                "Missing `hv_soc` column.",
            )
        if s["soc_now"] is None:
            return "I can't show the battery percentage because it's missing from this file.", "Missing `hv_soc` column."
        return f"Battery: {s['soc_now']:.0f}%.", f"Latest `hv_soc`: {s['soc_now']:.1f}% (started at {s['soc_start']:.1f}%)."

    if re.search(r"\b(?:predict|forecast)\b.*\b(?:power|kw)\b", q):
        txt = _forecast_30s(df, car_model, "power")
        return txt, "30-second forecast using the existing BMW LightGBM model."

    if re.search(r"\b(?:predict|forecast)\b.*\b(?:temp|temperature)\b", q):
        txt = _forecast_30s(df, car_model, "temperature")
        return txt, f"30-second forecast using the LightGBM model for {ALLOWED_CARS[car_model]}."

    if re.search(r"\b(?:temp|temperature)\b", q):
        if "temp_start" not in s:
            return "I can't show the temperature because this file has no temperature data.", "Missing `battery_temperature` or `hv_battery_temp_inlet`."
        return (
            f"Battery temperature went from {s['temp_start']:.1f} °C to {s['temp_end']:.1f} °C.",
            f"Column `{s['temp_col']}` (range {s['temp_min']:.1f}–{s['temp_max']:.1f} °C, change {s['temp_delta']:+.1f} °C).",
        )

    if re.search(r"\b(?:unusual|fault|issue|anomal|problem|warning)\b", q):
        flags = detect_unusual_readings(df)
        if not flags:
            return "Everything looks normal in the basic checks.", "Not a diagnosis. Flatline voltage rule is only applied when current is present."
        return "I spotted a few possible issues to check (not a diagnosis).", "\n".join(f"- {f}" for f in flags)

    # Multilingual trained router fallback (no non-English text is blocked)
    cat, conf = _predict_journey_category(q)
    if cat is not None and conf < _CONF_CUT:
        return (
            "I'm not sure what you meant. Could you ask about remaining time, remaining distance, battery level, speed, temperature, energy, or unusual readings?",
            f"Journey router confidence {conf:.2f} below threshold {_CONF_CUT:.2f}.",
        )
    cat_to_query = {
        "remaining_time": "how long will battery last",
        "remaining_distance": "how many more km will it run",
        "battery_level": "battery level",
        "distance_covered": "distance covered",
        "avg_speed": "average speed",
        "top_speed": "top speed",
        "temp_trend": "temperature trend",
        "temp_forecast": "forecast temperature",
        "unusual_readings": "unusual readings",
        "energy_used": "energy used",
    }
    if cat == "unsupported":
        return (
            "I can't help with that request. I can only answer read-only questions about your uploaded trip.",
            f"Classified as `unsupported` (confidence {conf:.2f}).",
        )
    if cat in cat_to_query:
        main, det = answer_journey_structured(df, cat_to_query[cat], car_model)
        return main, f"Router: `{cat}` (confidence {conf:.2f}). {det}"

    return (
        "Try asking about distance, speed, battery percentage, energy used, temperature, remaining time, remaining range, or unusual readings.",
        "Rule-based fallback (journey router file not found or unmatched).",
    )


def answer_journey(df: pd.DataFrame, question: str, car_model: str) -> str:
    """Short plain-English answer for the uploaded current journey CSV."""
    main, _ = answer_journey_structured(df, question, car_model)
    return main
