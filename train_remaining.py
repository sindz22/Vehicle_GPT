"""Train & evaluate 10-minute SoC drop predictor on VW ID.3 and CUPRA Born.

Whole-trip split (70/15/15, seed 42). Strictly causal features (past data only).
Compares LightGBM against the recent-drain-rate baseline (last 5 minutes scaled
to 10 minutes). Never creates time-to-empty or range-to-empty labels because
zero trips reach 0% SoC.
"""

import json
import sqlite3
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZON_STEPS = 120  # 120 * 5 s = 600 s = 10 min
LOOKBACK_STEPS = 60  # 60 * 5 s = 300 s = 5 min (past only)
FEATURES = [
    "hv_soc",
    "velocity",
    "vel_mean_5m",
    "past_soc_drop_5m",
    "hv_battery_temp_inlet",
    "ambient_air_temp",
]


def prepare_trip(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("t").copy()
    # Clean extreme temp glitches causally (past/current only)
    g.loc[(g["hv_battery_temp_inlet"] < -40) | (g["hv_battery_temp_inlet"] > 100), "hv_battery_temp_inlet"] = np.nan
    g["vel_mean_5m"] = g["velocity"].rolling(LOOKBACK_STEPS, min_periods=1).mean()
    # Past 5-min SoC drop (positive = battery draining)
    g["past_soc_drop_5m"] = g["hv_soc"].shift(LOOKBACK_STEPS) - g["hv_soc"]
    # Target: SoC drop over next 10 min (positive = battery draining)
    g["future_soc"] = g["hv_soc"].shift(-HORIZON_STEPS)
    g["future_t"] = g["t"].shift(-HORIZON_STEPS)
    g["target_drop_10m"] = g["hv_soc"] - g["future_soc"]
    # Keep only exact 600 s horizon within the same trip and non-negative moving segments
    valid = (
        (g["future_t"] - g["t"] == HORIZON_STEPS * 5)
        & g[FEATURES + ["target_drop_10m"]].notna().all(axis=1)
        & (g["target_drop_10m"] >= 0)  # exclude charging segments
    )
    return g[valid].reset_index(drop=True)


def main():
    out = Path("results_remaining")
    out.mkdir(exist_ok=True)
    con = sqlite3.connect(Path("vehicle.db").resolve().as_uri() + "?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT trip, vehicle, t, velocity, hv_soc, hv_battery_temp_inlet, ambient_air_temp "
        "FROM samples WHERE vehicle IN ('vw_id3', 'cupra_born') ORDER BY trip, t",
        con,
    )
    con.close()

    prepared = pd.concat([prepare_trip(g) for _, g in df.groupby("trip", sort=False)], ignore_index=True)
    # Require trips with at least 12 usable points and some driving
    trip_counts = prepared.groupby("trip")["velocity"].agg(["count", "max"])
    usable_trips = sorted(trip_counts[(trip_counts["count"] >= 12) & (trip_counts["max"] > 5)].index)
    prepared = prepared[prepared["trip"].isin(usable_trips)].reset_index(drop=True)

    rng = np.random.default_rng(42)
    shuffled = usable_trips.copy()
    rng.shuffle(shuffled)
    a = int(0.7 * len(shuffled))
    b = int(0.85 * len(shuffled))
    tr_t, va_t, te_t = shuffled[:a], shuffled[a:b], shuffled[b:]

    tr = prepared[prepared["trip"].isin(tr_t)]
    va = prepared[prepared["trip"].isin(va_t)]
    te = prepared[prepared["trip"].isin(te_t)]

    # Baseline: recent 5-min drain rate scaled to 10 min (clamped >= 0)
    base_pred = np.maximum(0.0, te["past_soc_drop_5m"].to_numpy() * 2.0)
    y_true = te["target_drop_10m"].to_numpy()
    base_mae = float(np.abs(y_true - base_pred).mean())
    base_rmse = float(np.sqrt(np.mean((y_true - base_pred) ** 2)))

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
        n_jobs=2,
        verbosity=-1,
        metric="mae",
    )
    model.fit(
        tr[FEATURES],
        tr["target_drop_10m"],
        eval_set=[(va[FEATURES], va["target_drop_10m"])],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    lgb_pred = np.maximum(0.0, model.predict(te[FEATURES]))
    lgb_mae = float(np.abs(y_true - lgb_pred).mean())
    lgb_rmse = float(np.sqrt(np.mean((y_true - lgb_pred) ** 2)))

    model.booster_.save_model(str(out / "soc_drop_10m_lgb.txt"))
    metrics = {
        "usable_trips": len(usable_trips),
        "train_trips": len(tr_t),
        "val_trips": len(va_t),
        "test_trips": len(te_t),
        "train_rows": len(tr),
        "val_rows": len(va),
        "test_rows": len(te),
        "baseline_recent_rate_mae_pct": base_mae,
        "baseline_recent_rate_rmse_pct": base_rmse,
        "lightgbm_mae_pct": lgb_mae,
        "lightgbm_rmse_pct": lgb_rmse,
        "winner": "LightGBM" if lgb_mae < base_mae else "baseline_recent_rate",
        "features": FEATURES,
        "horizon_min": 10,
        "split": {"train": tr_t, "validation": va_t, "test": te_t},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "split"}, indent=2))


if __name__ == "__main__":
    main()
