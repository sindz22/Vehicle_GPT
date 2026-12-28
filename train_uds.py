"""Train separate 30 s hv_battery_temp_inlet forecast models for VW ID.3 and CUPRA Born.

Uses whole-trip splits (70/15/15) across 3 seeds, on the 5 s grid (shift(-6) = 30 s).
Compares LightGBM against persistence and training mean.
Never uses battery_current or batt_power_kw (unavailable in TUMFTM UDS data).
"""

import json
import sqlite3
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from clean_uds import clean_uds_frame_causal

TARGET = "hv_battery_temp_inlet"
FEATURES = [
    "velocity",
    "velocity_avg",
    "battery_voltage",
    "hv_battery_temp_inlet",
    "hv_battery_temp_outlet",
    "hv_soc",
    "ambient_air_temp",
]
HORIZON_STEPS = 6  # 6 * 5 s = 30 s


def split_trips(trips: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    rng = np.random.default_rng(seed)
    names = sorted(trips)
    rng.shuffle(names)
    a = int(0.7 * len(names))
    b = int(0.85 * len(names))
    return names[:a], names[a:b], names[b:]


def metrics(actual, pred):
    diff = np.asarray(actual) - np.asarray(pred)
    return (
        float(np.abs(diff).mean()),
        float(np.sqrt(np.mean(diff**2))),
        float(r2_score(actual, pred)),
    )


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df, _ = clean_uds_frame_causal(df)
    df["future"] = df.groupby("trip")[TARGET].shift(-HORIZON_STEPS)
    df["delta"] = df["future"] - df[TARGET]
    valid = df[FEATURES + ["future"]].notna().all(axis=1)
    return df[valid].reset_index(drop=True)


def run_vehicle(con: sqlite3.Connection, vehicle: str, out_dir: Path, seeds=(42, 1, 2)):
    trips = [
        r[0]
        for r in con.execute(
            "SELECT trip FROM trips WHERE vehicle=? ORDER BY trip", (vehicle,)
        )
    ]
    df_all = pd.read_sql_query(
        f"SELECT trip, t, {', '.join(FEATURES)} FROM samples WHERE vehicle=? ORDER BY trip, t",
        con,
        params=[vehicle],
    )
    rows = []
    for seed in seeds:
        tr_t, va_t, te_t = split_trips(trips, seed)
        tr = prepare(df_all[df_all.trip.isin(tr_t)])
        va = prepare(df_all[df_all.trip.isin(va_t)])
        te = prepare(df_all[df_all.trip.isin(te_t)])
        folder = out_dir / vehicle / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "split.json").write_text(
            json.dumps({"train": tr_t, "validation": va_t, "test": te_t}, indent=2)
        )
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=1000,
            learning_rate=0.02,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=2,
            verbosity=-1,
            metric="rmse",
        )
        model.fit(
            tr[FEATURES],
            tr["delta"],
            eval_set=[(va[FEATURES], va["delta"])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        model.booster_.save_model(str(folder / "lgb_model.txt"))
        pred_lgb = te[TARGET].to_numpy() + model.predict(te[FEATURES])
        pred_pers = te[TARGET].to_numpy()
        tr_mean = float(tr["future"].mean())
        pred_mean = np.full(len(te), tr_mean)
        for name, pred in [
            ("LightGBM", pred_lgb),
            ("persistence", pred_pers),
            ("training_mean", pred_mean),
        ]:
            mae, rmse, r2 = metrics(te["future"], pred)
            rows.append(
                dict(
                    vehicle=vehicle,
                    seed=seed,
                    model=name,
                    rows=len(te),
                    MAE=mae,
                    RMSE=rmse,
                    R2=r2,
                )
            )
    return rows


def main():
    out_dir = Path("results_uds")
    out_dir.mkdir(exist_ok=True)
    con = sqlite3.connect(Path("vehicle.db").resolve().as_uri() + "?mode=ro", uri=True)
    all_rows = []
    for vehicle in ("vw_id3", "cupra_born"):
        all_rows.extend(run_vehicle(con, vehicle, out_dir))
    con.close()
    scores = pd.DataFrame(all_rows)
    scores.to_csv(out_dir / "scores.csv", index=False)
    summary = scores.groupby(["vehicle", "model"])[["MAE", "RMSE", "R2"]].mean()
    summary.to_csv(out_dir / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
