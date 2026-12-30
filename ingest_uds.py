"""Ingest TUMFTM EV UDS dataset (VW ID.3, CUPRA Born) into vehicle.db.

Preserves all existing BMW i3 rows untouched, adds a `vehicle` column to
`trips`, `samples`, and `events` (defaulting BMW rows to 'bmw_i3'), and
never invents missing values (battery_current / batt_power_kw remain NULL).
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_UDS = Path(r"C:\Users\sindh\ev_uds_dataset\data\uds_data")
SIGNAL_MAP = {
    4: "velocity",
    1200: "battery_voltage",
    1272: "hv_battery_temp_i    nlet",
    1273: "hv_battery_temp_outlet",
    900: "hv_soc",
    15: "ambient_air_temp",
}
VEHICLE_MAP = {
    "ID1": "vw_id3",
    "ID2": "vw_id3",
    "CUP1": "cupra_born",
    "CUP2": "cupra_born",
    "CUP3": "cupra_born",
    "CUP4": "cupra_born",
    "CUP5": "cupra_born",
}


def ensure_schema(con: sqlite3.Connection) -> None:
    """Add vehicle and UDS columns if missing; backfill BMW rows."""
    for table in ("trips", "samples", "events"):
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        if "vehicle" not in cols:
            con.execute(f"ALTER TABLE {table} ADD COLUMN vehicle TEXT DEFAULT 'bmw_i3'")
            con.execute(f"UPDATE {table} SET vehicle = 'bmw_i3' WHERE vehicle IS NULL")
    sample_cols = {r[1] for r in con.execute("PRAGMA table_info(samples)")}
    for col in (
        "hv_battery_temp_inlet",
        "hv_battery_temp_outlet",
        "hv_soc",
        "ambient_air_temp",
    ):
        if col not in sample_cols:
            con.execute(f"ALTER TABLE samples ADD COLUMN {col} REAL")
    con.commit()


def extract_car_trips(parquet_path: Path, max_trips: int = 20) -> list[dict]:
    car_id = parquet_path.stem.upper()
    vehicle = VEHICLE_MAP[car_id]
    vids = list(SIGNAL_MAP.keys())
    df = pd.read_parquet(
        parquet_path,
        columns=["time", "value_id", "value"],
        filters=[("value_id", "in", vids)],
    )
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time", "value"])
    # Drop corrupted/RTC-shifted timestamps (e.g. CUP1 year 2087)
    df = df[(df["time"] >= "2020-01-01") & (df["time"] <= "2025-12-31")]
    if df.empty:
        return []

    spd = df[df["value_id"] == 4].sort_values("time")
    if spd.empty:
        return []
    gaps = spd["time"].diff().dt.total_seconds().fillna(0)
    spd = spd.assign(seg=(gaps > 300).cumsum())
    seg_stats = spd.groupby("seg")["time"].agg(["min", "max", "count"])
    seg_stats["dur_s"] = (seg_stats["max"] - seg_stats["min"]).dt.total_seconds()
    seg_stats = seg_stats[seg_stats["dur_s"] >= 300].sort_values("dur_s", ascending=False)

    df = df.sort_values("time")
    times = df["time"].to_numpy()
    out = []
    for _, row in seg_stats.iterrows():
        if len(out) >= max_trips:
            break
        t0, t1 = row["min"], row["max"]
        lo = np.searchsorted(times, np.datetime64(t0), side="left")
        hi = np.searchsorted(times, np.datetime64(t1), side="right")
        chunk = df.iloc[lo:hi].copy()
        chunk["sig"] = chunk["value_id"].map(SIGNAL_MAP)
        # Resample to 5s grid matching native cadence of 1272/1273/900
        chunk["t_bin"] = chunk["time"].dt.floor("5s")
        piv = (
            chunk.pivot_table(index="t_bin", columns="sig", values="value", aggfunc="mean")
            .sort_index()
        )
        if "velocity" not in piv or "hv_battery_temp_inlet" not in piv:
            continue
        if piv["hv_battery_temp_inlet"].notna().sum() < 30:
            continue
        grid = pd.date_range(piv.index.min(), piv.index.max(), freq="5s")
        piv = piv.reindex(grid)
        # Short forward-fill only for minor 5s jitter (limit=1 = 5s); never invent long gaps
        piv = piv.ffill(limit=1)
        t_sec = ((piv.index - piv.index[0]).total_seconds()).astype(int)
        piv["t"] = t_sec
        trip_idx = len(out) + 1
        trip_name = f"{car_id}_T{trip_idx:02d}"
        piv["trip"] = trip_name
        piv["vehicle"] = vehicle
        piv["velocity_avg"] = piv["velocity"].rolling(2, min_periods=1).mean()
        piv["battery_temperature"] = np.nan
        piv["battery_current"] = np.nan
        piv["batt_power_kw"] = np.nan
        piv["battery_temperature_avg"] = np.nan
        piv["batt_power_kw_avg"] = np.nan
        for col in SIGNAL_MAP.values():
            if col not in piv:
                piv[col] = np.nan
        # Distance from velocity (km/h) over 5s bins
        dist_km = float(piv["velocity"].fillna(0).sum() * 5.0 / 3600.0)
        date_str = t0.date().isoformat()
        out.append(
            dict(
                trip=trip_name,
                vehicle=vehicle,
                date=date_str,
                simulated_date=False,
                distance_km=dist_km,
                net_kwh=None,
                samples=piv.reset_index(drop=True),
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uds", type=Path, default=DEFAULT_UDS)
    parser.add_argument("--db", type=Path, default=Path("vehicle.db"))
    parser.add_argument("--max-per-car", type=int, default=20)
    args = parser.parse_args()

    con = sqlite3.connect(args.db)
    ensure_schema(con)
    # Remove any prior UDS ingest so script is idempotent (BMW rows untouched)
    con.execute("DELETE FROM samples WHERE vehicle != 'bmw_i3'")
    con.execute("DELETE FROM trips WHERE vehicle != 'bmw_i3'")
    con.execute("DELETE FROM events WHERE vehicle != 'bmw_i3'")
    con.commit()

    trip_rows = []
    total_samples = 0
    for car_id in VEHICLE_MAP:
        p = args.uds / f"{car_id}.parquet"
        if not p.exists():
            print(f"SKIP missing {p}")
            continue
        trips = extract_car_trips(p, max_trips=args.max_per_car)
        print(f"{car_id} ({VEHICLE_MAP[car_id]}): {len(trips)} trips ingested")
        for item in trips:
            trip_rows.append(
                (
                    item["trip"],
                    item["date"],
                    int(item["simulated_date"]),
                    item["distance_km"],
                    item["net_kwh"],
                    item["vehicle"],
                )
            )
            cols = [
                "trip",
                "t",
                "vehicle",
                "velocity",
                "battery_temperature",
                "battery_voltage",
                "battery_current",
                "batt_power_kw",
                "battery_temperature_avg",
                "velocity_avg",
                "batt_power_kw_avg",
                "hv_battery_temp_inlet",
                "hv_battery_temp_outlet",
                "hv_soc",
                "ambient_air_temp",
            ]
            item["samples"][cols].to_sql("samples", con, if_exists="append", index=False)
            total_samples += len(item["samples"])

    con.executemany(
        "INSERT INTO trips (trip, date, simulated_date, distance_km, net_kwh, vehicle) VALUES (?,?,?,?,?,?)",
        trip_rows,
    )
    con.commit()
    print("Vehicle summary in DB:")
    for row in con.execute(
        "SELECT vehicle, COUNT(*), ROUND(SUM(distance_km), 1) FROM trips GROUP BY vehicle ORDER BY vehicle"
    ):
        print(" ", row)
    print(f"Total new UDS samples appended: {total_samples:,}")
    con.close()


if __name__ == "__main__":
    main()
