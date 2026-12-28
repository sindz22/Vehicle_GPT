"""Shared causal temperature cleaning for VW ID.3 & CUPRA Born (UDS data).

Never uses future readings to clean model inputs. Keeps raw values in vehicle.db
untouched; both training (train_uds.py) and app reads (history.py) call this.
"""

import numpy as np
import pandas as pd


def clean_temp_series_causal(
    values: pd.Series,
    ambient: pd.Series | None = None,
    lo: float = -40.0,
    hi: float = 100.0,
    zero_drop_prev_thresh: float = 5.0,
    warm_ambient_thresh: float = 5.0,
    max_step_jump: float = 10.0,
    gap_reset_steps: int = 3,
    consec_jump_reset: int = 2,
) -> tuple[pd.Series, int]:
    """Return (cleaned_series, n_masked) using only current and past valid values.

    - Treats 0.00 °C as missing when current ambient > warm_ambient_thresh (5 °C),
      without setting prev_valid so the next real reading is never masked.
    - Keeps genuine near-zero winter readings (ambient <= 5 °C or missing).
    - Recovers cleanly after long gaps or persistent level shifts.
    """
    arr = values.to_numpy(dtype=float, copy=True)
    amb = ambient.to_numpy(dtype=float, copy=False) if ambient is not None else None
    out = arr.copy()
    prev_valid = np.nan
    gap_len = 0
    consec_jumps = 0
    masked = 0
    for i, x in enumerate(arr):
        if np.isnan(x):
            gap_len += 1
            if gap_len >= gap_reset_steps:
                prev_valid = np.nan
            continue
        gap_len = 0
        if x < lo or x > hi:
            out[i] = np.nan
            masked += 1
            continue
        amb_i = amb[i] if amb is not None else np.nan
        if x == 0.0 and not np.isnan(amb_i) and amb_i > warm_ambient_thresh:
            out[i] = np.nan
            masked += 1
            continue
        if x == 0.0 and not np.isnan(prev_valid) and prev_valid > zero_drop_prev_thresh:
            out[i] = np.nan
            masked += 1
            consec_jumps += 1
            if consec_jumps >= consec_jump_reset:
                prev_valid = np.nan
                consec_jumps = 0
            continue
        if not np.isnan(prev_valid) and abs(x - prev_valid) > max_step_jump:
            consec_jumps += 1
            if consec_jumps >= consec_jump_reset:
                prev_valid = x
                consec_jumps = 0
                continue
            out[i] = np.nan
            masked += 1
            continue
        consec_jumps = 0
        prev_valid = x
    return pd.Series(out, index=values.index, name=values.name), masked


def clean_uds_frame_causal(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ("hv_battery_temp_inlet", "hv_battery_temp_outlet", "ambient_air_temp"),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply causal temperature cleaning per trip without mutating the input."""
    df = df.sort_values(["trip", "t"]).copy()
    counts: dict[str, int] = {}
    has_amb = "ambient_air_temp" in df.columns
    for col in cols:
        if col not in df.columns:
            continue
        total = 0
        cleaned = pd.Series(index=df.index, dtype=float)
        for _, grp in df.groupby("trip", sort=False):
            amb = grp["ambient_air_temp"] if (has_amb and col != "ambient_air_temp") else None
            s, n = clean_temp_series_causal(grp[col], ambient=amb)
            cleaned.loc[grp.index] = s
            total += n
        df[col] = cleaned
        counts[col] = total
    return df, counts
