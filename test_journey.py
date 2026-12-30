"""Tests for Current journey CSV validation, metrics, and rule-based Q&A."""

import io
import pandas as pd

from journey import (
    answer_journey,
    compute_summary,
    detect_unusual_readings,
    estimate_remaining,
    load_and_validate_csv,
)


def test_missing_timestamp_column():
    df, errors, _ = load_and_validate_csv(io.StringIO("velocity,hv_soc\n40,80\n45,79\n"))
    assert df is None and any("`t`" in e for e in errors)


def test_very_short_trip():
    df, errors, _ = load_and_validate_csv(io.StringIO("t,velocity,hv_soc\n0,30,80\n"))
    assert df is not None and len(df) == 1
    assert any("very short" in e.lower() for e in errors)
    est = estimate_remaining(df, "cupra_born")
    assert not est["ok"]


def test_valid_uds_journey_and_refusals():
    csv_txt = (
        "t,velocity,battery_voltage,hv_battery_temp_inlet,hv_soc,ambient_air_temp\n"
        "0,60,400,15.0,80.0,12.0\n"
        "300,60,399,15.5,79.0,12.0\n"
        "600,60,398,16.0,78.0,12.0\n"
    )
    df, errors, info = load_and_validate_csv(io.StringIO(csv_txt))
    assert df is not None and not errors and info["rows"] == 3
    s = compute_summary(df, "cupra_born")
    assert abs(s["distance_km"] - 10.0) < 0.05
    assert s["energy_kwh"] is None  # no current in CUPRA
    assert "battery current" in answer_journey(df, "What is the energy used?", "cupra_born").lower()
    rng_txt = answer_journey(df, "How many more km will it run?", "cupra_born")
    assert "rough estimate" in rng_txt.lower() and "km" in rng_txt.lower()
    assert "soc" not in rng_txt.lower() and "extrapolation" not in rng_txt.lower()
    # Flatline voltage rule must NOT trigger when battery_current is missing
    flat_csv = "t,velocity,battery_voltage\n" + "\n".join(f"{i*5},50,400.0" for i in range(10))
    fdf, _, _ = load_and_validate_csv(io.StringIO(flat_csv))
    assert not any("stuck voltage" in f.lower() for f in detect_unusual_readings(fdf))


def test_stopped_and_bmw_soc_refusal():
    stopped_csv = "t,velocity,hv_soc\n0,0,80\n300,0,79\n"
    sdf, _, _ = load_and_validate_csv(io.StringIO(stopped_csv))
    assert not estimate_remaining(sdf, "vw_id3")["ok"]
    assert "no battery percentage" in answer_journey(sdf, "How many more km will it run?", "bmw_i3").lower()


def test_bmw_energy_sign_negative_is_discharging():
    bmw_csv = "t,velocity,battery_voltage,battery_current\n0,60,400,-50\n360,60,400,-50\n"
    bdf, _, _ = load_and_validate_csv(io.StringIO(bmw_csv))
    s = compute_summary(bdf, "bmw_i3")
    assert s["energy_kwh"] > 0  # discharging should be positive net discharge


if __name__ == "__main__":
    test_missing_timestamp_column()
    test_very_short_trip()
    test_valid_uds_journey_and_refusals()
    test_stopped_and_bmw_soc_refusal()
    test_bmw_energy_sign_negative_is_discharging()
    print("test_journey.py: ALL PASSED")
