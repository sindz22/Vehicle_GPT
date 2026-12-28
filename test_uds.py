"""Tests for TUMFTM EV UDS integration (VW ID.3, CUPRA Born) and BMW preservation."""

import sqlite3
from pathlib import Path

from ask import answer
from history import History


def test_db_has_three_vehicles_and_no_invented_current():
    con = sqlite3.connect(Path("vehicle.db").resolve().as_uri() + "?mode=ro", uri=True)
    counts = dict(
        con.execute("SELECT vehicle, COUNT(*) FROM trips GROUP BY vehicle").fetchall()
    )
    assert counts["bmw_i3"] == 70, f"Expected 70 BMW trips, got {counts}"
    assert counts["vw_id3"] == 40, f"Expected 40 VW ID.3 trips, got {counts}"
    assert counts["cupra_born"] == 100, f"Expected 100 CUPRA Born trips, got {counts}"

    # Verify battery_current and batt_power_kw are strictly NULL for UDS vehicles
    non_null = con.execute(
        "SELECT COUNT(*) FROM samples WHERE vehicle != 'bmw_i3' AND (battery_current IS NOT NULL OR batt_power_kw IS NOT NULL)"
    ).fetchone()[0]
    assert non_null == 0, f"Found {non_null} invented current/power values for UDS data"
    con.close()


def test_chat_queries_for_bmw_and_uds():
    h = History("vehicle.db", "results")

    # BMW still works unchanged
    s_bmw = answer(h, "Summarize TripB38.")
    assert "TripB38" in s_bmw and "18.90 km" in s_bmw

    # VW ID.3 summary, events, forecast
    s_id = answer(h, "Summarize ID1_T01.")
    assert "ID1_T01" in s_id and "vw_id3" in s_id and "unavailable" in s_id

    # CUPRA Born summary
    s_cup = answer(h, "Summarize CUP1_T01.")
    assert "CUP1_T01" in s_cup and "cupra_born" in s_cup and "unavailable" in s_cup

    # Cross-vehicle compare
    cmp_out = answer(h, "Compare TripB38 with ID1_T01.")
    assert "TripB38" in cmp_out and "ID1_T01" in cmp_out and "inlet temp" in cmp_out

    # Events lookup (empty is valid)
    ev = answer(h, "Show events for ID1_T01.")
    assert "No stored events" in ev

    # 30s inlet temp forecast on a valid timestamp
    con = sqlite3.connect("vehicle.db")
    t_ok = con.execute(
        "SELECT t FROM samples WHERE trip='CUP1_T01' AND hv_battery_temp_inlet BETWEEN -40 AND 100 ORDER BY t LIMIT 1"
    ).fetchone()[0]
    con.close()
    fc = answer(h, f"Predict battery temperature for CUP1_T01 at {t_ok} s")
    assert f"At {t_ok + 30} s the forecast is" in fc


def test_respond_path_for_uds():
    from conversation import Context, respond
    h = History("vehicle.db", "results")
    ctx = Context()
    r = respond(h, "Summarize ID1_T01", ctx)
    assert r.status == "ok" and r.trips == ("ID1_T01",) and "unavailable" in r.text
    r = respond(h, "Compare ID1_T01 with CUP1_T01", r.context)
    assert r.status == "ok" and set(r.trips) == {"ID1_T01", "CUP1_T01"}
    r = respond(h, "Show events for ID1_T01", r.context)
    assert r.status == "ok" and "No stored events" in r.text
    r = respond(h, "Unlock the car for ID1_T01", r.context)
    assert r.status == "refused"
    con = sqlite3.connect("vehicle.db")
    t_ok = con.execute(
        "SELECT t FROM samples WHERE trip='CUP1_T01' AND hv_battery_temp_inlet BETWEEN 1 AND 80 ORDER BY t LIMIT 1"
    ).fetchone()[0]
    con.close()
    r = respond(h, f"Predict battery temperature for CUP1_T01 at {t_ok} s", ctx)
    assert r.status == "ok" and r.forecast is not None and f"At {t_ok + 30} s" in r.text


if __name__ == "__main__":
    test_db_has_three_vehicles_and_no_invented_current()
    test_chat_queries_for_bmw_and_uds()
    test_respond_path_for_uds()
    print("test_uds.py: ALL PASSED")
