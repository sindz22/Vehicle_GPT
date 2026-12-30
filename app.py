"""Run: python -m streamlit run app.py --server.address 127.0.0.1"""
from pathlib import Path
from threading import Lock
from contextlib import closing
import streamlit as st
import pandas as pd
from conversation import Context, respond
from clean_uds import clean_uds_frame_causal
from history import History, TEMP, POWER
from journey import (
    ALLOWED_CARS,
    EXPECTED_UNITS,
    answer_journey_structured,
    compute_summary,
    detect_unusual_readings,
    estimate_remaining,
    load_and_validate_csv,
)

ROOT = Path(__file__).resolve().parent
VEHICLE_LABELS = {
    "bmw_i3": "BMW i3",
    "vw_id3": "VW ID.3",
    "cupra_born": "CUPRA Born",
}

st.set_page_config(
    page_title="VehicleGPT",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
    .block-container{padding-top:2.2rem;padding-bottom:2.5rem;max-width:1280px}
    h1{color:#0F172A;letter-spacing:-0.02em;margin-bottom:0.15rem}
    .subtitle{color:#475569;font-size:0.98rem;margin-bottom:1.25rem}
    [data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid #E2E8F0}
    [data-testid="stMetric"]{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:14px 16px}
    [data-testid="stMetricLabel"]{color:#475569;font-size:0.82rem}
    [data-testid="stMetricValue"]{color:#0F172A;font-size:1.35rem!important}
    [data-testid="stChatMessage"]{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:12px 14px;margin-bottom:0.5rem}
    .badge-ok{display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.75rem;font-weight:600;color:#15803D;background:#DCFCE7;border:1px solid #BBF7D0}
    .badge-warn{display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.75rem;font-weight:600;color:#B45309;background:#FEF3C7;border:1px solid #FDE68A}
    .badge-err{display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.75rem;font-weight:600;color:#B91C1C;background:#FEE2E2;border:1px solid #FECACA}
    .stButton>button{border-radius:10px;border:1px solid #E2E8F0}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading local language model...")
def load_router(modeldir):
    from edge import EdgeRouter

    for name in [*(f"{i}.safetensors" for i in range(24)), "tokens.bf16", "head.safetensors"]:
        path = modeldir / name
        if not path.is_file() or path.stat().st_size < 1024:
            raise OSError("The local Qwen weights are missing or contain LFS pointers.")
    return EdgeRouter(modeldir), Lock()


if "vg_context" not in st.session_state:
    st.session_state.vg_context = Context()
if "vg_messages" not in st.session_state:
    st.session_state.vg_messages = []
if "vg_chart" not in st.session_state:
    st.session_state.vg_chart = "TripB38"
if "vg_vehicle" not in st.session_state:
    st.session_state.vg_vehicle = "bmw_i3"
if "vg_pending_prompt" not in st.session_state:
    st.session_state.vg_pending_prompt = None
if "vg_sync_trip" not in st.session_state:
    st.session_state.vg_sync_trip = None
if st.session_state.vg_sync_trip:
    target_trip, target_veh = st.session_state.vg_sync_trip
    if target_veh:
        st.session_state.vg_vehicle = target_veh
    st.session_state.vg_chart = target_trip
    st.session_state.vg_sync_trip = None


def reset_chat():
    st.session_state.vg_messages = []
    st.session_state.vg_context = Context()
    st.session_state.vg_chart = "TripB38"
    st.session_state.vg_vehicle = "bmw_i3"
    st.session_state.vg_pending_prompt = None


def render_message(item):
    with st.chat_message("user" if item["role"] == "user" else "assistant"):
        if item["role"] == "user":
            st.write(item["text"])
            return
        r = item["reply"]
        st.write(r.text)
        tags = [r.mode, *r.trips]
        if r.signal:
            tags.append("Temperature (°C)" if r.signal == TEMP else "Battery power (kW)")
        if r.time is not None:
            tags.append(f"{r.time} to {r.time + 30} s")
        st.caption("  ·  ".join(tags))


def format_duration(seconds: int) -> str:
    mins, secs = divmod(int(seconds), 60)
    if mins >= 60:
        hrs, mins = divmod(mins, 60)
        return f"{hrs}h {mins}m"
    return f"{mins}m {secs}s"


h = History(ROOT / "vehicle.db", ROOT / "results")
with closing(h.con) as con:
    vehicles = [row[0] for row in con.execute("SELECT DISTINCT vehicle FROM trips ORDER BY vehicle")]
    if st.session_state.vg_vehicle not in vehicles:
        st.session_state.vg_vehicle = vehicles[0]

    with st.sidebar:
        st.subheader("VehicleGPT")
        sel_vehicle = st.selectbox(
            "Vehicle",
            vehicles,
            format_func=lambda v: VEHICLE_LABELS.get(v, v),
            key="vg_vehicle",
        )
        v_names = [
            row[0]
            for row in con.execute(
                "SELECT trip FROM trips WHERE vehicle=? ORDER BY trip", (sel_vehicle,)
            )
        ]
        if st.session_state.vg_chart not in v_names:
            st.session_state.vg_chart = v_names[0]
        trip = st.selectbox("Trip to chart", v_names, key="vg_chart")

        st.divider()
        use_qwen = st.toggle("Enable local Qwen INT8", value=False, key="vg_qwen")
        mode = "Rules mode"
        model_route = None
        if use_qwen:
            try:
                model, lock = load_router(ROOT / "edge_model")

                def model_route(question):
                    with lock:
                        return model.route(question)

                mode = "Qwen enabled (rules fallback)"
            except (ImportError, OSError, ValueError, RuntimeError):
                st.warning("Qwen unavailable. Rules mode remains active.")
        st.markdown(f'<span class="badge-ok">Offline · {mode}</span>', unsafe_allow_html=True)
        st.write("")
        st.button("New chat", on_click=reset_chat, use_container_width=True)
        st.divider()
        st.caption("Read-only recorded data. No physical vehicle connection.")

    # Handle header & summary cards
    st.title("VehicleGPT")
    st.markdown(
        '<div class="subtitle">Offline, read-only assistant for recorded electric-vehicle trips.</div>',
        unsafe_allow_html=True,
    )

    d = h.summarize_trip(trip)
    lo, hi = d["temp_range_C"]
    t_range_str = f"{lo:.1f}–{hi:.1f} °C" if (lo is not None and hi is not None) else "Not available"
    energy_str = f"{d['net_kwh']:.2f} kWh" if d["net_kwh"] is not None else "Not available"

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    c1.metric("Distance", f"{d['distance_km']:.2f} km")
    c2.metric("Duration", format_duration(d["seconds"]))
    c3.metric(
        "Temperature range" if sel_vehicle == "bmw_i3" else "Inlet temp range",
        t_range_str,
    )
    c4.metric("Energy (net)", energy_str)

    st.write("")
    tab_chat, tab_charts, tab_events, tab_journey, tab_about = st.tabs(
        ["Chat", "Charts", "Events", "Current journey", "About"]
    )

    with tab_chat:
        ctx = st.session_state.vg_context
        st.caption(
            "Active trip in chat: " + (" / ".join(ctx.trips) if ctx.trips else "None selected")
        )

        # Clickable example questions suited to the selected car
        if sel_vehicle == "bmw_i3":
            examples = [
                f"Summarize {trip}",
                f"Predict battery temperature for {trip} at 120 s",
                f"Compare {trip} with TripA01" if trip != "TripA01" else "Compare TripA01 with TripB38",
                "Show events for TripA05",
            ]
        elif sel_vehicle == "vw_id3":
            examples = [
                f"Summarize {trip}",
                f"Predict battery temperature for {trip} at 120 s",
                f"Compare {trip} with CUP1_T01",
                f"Show events for {trip}",
            ]
        else:
            examples = [
                f"Summarize {trip}",
                f"Predict battery temperature for {trip} at 120 s",
                f"Compare {trip} with ID1_T01",
                f"Show events for {trip}",
            ]

        ex_cols = st.columns(len(examples))
        for col, q_text in zip(ex_cols, examples):
            if col.button(q_text, key=f"ex_{sel_vehicle}_{q_text}", use_container_width=True):
                st.session_state.vg_pending_prompt = q_text

        prompt = st.chat_input("Ask about a trip...", max_chars=400)
        if st.session_state.vg_pending_prompt and not prompt:
            prompt = st.session_state.vg_pending_prompt
            st.session_state.vg_pending_prompt = None

        if prompt:
            st.session_state.vg_messages.append({"role": "user", "text": prompt})
            r = respond(h, prompt, ctx, model_route)
            st.session_state.vg_messages.append({"role": "assistant", "reply": r})
            st.session_state.vg_context = ctx = r.context
            if r.status == "ok" and len(r.trips) == 1:
                t_veh = con.execute("SELECT vehicle FROM trips WHERE trip=?", (r.trips[0],)).fetchone()
                st.session_state.vg_sync_trip = (r.trips[0], t_veh[0] if t_veh else None)
                st.rerun()

        feed = st.container(border=False)
        with feed:
            if not st.session_state.vg_messages:
                st.info("Select an example above or type a question below.")
            for msg in st.session_state.vg_messages:
                render_message(msg)

    with tab_charts:
        raw_data = h.rows(trip)
        if sel_vehicle == "bmw_i3":
            data = raw_data.set_index("t")
            signals = {
                "Battery temperature (°C)": TEMP,
                "Speed (km/h)": "velocity",
                "Voltage (V)": "battery_voltage",
                "Current (A)": "battery_current",
                "Battery power (kW)": POWER,
            }
        else:
            cleaned, _ = clean_uds_frame_causal(raw_data)
            data = cleaned.set_index("t")
            signals = {
                "Battery inlet temperature (°C, cleaned)": "hv_battery_temp_inlet",
                "Speed (km/h)": "velocity",
                "Voltage (V)": "battery_voltage",
            }
        signal = st.selectbox("Recorded signal", list(signals), key="vg_signal")
        st.markdown(f"**{trip} — {signal}**")
        st.line_chart(
            data[signals[signal]],
            x_label="Elapsed time (s)",
            y_label=signal,
            color="#2563EB",
            height=300,
        )
        last = next(
            (
                m["reply"]
                for m in reversed(st.session_state.vg_messages)
                if m["role"] == "assistant"
                and m["reply"].forecast
                and m["reply"].trips == (trip,)
            ),
            None,
        )
        if last:
            f = last.forecast
            st.markdown(f"**Forecast at {f['target']} s**")
            a, b = st.columns(2)
            a.metric("Predicted temperature", f"{f['prediction']:.3f} °C")
            b.metric(
                "Recorded temperature",
                f"{f['actual']:.3f} °C" if f["actual"] is not None else "Not available",
            )
        if trip == "TripA05":
            replay = pd.read_sql_query(
                "SELECT t,value FROM replay WHERE trip=? AND signal='voltage_V' ORDER BY t",
                con,
                params=[trip],
            ).set_index("t")
            st.markdown("**Virtual CAN — simulated voltage dropout**")
            st.line_chart(
                pd.DataFrame({"Recorded (V)": data.battery_voltage, "Simulated (V)": replay.value}),
                x_label="Elapsed time (s)",
                y_label="Voltage (V)",
                height=220,
            )

    with tab_events:
        st.markdown(f"**Stored events for {trip}**")
        st.caption(
            "Dates and ADAS examples are simulated. Model alerts cover BMW seed 42 test trips only."
        )
        if d["events"]:
            ev_df = pd.DataFrame(d["events"])[["t", "type", "detail", "simulated"]].rename(
                columns={
                    "t": "Time (s)",
                    "type": "Event",
                    "detail": "Details",
                    "simulated": "Simulated",
                }
            )
            st.markdown('<span class="badge-warn">Events recorded</span>', unsafe_allow_html=True)
            st.dataframe(ev_df, hide_index=True, use_container_width=True)
        else:
            st.markdown('<span class="badge-ok">No stored events</span>', unsafe_allow_html=True)
            st.write("No recorded or simulated events for this trip.")

    with tab_journey:
        st.markdown("**Upload your current journey CSV**")
        st.caption(
            "All numbers are computed in Python from your uploaded file. "
            "Missing columns are reported honestly (never invented)."
        )
        j_car = st.selectbox(
            "Car model for uploaded journey",
            list(ALLOWED_CARS.keys()),
            format_func=lambda v: ALLOWED_CARS[v],
            key="vg_journey_car",
        )
        sample_path = ROOT / "sample_current_journey.csv"
        if sample_path.exists():
            st.download_button(
                "Download sample CSV (CUP1_T01 excerpt)",
                data=sample_path.read_bytes(),
                file_name="sample_current_journey.csv",
                mime="text/csv",
            )
        uploaded = st.file_uploader("Upload journey CSV", type=["csv"], key="vg_journey_csv")
        if uploaded is not None:
            j_df, j_errors, j_info = load_and_validate_csv(uploaded)
            for msg in j_errors:
                st.warning(msg)
            if j_df is not None and not j_df.empty:
                st.caption(
                    f"Loaded {j_info.get('rows', len(j_df))} rows · "
                    f"Duration {j_info.get('duration_s', 0):.0f} s · "
                    f"Columns: {', '.join(j_info.get('present_cols', []))}"
                )
                s = compute_summary(j_df, j_car)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Distance", f"{s['distance_km']:.2f} km" if s["distance_km"] is not None else "Not available")
                m2.metric("Duration", format_duration(s["duration_s"]))
                m3.metric("Battery (SoC)", f"{s['soc_now']:.1f}%" if s["soc_now"] is not None else "Not available")
                m4.metric("Energy (net)", f"{s['energy_kwh']:.3f} kWh" if s["energy_kwh"] is not None else "Not available")

                est = estimate_remaining(j_df, j_car)
                if est["ok"]:
                    st.info(
                        f"**Estimated remaining:** ~{est['est_remaining_min']:.1f} min"
                        + (f" / ~{est['est_remaining_km']:.1f} km" if est["est_remaining_km"] is not None else "")
                        + f" (drain {est['rate_pct_per_min']:.3f}%/min). {est['note']}"
                    )
                else:
                    st.caption(f"Remaining range/time: {est['reason']}")

                flags = detect_unusual_readings(j_df)
                if flags:
                    st.warning("Possible issues (not diagnoses):\n- " + "\n- ".join(flags))

                with st.form("vg_journey_form", clear_on_submit=True):
                    fc1, fc2 = st.columns([6, 1])
                    j_q = fc1.text_input(
                        "Ask about your uploaded journey",
                        placeholder="e.g. How many more km will it run?",
                        label_visibility="collapsed",
                        key="vg_journey_q",
                    )
                    submitted = fc2.form_submit_button("➤", use_container_width=True)
                if submitted and j_q and j_q.strip():
                    main_ans, tech_details = answer_journey_structured(j_df, j_q.strip(), j_car)
                    st.write(main_ans)
                    with st.expander("Technical details"):
                        st.caption(tech_details)
        else:
            st.caption(
                "Expected columns & units: "
                + " · ".join(f"`{k}` ({v})" for k, v in EXPECTED_UNITS.items())
            )

    with tab_about:
        st.markdown("**About VehicleGPT**")
        st.write(
            "VehicleGPT is an offline, read-only prototype for exploring recorded electric-vehicle "
            "trips, comparing journeys, reviewing events, and running 30-second temperature forecasts."
        )
        st.markdown("**Datasets**")
        st.write(
            "- **BMW i3** — 70 recorded trips (32 summer, 38 winter; 106,657 one-second samples).\n"
            "- **VW ID.3 & CUPRA Born** — real-world UDS driving data from the TUMFTM Electric Vehicle "
            "UDS Dataset (`ID1`, `ID2`, `CUP1`–`CUP5`, 5-second grid; 140 trips ingested)."
        )
        st.markdown("**Limitations**")
        st.write(
            "- No physical vehicle connection or control commands are supported.\n"
            "- Pack `battery_current` and `batt_power_kw` are absent in the VW ID.3 and CUPRA Born "
            "UDS logs and are reported as **Not available** (never invented).\n"
            "- BMW LightGBM models cannot be run directly on VW ID.3 or CUPRA Born due to missing "
            "pack current. Separate LightGBM models forecast `hv_battery_temp_inlet` 30 s ahead.\n"
            "- Causal temperature cleaning masks decoding glitches (e.g. `1023 °C` and warm-ambient "
            "`0.00 °C` dropouts) while keeping raw values in `vehicle.db`."
        )
        st.markdown("**Attribution (VW ID.3 & CUPRA Born)**")
        st.write(
            "License: **CC BY-NC 4.0** — "
            "Schreiber, M., Köning, L., Balke, G., Abo Gamra, K., Kayl, J., Dietermann, B., "
            "Urban, R., Grosu, C., & Lienkamp, M. (2026). *Lab-to-field gap in battery aging studies: "
            "Mismatch of operating conditions between laboratory environments and real-world automotive "
            "applications.* eTransportation, 27, 100518. DOI: `10.1016/j.etran.2025.100518`."
        )
