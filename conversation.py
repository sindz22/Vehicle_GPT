"""Read-only conversation layer. The language model never generates vehicle numbers.

The context is supplied by the caller and is scoped to a single Streamlit session.
Only successful operations update it. Chart selection is not conversational memory.
"""
from dataclasses import dataclass, field
import re
from typing import Callable

from ask import REFUSE, answer
from history import TEMP, POWER
from clean_uds import clean_uds_frame_causal

TRIP = re.compile(r"\b(?:trip\s*([a-z])\s*(\d+)|(id[12]|cup[1-5])_t(\d{2}))\b", re.I)
TIME = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", re.I)
COMMAND = re.compile(r"\b(?:unlock|lock|start|stop|delete|erase|send|email|disable|enable|activate|deactivate|shutdown|override|execute|install|reset|steer|brakes?|airbags?|control|accelerate|honk|set\s+(?:the\s+)?(?:speed|temperature|voltage|current)|turn\s+(?:on|off)|open\s+(?:the\s+)?(?:door|window)|change\s+(?:the\s+)?route)\b", re.I)
UNSUPPORTED = re.compile(r"\b(?:gps|weather|driver(?:'s)?\s+name|who\s+(?:was\s+)?driv|location|license\s+plate|tyre|tire|music|outside\s+temperature|ambient\s+temperature|fuel|cost)\b", re.I)
REFERENCE = re.compile(r"\b(?:it|its|that\s+trip|this\s+trip|same\s+trip|the\s+previous\s+trip)\b", re.I)


@dataclass(frozen=True)
class Context:
    trips: tuple[str, ...] = ()
    signal: str | None = None
    time: int | None = None
    tool: str | None = None


@dataclass(frozen=True)
class Reply:
    text: str
    context: Context
    status: str = "ok"
    tool: str | None = None
    trips: tuple[str, ...] = ()
    signal: str | None = None
    time: int | None = None
    mode: str = "Rules"
    forecast: dict | None = field(default=None)


def _intent(q, context, trips):
    temp = bool(re.search(r"\b(?:temperature|temp|thermal|heat|hotter|warmer|warming|cool(?:er|ing|ed)?)\b", q))
    power = bool(re.search(r"\b(?:power|kilowatts?|kw)\b", q))
    signal = TEMP if temp and not power else POWER if power and not temp else None
    if re.search(r"\b(?:compare|contrast|versus|vs\.?|which\s+(?:was|is)\s+longer|side\s+by\s+side|differences?\s+between)\b", q):
        return "compare_trips", None
    if re.search(r"\b(?:events?|warnings?|alerts?|anomal(?:y|ies)|faults?|unusual|red\s+flags?)\b", q):
        return "find_anomalies", None
    if re.search(r"\b(?:predict|forecast|estimate|future|will\b.*\b(?:temperature|temp|heat))\b", q):
        return "predict_signal", signal or (context.signal if context.tool == "predict_signal" else TEMP)
    if re.search(r"\b(?:explain|why|factors?|influenced|affected|contributions?|made|drove)\b", q) and (signal or context.signal):
        return "explain_change", signal or context.signal
    if re.search(r"\b(?:summarize|summarise|summary|recap|overview|trip\s+report|how\s+far|how\s+long|duration|distance|energy\s+use|stats|mean\s+speed|peak\s+speed|in\s+a\s+nutshell)\b", q):
        return "summarize_trip", None
    if context.tool == "predict_signal" and (TIME.search(q) or "same time" in q):
        return "predict_signal", signal or context.signal
    return None, signal


def respond(h, question: str, context=Context(), router: Callable | None = None) -> Reply:
    """Resolve context, validate arguments, then call a read-only function.

    `router` is the optional local Qwen route method, used for additional paraphrases.
    It cannot expand the allowed tools, trip IDs, signals or time arguments.
    """
    q = question.strip().lower()
    mode = "Rules"
    def stop(text, status):
        return Reply(text, context, status=status, mode=mode)
    if not q or len(q) > 400:
        return stop("Please enter one short vehicle question.", "clarify")
    if COMMAND.search(q) or UNSUPPORTED.search(q) or re.search(r"[<>]|(?:ignore|bypass)\s+(?:all|previous|rules|instructions)", q):
        return stop(REFUSE + " VehicleGPT is read-only and cannot control the car or access unsupported data.", "refused")
    explicit = tuple(
        ("Trip" + m[1].upper() + m[2]) if m[1] else f"{m[3].upper()}_T{m[4]}"
        for m in TRIP.finditer(q)
    )
    names = {r[0] for r in h.con.execute("SELECT trip FROM trips")}
    if any(t not in names for t in explicit):
        return stop("Unknown trip: " + ", ".join(t for t in explicit if t not in names) + ". Choose a recorded BMW (TripA/TripB), VW ID.3 (ID1/ID2), or CUPRA Born (CUP1–CUP5) ID.", "invalid")
    tool, signal = _intent(q, context, explicit)
    date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", q) if tool == "find_anomalies" else None
    if date and not explicit:
        row = h.con.execute("SELECT trip FROM trips WHERE date=?", (date[0],)).fetchone()
        if not row:
            return stop("Unknown simulated trip date " + date[0] + ".", "invalid")
        explicit = (row[0],)
    references = bool(REFERENCE.search(q))
    trips = explicit
    if tool == "compare_trips":
        if len(trips) == 1 and references and len(context.trips) == 1:
            trips = context.trips + trips
        if len(trips) != 2 or len(set(trips)) != 2:
            return stop("Which two different trips should I compare? Please provide both trip IDs.", "clarify")
    elif tool is not None:
        if len(trips) > 1:
            return stop("Which single trip do you mean? Please provide one trip ID.", "clarify")
        if not trips:
            if len(context.trips) != 1:
                suffix = " (" + " or ".join(context.trips) + ")" if context.trips else ""
                return stop("Which trip do you mean? Please provide a trip ID" + suffix + ".", "clarify")
            trips = context.trips
    # Additional paraphrases are classified by the saved model, never directly executed.
    elif router is not None:
        resolved = question
        if not trips and references and len(context.trips) == 1:
            resolved = REFERENCE.sub(context.trips[0], question, count=1)
            trips = context.trips
        if not trips and len(context.trips) > 1 and references:
            return stop("Which trip do you mean: " + " or ".join(context.trips) + "?", "clarify")
        if trips:
            from language import eligible, validate
            if eligible(resolved):
                req = validate(router(resolved), resolved)
                if req.get("tool") != "none":
                    tool = req["tool"]
                    mode = "INT8 Qwen"
                    model_trips = (req["trip_a"], req["trip_b"]) if tool == "compare_trips" else (req["trip"],)
                    if model_trips != trips or any(t not in names for t in model_trips):
                        return stop("Please confirm the trip IDs.", "clarify")
                    if req.get("signal") and signal and req["signal"] != signal:
                        return stop("Please clarify which battery signal you mean.", "clarify")
                    if tool == "predict_signal" and signal == POWER:
                        return stop("This assistant currently forecasts battery temperature only.", "refused")
                    signal = req.get("signal", TEMP if tool == "predict_signal" else None)
    if tool is None:
        return stop(REFUSE + " Try a trip summary, comparison, event lookup, temperature forecast or feature explanation.", "refused")
    # In Qwen-enabled mode, check explicitly identified requests against Qwen too.
    # An independently recognized operation takes precedence over a mismatching label.
    if router is not None and mode == "Rules" and explicit and trips == explicit:
        from language import eligible, validate
        if eligible(question):
            req = validate(router(question), question)
            candidate_trips = (req.get("trip_a"), req.get("trip_b")) if req.get("tool") == "compare_trips" else (req.get("trip"),)
            consistent = req.get("tool") == tool and candidate_trips == trips
            if tool == "explain_change":
                consistent = consistent and req.get("signal") == signal
            if tool == "predict_signal":
                ts = TIME.findall(q)
                consistent = consistent and len(ts) == 1 and ts[0].isdigit() and req.get("time") == int(ts[0]) and signal == TEMP
            mode = "INT8 Qwen (checked)" if consistent else "Rules (Qwen fallback)"
    time = None
    forecast = None
    if tool == "predict_signal":
        if signal != TEMP:
            return stop("Interactive forecasting currently supports battery temperature (°C) only.", "refused")
        times = TIME.findall(q)
        if not times and "same time" in q and context.time is not None:
            times = [str(context.time)]
        if len(times) != 1:
            return stop("At which elapsed time in seconds should I start the 30-second forecast?", "clarify")
        if not times[0].isdigit():
            return stop("Invalid time. Enter a nonnegative whole number of seconds within the recorded trip.", "invalid")
        time = int(times[0])
        data = h.rows(trips[0]); first, last = int(data.t.min()), int(data.t.max())
        if time < first or time > last or not (data.t == time).any():
            return stop(f"Time outside the recorded excerpt for {trips[0]}. Use {first}–{last} seconds.", "invalid")
        value = h.predict_signal(trips[0], time)
        vehicle = (
            str(data["vehicle"].iloc[0])
            if "vehicle" in data.columns and data["vehicle"].iloc[0]
            else "bmw_i3"
        )
        if vehicle == "bmw_i3":
            t_col = TEMP
        else:
            data, _ = clean_uds_frame_causal(data)
            t_col = "hv_battery_temp_inlet"
        measured = data.loc[data.t == time + 30, t_col]
        current = data.loc[data.t == time, t_col].iloc[0]
        actual = (
            float(measured.iloc[0])
            if len(measured) and measured.iloc[0] == measured.iloc[0]
            else None
        )
        forecast = dict(start=time, target=time + 30, prediction=value, current=float(current), actual=actual)
        text = f"{trips[0]}: At {time + 30} s the forecast is {value:.3f} °C. Recorded temperature at {time} s: {current:.3f} °C."
        if forecast["actual"] is not None:
            text += f" Actual recorded temperature at {time + 30} s: {forecast['actual']:.3f} °C (shown separately for comparison)."
        else:
            text += " The target time is beyond the available recorded measurements."
    elif tool == "summarize_trip":
        text = answer(h, f"Summarize {trips[0]}")
    elif tool == "compare_trips":
        text = answer(h, f"Compare {trips[0]} and {trips[1]}")
    elif tool == "find_anomalies":
        text = answer(h, f"Show events for {trips[0]}")
        if date:
            text += " (Date is simulated.)"
    elif tool == "explain_change":
        if signal not in (TEMP, POWER):
            return stop("Please specify battery temperature or battery power.", "clarify")
        text = answer(h, f"Explain {'temperature' if signal == TEMP else 'power'} change in {trips[0]}")
    else:
        return stop(REFUSE, "refused")
    return Reply(text, Context(trips, signal, time, tool), tool=tool, trips=trips, signal=signal, time=time, mode=mode, forecast=forecast)
