# VehicleGPT

VehicleGPT is an offline, read-only Streamlit application for exploring recorded electric-vehicle trips through a chat interface and telemetry charts. You can ask questions in plain English using local rules or an optional local INT8 Qwen router; Python validates every request and computes every number directly from the local SQLite database. There is no physical vehicle connection, and control commands are refused.

## What It Can Do

| Feature | BMW i3 | VW ID.3 | CUPRA Born |
|---|:---:|:---:|:---:|
| Trip summary (distance, duration, speed, temp range) | Yes | Yes | Yes |
| Net energy (`kWh` / `kWh/km`) | Yes | Not available | Not available |
| Compare two trips | Yes | Yes | Yes |
| Stored / simulated events | Yes | Yes | Yes |
| 30 s temperature forecast | Yes (`battery_temperature`) | Yes (`hv_battery_temp_inlet`) | Yes (`hv_battery_temp_inlet`) |
| Feature contribution explanation (`explain_change`) | Yes | No | No |
| Telemetry charts | Temp, speed, voltage, current, power | Inlet temp (cleaned), speed, voltage | Inlet temp (cleaned), speed, voltage |
| Virtual CAN simulated voltage dropout chart | `TripA05` only | No | No |
| Refuse control & unsupported requests | Yes | Yes | Yes |

## Datasets

All trips live in `vehicle.db` and are tagged with a `vehicle` column (`bmw_i3`, `vw_id3`, `cupra_born`):

- **BMW i3** (`bmw_i3`): 70 trips (32 summer `TripA*`, 38 winter `TripB*`; 106,657 one-second samples) with speed, battery temperature, voltage, current, and derived battery power.
- **VW ID.3** (`vw_id3`): 40 trips (`ID1_T*`, `ID2_T*`) on a 5-second grid from the TUMFTM Electric Vehicle UDS Dataset.
- **CUPRA Born** (`cupra_born`): 100 trips (`CUP1_T*`–`CUP5_T*`) on a 5-second grid from the TUMFTM Electric Vehicle UDS Dataset.

Pack `battery_current` and `batt_power_kw` are absent in the VW ID.3 and CUPRA Born UDS logs and are stored as `NULL` (reported as **Not available** in the UI).

## How It Works

- **Database (`vehicle.db`)**: Read-only SQLite store with `trips`, `samples`, `events`, and `replay` tables.
- **Forecast models**:
  - **BMW i3**: Pre-trained LightGBM models in `results/` predict `battery_temperature` 30 s ahead (`history.py`).
  - **VW ID.3 & CUPRA Born**: Separate LightGBM models in `results_uds/` predict `hv_battery_temp_inlet` 30 s ahead on the 5-second grid (`shift(-6) = 30 s`), trained with whole-trip splits (`train_uds.py`).
  - **Causal temperature cleaning (`clean_uds.py`)**: Shared by both training and app reads without modifying raw rows in `vehicle.db`. Masks out-of-range decoding glitches (e.g., `1023 °C`), warm-ambient `0.00 °C` dropouts (`ambient_air_temp > 5 °C`), and isolated jumps while preserving genuine winter readings near `0 °C`.
- **Chat & routing (`conversation.py`, `ask.py`, `language.py`, `edge.py`)**: Runs in **Rules mode** by default. When **Enable local Qwen INT8** is toggled on in the sidebar, the local weights in `edge_model/` classify requests and are validated against the rules; if weights are missing or disagree, it falls back to rules.
- **Offline**: Runs locally at `http://127.0.0.1:8501` with no external APIs, web fonts, CDNs, or online images.

## Install and Run

From the project root in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501** in your browser. Rules mode works without the optional Qwen weights.

### Example Questions

- `Summarize TripB38`
- `Predict battery temperature for TripB38 at 120 s`
- `Compare TripB38 with TripA01`
- `Show events for TripA05`
- `Summarize ID1_T01`
- `Compare ID1_T01 with CUP1_T01`
- `Predict battery temperature for CUP1_T01 at 120 s`
- `Unlock the car for ID1_T01` (refused)

### Tests

```powershell
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe test_uds.py
```

## Project Structure

- `app.py` — Streamlit UI with sidebar selectors, summary cards, and **Chat / Charts / Events / About** tabs.
- `.streamlit/config.toml` — Offline light theme configuration.
- `conversation.py`, `ask.py`, `language.py`, `edge.py` — Session context, read-only query execution, validation, and optional local Qwen INT8 router.
- `history.py`, `clean_uds.py` — Read-only SQLite access, model loading, and shared causal temperature cleaning.
- `ingest_uds.py`, `train_uds.py` — Ingestion and LightGBM training for VW ID.3 and CUPRA Born.
- `vehicle.db` — Local trip, sample, event, and CAN replay database.
- `results/`, `results_uds/` — Saved BMW i3 and VW/CUPRA forecast models and scores.
- `edge_model/` — Optional local INT8 Qwen weight files.
- `verify.py`, `test_app.py`, `test_conversation.py`, `test_language_app.py`, `test_router.py`, `test_uds.py` — Acceptance and regression tests.

## Data Credits and Licences

- **VW ID.3 & CUPRA Born** — [TUMFTM/electric-vehicle-uds-dataset](https://github.com/TUMFTM/electric-vehicle-uds-dataset), licensed under **CC BY-NC 4.0**.
  > Schreiber, M., Köning, L., Balke, G., Abo Gamra, K., Kayl, J., Dietermann, B., Urban, R., Grosu, C., & Lienkamp, M. (2026). *Lab-to-field gap in battery aging studies: Mismatch of operating conditions between laboratory environments and real-world automotive applications.* eTransportation, 27, 100518. DOI: `10.1016/j.etran.2025.100518`.
- **BMW i3** — Original recorded trip dataset preserved in `vehicle.db` and `trips/`.
- **Qwen2.5-0.5B-Instruct (optional local router)** — Apache-2.0 licence; original licence and notices are preserved in `edge_model/LICENSE` and `edge_model/NOTICE.txt`.
