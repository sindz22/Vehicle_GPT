# VehicleGPT — ML Evaluation Guide (`EXPLAIN.md`)

> Written strictly from the code and result files in `C:\Users\sindh\Vehicle_GPT_SIC`. No existing code or results were modified.

---

## 1. Recommended Reading Order (All 47 `.py` and `.ipynb` Files)

### A. Start here — Core App & Data
1. `app.py` — Streamlit UI entrypoint (sidebar Vehicle/Trip selectors, Qwen toggle, New chat, 4 KPI cards, tabs: `Chat`, `Charts`, `Events`, `About`).
2. `conversation.py` — Multi-turn session `Context`, safety guardrails, intent resolution, optional Qwen validation, and `respond()`.
3. `ask.py` — Deterministic single-turn query handler (`answer()`) for summary, compare, events, forecast, and feature explanation.
4. `history.py` — Read-only SQLite wrapper (`?mode=ro`), LightGBM loading, `summarize_trip()`, `compare_trips()`, `predict_signal()`, `explain_change()`, `find_anomalies()`.
5. `clean_uds.py` — Shared strictly causal temperature cleaner for VW ID.3 & CUPRA Born (`clean_temp_series_causal()`, `clean_uds_frame_causal()`).

### B. Data Ingestion & ML Training
6. `ingest_uds.py` — Reads TUMFTM Parquet files (`ID1`, `ID2`, `CUP1`–`CUP5`), segments trips, resamples to 5 s grid, appends to `vehicle.db` with `vehicle` column (`NULL` for missing pack current/power).
7. `winter.py` — Audits winter BMW i3 sampling gaps (produces `winter_audit.csv`).
8. `forecast.py` — Original BMW i3 30 s forecasting pipeline: `read_trip()`, whole-trip `split()`, `prepare()`, LightGBM, LSTM, GRU, and metrics.
9. `train_uds.py` — Separate LightGBM 30 s `hv_battery_temp_inlet` training for `vw_id3` and `cupra_born` (whole-trip splits, seeds `42, 1, 2`).
10. `anomaly.py` — Fault injection & detection benchmark (forecast-error, Isolation Forest, autoencoder, flatline rules).
11. `replay.py` — Virtual CAN replay simulation (including `TripA05` simulated voltage dropout at `179 s`).
12. `matched.py` — Matched comparison helper for forecast evaluations.

### C. Local Qwen Router & LoRA
13. `routing_data.py` — Synthetic prompt/label dataset generator and `target()` mapping for router labels `A`–`G`.
14. `language.py` — Constrained routing prompt, `TRIP`/`TIME` regexes, `parse()`, `validate()`, `eligible()`, and **LoRA `Adapter`** class.
15. `train_router.py` — Trains the last-layer LoRA adapter on frozen Qwen2.5-0.5B-Instruct hidden states.
16. `prepare_qwen.py` — Downloads/prepares base Qwen model files.
17. `install_qwen.py` — Installs optional Qwen dependencies/weights.
18. `quantize.py` — Exports per-channel INT8 linear weights into `edge_model/`.
19. `edge.py` — Runtime INT8 `EdgeRouter` loading `edge_model/*.safetensors` and `tokens.bf16`.

### D. Verification, Tests & Evaluation
20. `verify.py` — Top-level acceptance runner (`checks`, `check_models`, `verify_results`, `test_router`, `test_conversation`, `test_app`, `test_language_app`).
21. `checks.py` — Runs 5 core BMW queries through `ask.py`.
22. `check_models.py` — Verifies all 18 saved BMW learned models reproduce their first test forecast.
23. `verify_results.py` — Independently checks all 24 saved BMW evaluations against `vehicle.db` (`WHERE vehicle='bmw_i3'`).
24. `test_router.py` — Unit tests for `language.py` request validation.
25. `test_conversation.py` — Unit tests for `conversation.py` (follow-ups, invalid inputs, simulated dates, read-only).
26. `test_app.py` — Streamlit `AppTest` covering selectbox labels, vehicle switching, chart sync, refusals, reset, and session isolation.
27. `test_language_app.py` — Tests INT8 Qwen routing in Streamlit + missing-weight fallback (with Windows copy fallback when symlinks fail).
28. `test_offline.py` — Runs checks under a Python socket guard verifying zero non-loopback connections.
29. `test_uds.py` — Tests 3-vehicle DB integrity, zero invented current/power, `ask.answer()`, and `conversation.respond()` for VW/CUPRA.
30. `evaluate_developer.py` — Runs the frozen 30-question developer evaluation in Rules and Qwen-enabled modes.
31. `eval_edge.py` — Evaluates INT8 router accuracy against held-out routing examples.
32. `challenge.py` — Runs adversarial/challenging routing prompts.
33. `review.py` — Reviews prediction/evaluation outputs.
34. `smoke.py` — Quick smoke test script.

### E. Benchmarks, Reporting & Docs Helpers
35. `benchmark.py` — Baseline backend latency/memory benchmark.
36. `benchmark_app.py` — App-level timing benchmark.
37. `benchmark_completion.py` — Updated 50-request backend benchmark (`rules` / `qwen` modes).
38. `bench_language.py` — Language router latency/RSS benchmark.
39. `compact.py` — Compacts/summarizes output artifacts.
40. `report.py` — Generates summary tables/plots for the BMW report.
41. `docs\refresh_completion_pdfs.py` — Script used to build updated completion report/slide PDFs.

### F. Notebooks
42. `VehicleGPT.ipynb` — Main 18-cell walkthrough notebook (9 markdown sections + 9 code cells: sample coverage, `RETRAIN=False`, 30 s forecasts, fault benchmark, read-only queries, local model/resource test, conversation isolation, completion validation).
43. `original\version_1.ipynb` — Earlier baseline notebook preserved for reference.

### G. Separate Exploratory Porsche Taycan Study (`second_vehicle\`, NOT loaded into app)
44. `second_vehicle\acquire.py` — Downloads Taycan files from TUM repository.
45. `second_vehicle\retry_coverage.py` — Retries checksum verification on Taycan downloads.
46. `second_vehicle\experiment.py` — Initial 2-trip Taycan power forecasting study.
47. `second_vehicle\expanded_experiment.py` — Expanded 9-trip Taycan power forecasting study.

---

## 2. Key File Details (Purpose, Inputs, Outputs, Line Numbers)

| File | Purpose | Inputs | Outputs | Key functions / lines |
|---|---|---|---|---|
| `app.py` | Offline Streamlit UI | `vehicle.db`, `results/`, `results_uds/`, optional `edge_model/` | Browser UI at `:8501` | `load_router` (L44), `reset_chat` (L74), `render_message` (L82), sidebar `Vehicle`/`Trip` (L112–126), `Chat`/`Charts`/`Events`/`About` tabs (L164+) |
| `conversation.py` | Session-scoped chat logic & safety | `History`, question string, `Context`, optional `router` | `Reply` dataclass | `TRIP` regex (L14), `COMMAND`/`UNSUPPORTED` guards (L16–17), `respond()` (L60+), `clean_uds_frame_causal` usage on UDS forecast (L166) |
| `ask.py` | Single-turn query execution | `History`, question string | Formatted answer string | `answer()` (L10+), BMW + UDS trip regex (L18) |
| `history.py` | Read-only SQLite + model inference | `vehicle.db?mode=ro`, `results/`, `results_uds/` | Dicts, DataFrames, floats | `build()` (L11), `History.predict_signal()` (L93+), `History.explain_change()` (L118+), `History.summarize_trip()` (L140+) |
| `clean_uds.py` | Shared causal temp cleaner | Pandas Series/DataFrame (`trip`, `t`, temp cols, `ambient_air_temp`) | `(cleaned, n_masked)` | `clean_temp_series_causal()` (L11+), `clean_uds_frame_causal()` (L70+) |
| `ingest_uds.py` | TUMFTM Parquet → SQLite | `C:\Users\sindh\ev_uds_dataset\data\uds_data\*.parquet` | Appends 140 trips to `vehicle.db` | `SIGNAL_MAP` (L15), `VEHICLE_MAP` (L23), `ensure_schema()` (L34), `extract_car_trips()` (L52+) |
| `forecast.py` | BMW i3 30 s forecasting | `trips/Trip[AB]*.csv` | `results/{target}/{seed}/`, `scores.csv`, `summary.csv` | `read_trip()` (L20), `split()` (L44), `prepare()` (L60), LightGBM fit (L93–115), `recurrent()` LSTM/GRU (L167–244) |
| `train_uds.py` | VW/CUPRA 30 s forecasting | `vehicle.db` (`vw_id3`, `cupra_born`) | `results_uds/{vehicle}/{seed}/lgb_model.txt`, `scores.csv`, `summary.csv` | `FEATURES` (L19), `HORIZON_STEPS=6` (L28), `split_trips()` (L31), `prepare()` calling `clean_uds_frame_causal` (L49), `run_vehicle()` (L56+) |
| `language.py` | Router prompt, validation & LoRA | Query string, base Qwen | Validated tool dict | `TRIP` regex (L25), `parse()` (L35), `validate()` (L48), `eligible()` (L89), `Adapter` (L103–110) |
| `verify_results.py` | Independent BMW score check | `vehicle.db`, `results/` | Prints table, asserts match | `WHERE vehicle='bmw_i3'` (L13), split check (L23), metric asserts (L31–41) |

---

## 3. ML Pipeline

- **BMW i3 (`forecast.py`):**
  - *Preprocessing:* 1 s resampling (`resample("1s").mean().ffill(limit=2)`), `batt_power_kw = battery_voltage * battery_current / 1000`, 10 s rolling averages.
  - *Features:* Temperature target uses 8 features (`velocity`, `battery_temperature`, `battery_voltage`, `battery_current`, `batt_power_kw`, and 3 rolling means). Power target uses 4 features (`velocity`, `battery_temperature`, `battery_temperature_avg`, `velocity_avg`).
  - *Splits:* Whole-trip stratified by season (`TripA*` / `TripB*`), 70% train / 15% val / 15% test (48 / 11 / 11 trips), seeds `42, 1, 2`. Zero trip overlap.
  - *Target alignment:* `future = groupby("trip")[target].shift(-30)` (exact 30 s ahead on 1 s grid), predicting residual `delta = future - current`.
  - *Models & hyperparameters:*
    - **LightGBM:** `learning_rate=0.02`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8`, `n_estimators=2000`, `early_stopping(100)` on validation RMSE; chooses between `regression` and `mae` objective.
    - **LSTM & GRU:** 1 layer, hidden size `16`, linear head, sequence length `30`, Adam `lr=0.001`, MSE loss, batch size `1024`, patience `5` early stopping on validation MSE sum. Train/val endpoints strided `::5`; test dense.
  - *Metrics:* MAE, RMSE, R², plus `changed_MAE` on rows where `delta != 0`.
  - *Fault detection (`anomaly.py`):* Synthetic injected spikes, flatlines, voltage dropouts, and current spikes evaluated with forecast-error, Isolation Forest, autoencoder, and flatline rules.

- **VW ID.3 & CUPRA Born (`train_uds.py` + `clean_uds.py`):**
  - *Preprocessing:* 5 s grid (`floor("5s")`, `ffill(limit=1)`). Shared causal cleaner masks values outside `[-40, 100] °C`, warm-ambient `0.00 °C` dropouts (`ambient_air_temp > 5 °C`), and isolated jumps `> 10 °C`; resets after `>= 3` NaN steps or `>= 2` consecutive jumps.
  - *Features:* `velocity`, `velocity_avg`, `battery_voltage`, `hv_battery_temp_inlet`, `hv_battery_temp_outlet`, `hv_soc`, `ambient_air_temp` (NO `battery_current` / `batt_power_kw`).
  - *Splits:* Whole-trip 70/15/15 per vehicle across seeds `42, 1, 2`.
  - *Target:* `hv_battery_temp_inlet` 30 s ahead (`shift(-6)` on 5 s grid; verified `0` gap violations).
  - *Model:* LightGBM (`objective="regression"`, `n_estimators=1000`, `learning_rate=0.02`, `num_leaves=31`, `early_stopping(50)`).

---

## 4. Actual Results (with Exact Source Files)

### BMW i3 — 3-seed test mean (`results/summary.csv`)
- `battery_temperature` (°C):
  - **Persistence:** MAE `0.08066`, RMSE `0.30176`
  - **LightGBM:** MAE `0.11265`, RMSE `0.27057`
  - **LSTM:** MAE `0.10982`, RMSE `0.26794` (-11.2% RMSE vs persistence)
  - **GRU:** MAE `0.11058`, RMSE `0.27064`
- `batt_power_kw` (kW):
  - **Persistence:** MAE `11.64435`, RMSE `18.83955`
  - **LightGBM:** MAE `11.21308`, RMSE `17.22787`
  - **LSTM:** MAE `10.64733`, RMSE `16.97896`
  - **GRU:** MAE `10.65562`, RMSE `16.85888` (-10.5% RMSE vs persistence)

### BMW i3 — Training mean baseline (`results/constant.csv`)
- `battery_temperature`: seed 42 MAE `7.03213` / RMSE `8.05187`; seed 1 `6.52025` / `7.68749`; seed 2 `6.23543` / `7.38580`.
- `batt_power_kw`: seed 42 `11.40096` / `17.19091`; seed 1 `9.43071` / `14.97294`; seed 2 `15.66695` / `22.33152`.

### BMW i3 — LightGBM validation RMSE (`results/*/*/selection.json`)
- `battery_temperature`: seed 42 `0.28240`, seed 1 `0.25008`, seed 2 `0.25116` (all chose `regression`).
- `batt_power_kw`: seed 42 `18.03730`, seed 1 `15.81840`, seed 2 `16.43732` (all chose `regression`).

### VW ID.3 & CUPRA Born — 3-seed test mean (`results_uds/summary.csv`)
- **`cupra_born`** (`hv_battery_temp_inlet`, °C):
  - LightGBM: MAE `0.19175`, RMSE `1.25594`, R² `0.86601`
  - Persistence: MAE `0.15710`, RMSE `1.53828`, R² `0.82041`
  - Training mean: MAE `3.59882`, RMSE `4.48649`, R² `-0.44969`
- **`vw_id3`** (`hv_battery_temp_inlet`, °C):
  - LightGBM: MAE `0.29977`, RMSE `1.82169`, R² `0.94185`
  - Persistence: MAE `0.29040`, RMSE `2.19574`, R² `0.91659`
  - Training mean: MAE `6.91073`, RMSE `7.95765`, R² `-0.04976`

---

## 5. Proof Checklist: Are These Actually Used?

| Component | Used? | Exact File & Line Proof |
|---|:---:|---|
| **TUM dataset (VW ID.3 & CUPRA Born)** | **YES** | `ingest_uds.py` L14–31, L52–120 (reads `CUP1`–`CUP5`, `ID1`, `ID2` Parquet files into `vehicle.db`); `train_uds.py` L19–120; `test_uds.py` |
| **GRU & LSTM** | **YES** (BMW training/eval; LightGBM used in live app) | `forecast.py` L204 (`for cell in [nn.LSTM, nn.GRU]:`), saved in `results/{target}/{seed}/LSTM.pt` and `GRU.pt`; verified by `check_models.py` |
| **LightGBM** | **YES** (training + live app inference) | `forecast.py` L95 (`lgb.LGBMRegressor`), `train_uds.py` L77 (`lgb.LGBMRegressor`), `history.py` L89 & L112 (`lgb.Booster`) |
| **LoRA** | **YES** (optional router training/merge) | `language.py` L103–110 (`class Adapter(nn.Module)` with `rank=16`, `self.a`, `self.b`, `2 * self.b(self.a(x))`); trained in `train_router.py`; merged & quantized to `edge_model/` by `quantize.py` |

---

## 6. Weaknesses & 10 Likely Evaluator Questions

### Honest Weaknesses
- Missing pack `battery_current` in TUMFTM VW/CUPRA logs → no power/energy metrics and no direct BMW model cross-testing.
- Residual decoding spikes still dominate the largest VW/CUPRA test errors (`CUP1_T15 t=160`: `11.00 → 45.81`; `ID1_T02 t=2285`: `29.00 → 0.03`).
- `TripA05` voltage dropout and ADAS events are **simulated**, not real vehicle diagnoses.
- Live app runs LightGBM rather than LSTM/GRU (faster CPU inference + SHAP explanations).
- Developer evaluation (`30/30`) is author-written, not independent participant testing.
- LSTM/GRU validation MSE sums were not persisted to JSON in `forecast.py`.

### 10 Likely Evaluator Questions & Short Answers
1. **Why doesn't the LLM hallucinate numbers?** — It only classifies intent; Python validates arguments and computes every number from read-only SQLite (`vehicle.db?mode=ro`).
2. **Are your splits leak-free?** — Yes. Whole-trip 70/15/15 splits with assert checks for zero overlap; scalers fit on train only.
3. **Why not run BMW models on VW/CUPRA?** — BMW requires `battery_current` and `batt_power_kw`, which are absent in TUMFTM logs; we never invent missing signals.
4. **Why is Persistence better than LightGBM on BMW temp MAE?** — Battery temperature changes slowly over 30 s, so predicting zero change gives lower MAE (`0.081` vs `0.113 °C`), while LightGBM/LSTM capture larger excursions better (lower RMSE).
5. **Why does `ID1_T01` show `0.00 km`?** — It has 6,756 recorded velocity rows all at `0.0 km/h` (parked/charging session), not missing speed.
6. **How do you clean `1023 °C` and `0.00 °C` glitches without leakage?** — `clean_uds.py` is strictly causal: uses only current reading, current `ambient_air_temp`, and past valid reading; resets after gaps/persistent jumps.
7. **Why use Rules mode by default over Qwen?** — Deterministic, ~0.03 s backend latency, ~234 MiB RSS, and `30/30` on developer evaluation; Qwen is an optional validated toggle.
8. **What happens if `edge_model/` is missing?** — Graceful warning and automatic fallback to Rules mode (verified by `test_language_app.py`).
9. **Are `TripA05` faults real?** — No; the voltage dropout at `179 s` is a simulated virtual CAN replay fault, explicitly labeled in the UI.
10. **Does it connect to a real car?** — No; read-only prototype on recorded data. Control commands like `Unlock the car` are refused in `conversation.py`.
