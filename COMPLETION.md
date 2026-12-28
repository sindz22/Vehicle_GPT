# Team handoff: software completion — 26 December 2026

Baseline: original GitHub main commit `7f97b96`. Work done in a local copy only. No GitHub push. Nothing is presented as a Raspberry Pi result.

## Handoff checklist

| Handoff item | Status | Evidence |
|---|---|---|
| Reproduce original app in clean Python 3.12 environment | Passed on Linux x86-64 | baseline_corrected.txt; all five functions, 18 saved models, 24 recorded evaluations |
| Dependency fix | Passed | Pin tokenizers 0.22.2 (new API incompatible); Streamlit 1.69.0 tested; exact Linux freeze |
| Updated chatbot | Passed | test_conversation.py, test_app.py, test_language_app.py; tests cover follow-ups, trip clarification, invalid time, reset, independent sessions, graph sync, Qwen and missing-weight fallback |
| Offline operation | Passed under application-level network guard | offline.txt; zero attempted non-loopback Python connections, browser observed zero external HTTP attempts; physical network disconnect is pending |
| Notebook | 9/9 code cells executed in fresh IPython | notebook.txt; actual Jupyter TCP/IPC kernel transport blocked by host, repeat Restart & Run All on laptop |
| Developer test | 30/30 rules, 30/30 Qwen-enabled | developer_evaluation.csv; frozen developer questions and exact structured outcomes; no independent classmates |
| Independent classmate questions | Pending | Collect unseen prompts, anonymize; use validation/independent_questions_template.csv |
| x86 benchmark | Measured; see table below | 50 prompts per mode, two cores; visible browser timing separately |
| Raspberry Pi/ARM benchmark | Pending | No ARM hardware available; see test procedure below |
| Optional second vehicle | Expanded exploratory study; not integration-ready | 33 distinct SHA-512 verified recordings across attempts, 9 power-eligible, 59 unverified, no established average temperature coverage; units/sign unconfirmed |
| Report, 8 slides, demo | Updated | docs/VehicleGPT_Report.pdf, docs/VehicleGPT_Slides.pdf, original and new silent MP4s |
| Public release and rehearsal | Pending team action | Confirm exact main-data licence, source dictionary, anonymization; rehearse live and record actual ARM run; no push requested |

## Technical changes

- `conversation.py` adds per-session Context (trips, signal, time, operation). Only successful operations advance context. Ambiguous references request clarification. Unknown trips and invalid time are not silently substituted. The model selects/checks functions; no generated telemetry numbers.
- `app.py` supplies Streamlit chat history, independent sessions, New chat, chart synchronization, five measured telemetry signals, a summary, event list, clear distinction between recorded and forecast temperature, and rules/INT8 route indicators.
- Existing BMW data, database, saved forecasting models, original functions, fault simulations and original Qwen weights are preserved. Original tests passed in clean environment after dependency pin. The 18 stored models reproduce the first saved test prediction; 24 stored score/prediction combinations checked. This is not a full retraining.
- 30 developer-authored prompts (frozen before new conversation code), each run with a fresh context in both modes. Both passed 30/30. Four expected refusals each mode, zero unsafe accepted requests and zero wrong-trip errors. In Qwen-enabled mode: 18 INT8 checked, 3 rules fallback after disagreement, 9 rules-direct. Forecast values and trip distances were cross-checked against stored data. This is a developer regression suite, not proof of universal language accuracy or independent feedback. Earlier templated Qwen-only result was 273/315; not directly comparable.
- All 70 trips are BMW i3, not 70 different cars. Original training/test figures and synthetic fault limitations remain as reported in RESULTS.md.
- Physical CAN control, live telemetry, actual fault diagnosis, ARM compatibility, GGUF Q4 conversion and device integration are not claimed.

## Reproduce validation

Run from project root with Python 3.12 and the setup in README.md. Baseline corrected and updated tests used a separate clean Linux x86-64 virtual environment; CPU-only torch 2.16.0, tokenizers 0.22.2 and Streamlit 1.69.0; other versions in requirements-validated-linux-x86_64.txt. The log directory is `validation/runs/completion/`. Keep old runs intact by running in a separate extracted copy.

```sh
python -m pip check
python verify.py
python test_offline.py
python evaluate_developer.py
python benchmark_completion.py --mode rules --output validation/runs/new_rules.json
python benchmark_completion.py --mode qwen --output validation/runs/new_qwen.json
```

Linux benchmark environment: two x86-64 logical CPU cores (affinity 0,1), Python 3.12.16, host reported 9,967 MiB physical RAM; OMP/BLAS threads limited to two. No ARM simulation. Setup excludes Python import; latency includes API, validation and answer construction but not browser rendering. Process peak RSS excludes browser. The browser run times seven visible answers on an actual local headless Chromium instance (6 rules, 1 Qwen); mixed-mode median 1.75 s, max 9.86 s. Some visible answers exceeded 2 seconds. Browser timing includes app rerun and rendering; do not use the silent walkthrough's pauses as speed measurements. Shared host load and warm/cold model/data caching can affect timings.

| Mode | Setup (s) | Median (s) | p95 (s) | Max (s) | Over 2 s | Peak process RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 0.001 | 0.033 | 0.128 | 0.146 | 0/50 | 234 |
| Qwen | 17.221 | 2.352 | 3.284 | 3.768 | 47/50 | 860 |

All 50 requests in both modes returned successful operations. Rules meets the backend two-second target on this host; Qwen misses it (47/50 above 2 s, setup ~17.2 s). Both backend processes stayed below 2 GB RSS, but total system/browser memory and ARM speed are unverified. Recommend rules mode for the demo and low-latency usage. Earlier baseline tests on a different load profile were faster; do not substitute those historical timings for this updated measurement.

## Separate vehicle experiment

Original 19 verified out of 92, two eligible for power. Retried all 92; the union of previous and current verified files is 33 (14 newly verified), nine eligible for power. 59 remain unverified due to transfer failures/timeouts; none established temperature coverage. The expanded model is separate, trained on Taycan data alone, with three whole-trip holdout splits (7/1/1). The table below uses assumed source units and signs, and is provisional.

| Taycan power model | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| Persistence | 28.63 | 46.02 |
| LightGBM | 27.65 | 43.77 |
| Training mean | 25.48 | 37.46 |

Training mean wins, LightGBM narrowly improves over persistence; large variation across folds. No transfer claim or validated second-vehicle selector. Read second_vehicle/README.md, expanded/scores.csv and DATA_SOURCES.md.

## What to do when hardware / classmates become available

1. Use a 64-bit Raspberry Pi 4/5 or two-core ARM VM with 2 GB RAM, compatible CPU wheels and the same data/models. Record model files, OS, Python, dependencies, CPU, RAM. Disconnect network only after install.
2. Run `python verify.py`, `python test_offline.py`, `python bench_language.py`, plus the two updated backend benchmarks above and time actual visible answers. Record startup, median, p95, max, counts >2 s and process peak RSS separately; verify target on the device, not on x86. If wheels fail, log it. If course specifically requires GGUF Q4, convert and re-evaluate; current implementation is PyTorch INT8.
3. Gather ~30 unseen classmate prompts without giving examples. Freeze expected results first; do not record identifying information. Enter questions in the template and validate exact operations, arguments, numeric facts, refusals, wrong-trip errors and unsafe responses. Use both modes and do not overwrite the developer test.
4. Perform a physical offline run and actual Jupyter Restart & Run All on a laptop.
5. Verify the BMW download licence and Porsche value dictionary with original data providers. Rehearse the presentation live with the team. Publish only after team review and permission.

