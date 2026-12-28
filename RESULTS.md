# VehicleGPT results

The 32 summer excerpts and 38 winter recordings contain 106,657 one-second samples. Each split has 48 training, 11 validation and 11 test trips. Seed 42 retains the original summer groups and adds winter trips. Seeds 1 and 2 reshuffle whole trips. The test sets may overlap across seeds.

## Forecast errors

Values are means ± sample standard deviations. The training mean is an additional constant reference calculated from future training values.

### Battery temperature (°C)

| Model | MAE | RMSE |
|---|---:|---:|
| persistence | 0.08066 ± 0.00838 | 0.30176 ± 0.01540 |
| LightGBM | 0.11265 ± 0.00255 | 0.27057 ± 0.00440 |
| LSTM | 0.10982 ± 0.00950 | 0.26794 ± 0.01435 |
| GRU | 0.11058 ± 0.01130 | 0.27064 ± 0.01686 |
| Training mean | 6.59594 ± 0.40370 | 7.70839 ± 0.33353 |

### Battery power (kW)

| Model | MAE | RMSE |
|---|---:|---:|
| persistence | 11.64435 ± 0.80149 | 18.83955 ± 0.12861 |
| LightGBM | 11.21308 ± 0.31505 | 17.22787 ± 0.16273 |
| LSTM | 10.64733 ± 0.53642 | 16.97896 ± 0.11449 |
| GRU | 10.65562 ± 0.55767 | 16.85888 ± 0.40396 |
| Training mean | 12.16621 ± 3.18777 | 18.16512 ± 3.77479 |

## Simulated fault detection

Eleven positive windows per fault on seed 42. The same clean windows recur in different comparisons. The results cannot estimate real fault prevalence.

| Fault | Detector | Precision | Recall | F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| temp_spike | error | 0.169 | 1.000 | 0.289 | 0.989 |
| stuck_sensor | error | 0.000 | 0.000 | 0.000 | 0.478 |
| dropout | error | 0.000 | 0.000 | 0.000 | 0.581 |
| current_spike | error | 0.061 | 0.273 | 0.100 | 0.831 |
| temp_spike | forest | 0.011 | 0.091 | 0.020 | 0.680 |
| stuck_sensor | forest | 0.011 | 0.091 | 0.020 | 0.496 |
| dropout | forest | 0.073 | 0.636 | 0.131 | 0.878 |
| current_spike | forest | 0.100 | 0.909 | 0.180 | 0.924 |
| temp_spike | autoencoder | 0.440 | 1.000 | 0.611 | 0.991 |
| stuck_sensor | autoencoder | 0.333 | 0.182 | 0.235 | 0.829 |
| dropout | autoencoder | 0.733 | 1.000 | 0.846 | 1.000 |
| current_spike | autoencoder | 0.647 | 1.000 | 0.786 | 0.998 |
| temp_spike | flatline | 0.000 | 0.000 | 0.000 | 0.500 |
| stuck_sensor | flatline | 1.000 | 1.000 | 1.000 | 1.000 |
| dropout | flatline | 0.000 | 0.000 | 0.000 | 0.500 |
| current_spike | flatline | 0.000 | 0.000 | 0.000 | 0.500 |

## Seasonal error by target

These are means across the three experiments. Samples within each season receive equal weight inside a run. Summer excerpts exclude some early and late observations. Winter recordings use the full available span.

| Target | Season | Model | MAE | RMSE |
|---|---|---|---:|---:|
| Power (kW) | Summer | GRU | 10.7229 | 16.5517 |
| Power (kW) | Summer | LSTM | 10.7371 | 16.6306 |
| Power (kW) | Summer | LightGBM | 11.2747 | 17.1391 |
| Power (kW) | Summer | persistence | 11.9452 | 18.2975 |
| Power (kW) | Winter | GRU | 10.6077 | 16.9274 |
| Power (kW) | Winter | LSTM | 10.6012 | 17.0716 |
| Power (kW) | Winter | LightGBM | 11.1627 | 17.1832 |
| Power (kW) | Winter | persistence | 11.4967 | 19.0339 |
| Temperature (°C) | Summer | GRU | 0.0628 | 0.1702 |
| Temperature (°C) | Summer | LSTM | 0.0601 | 0.1694 |
| Temperature (°C) | Summer | LightGBM | 0.0674 | 0.1803 |
| Temperature (°C) | Summer | persistence | 0.0385 | 0.1821 |
| Temperature (°C) | Winter | GRU | 0.1331 | 0.3018 |
| Temperature (°C) | Winter | LSTM | 0.1332 | 0.2985 |
| Temperature (°C) | Winter | LightGBM | 0.1329 | 0.2956 |
| Temperature (°C) | Winter | persistence | 0.1005 | 0.3391 |

## What the results support

For temperature, persistence has the smallest three-run mean absolute error. The LSTM cuts mean RMSE from 0.302 to 0.268 °C, an 11.2% reduction. On rows where temperature changed, its MAE averaged 0.844 °C versus 1.020 °C for persistence. Choose the metric before deciding which model to use.

For power, the GRU had the lowest mean RMSE at 16.86 kW, down 10.5% from persistence. Its advantage over the LSTM was just 0.12 kW. The LSTM had the lowest mean absolute error. The constant training mean varied much more between splits, so the results do not establish a universal winner.

Winter had larger temperature errors than summer. Among the learned models, summer RMSE was lowest for the LSTM at 0.1694 °C. Winter RMSE was lowest for LightGBM at 0.2956 °C. The two seasons have different source trimming, so these are descriptive comparisons.

On the 5,968 matched summer test endpoints from seed 42, the original LightGBM model had 0.309 °C RMSE and the revised mixed-season model had 0.091 °C. On the 67 rows with an actual change, the original model had the lower MAE, 0.548 versus 0.695 °C. The revised model uses a different target and feature set, so the comparison cannot isolate the effect of adding winter data.

The nonzero voltage rule flagged all 11 stuck simulations without any false positives in this test. This is a direct match to how the synthetic fault was made. The autoencoder caught every simulated temperature spike but had 44% precision for this fault. Unconfirmed alerts should not be interpreted as diagnoses.

## Quantized language routing

The final Qwen model merges the LoRA update and stores linear weights as per-channel INT8. It converts one matrix at a time to floating point using a reusable buffer. An earlier trial that quantized activations also matched only 99 of 315 requests. The delivered implementation keeps activations in floating point. This is a PyTorch CPU implementation. It does not require GGUF or llama.cpp.

The original model with application checks matched 270 of 315 synthetic requests. The final INT8 router matched 273 of 315 (86.7%) and refused all 45 unsupported examples. These are only 105 distinct inputs after masking IDs and timestamps. The additional 30 assistant-written questions yielded 28 correct requests. One question about kilowatts routed to temperature, and one temperature forecast was refused. Classmate-written questions remain untested.

## Local CPU response times

These 50 requests include all five supported operations, five summer trips and five winter trips. Measurements use the local x86-64 Linux host with two CPU cores. Timings include the router and data lookup but exclude startup and rendering. Memory is peak process RSS, excluding the browser. The requested ARM device remains untested.

| Run | Setup (s) | Median (s) | 95th percentile (s) | Maximum (s) | Over 2 s | Peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Training active | 8.78 | 1.55 | 4.17 | 7.16 | 14/50 | 827 |
| After training | 2.93 | 0.45 | 0.83 | 1.17 | 0/50 | 830 |

## Remaining evidence

The two seasons belong to the same BMW i3 dataset. See second_vehicle/README.md for a separate exploratory TUM power experiment. Comparisons between seasons also reflect the trimmed summer inputs. Validate transfer across vehicles and collect real fault labels before deployment. See README.md for the data path, privacy limitations and reproduction instructions.

---

## Team handoff: software completion — 26 December 2026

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

