# Changes: Current Journey Upload & Remaining Range/Time

## What Changed
- Added **`journey.py`**: CSV validator (column names, units, numeric checks, duplicate/non-increasing timestamps, gaps), Python-only summary calculations, unusual-reading checks (labeled as possible issues, never diagnoses), remaining time/range extrapolation, and rule-based Q&A.
- Added **`train_remaining.py`**: trains and evaluates a **10-minute SoC drop** predictor (`LightGBM` vs. recent 5-minute drain rate baseline) on held-out whole trips using strictly past data.
- Added a **"Current journey"** tab in **`app.py`** with car model selector (`BMW i3`, `VW ID.3`, `CUPRA Born`), sample CSV download (`sample_current_journey.csv`), CSV uploader, summary metrics, extrapolation notice, and question box.
- Added **`test_journey.py`** covering missing columns, very short trips, stopped vehicles, BMW SoC refusal, VW/CUPRA energy refusal, flatline-skipped-without-current, and BMW current sign convention (`negative = discharging`).
- Kept all existing BMW i3 / VW ID.3 / CUPRA Born features, models, data, results, and Qwen routing untouched.

## What Was Checked First
- **SoC minimum per vehicle:**
  - `vw_id3`: 40 trips, min `5.6%`, max `98.0%`, **`0` trips reach `0%`**.
  - `cupra_born`: 100 trips, min `3.6%`, max `97.6%`, **`0` trips reach `0%`**.
  - Because zero trips reach `0%`, we did **not** create time-to-empty or range-to-empty labels.
- **BMW i3 current sign:** At speed `> 60 km/h`, mean current is `-31.88 A` (`83.2%` negative) → **negative = discharging**.

## Model Training & Results (`results_remaining/metrics.json`)
- **Data:** `132` usable `vw_id3` + `cupra_born` trips (`92` train / `20` validation / `20` held-out test; `46,036` / `8,811` / `11,443` rows).
- **Target:** SoC drop over the next **10 minutes** (`shift(-120)` on the 5 s grid).
- **Features (past data only):** `hv_soc`, `velocity`, `vel_mean_5m`, `past_soc_drop_5m`, `hv_battery_temp_inlet`, `ambient_air_temp`.
- **Test MAE (lower is better):**
  - Recent 5-min drain rate baseline: **`1.865%`** (RMSE `2.456%`)
  - **LightGBM:** **`1.523%`** (RMSE `1.901%`) — **winner**

## Limitations
- Remaining time and range are **extrapolations** from the observed drain rate and are **not validated down to 0% SoC**.
- Range/time are **not available for BMW i3** (no `hv_soc` column).
- Energy (`kWh`) and 30 s power forecast are **not available for VW ID.3 or CUPRA Born** (no `battery_current` column).
- Flatline voltage rule is disabled whenever `battery_current` is missing.
- Stopped vehicles (`avg speed <= 1 km/h`) or non-falling SoC return no estimate.

## How to Run
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open **http://localhost:8501** and click the **Current journey** tab.

## 5 Questions to Demo
1. `How many more km will it run?` (with `CUPRA Born` + sample CSV)
2. `How long will the battery last?`
3. `What is the distance and average speed?`
4. `Are there any unusual readings?`
5. `What is the energy used?` (shows honest refusal for VW/CUPRA; calculates `kWh` for BMW i3)
