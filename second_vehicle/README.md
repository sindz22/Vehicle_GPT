# Porsche Taycan • exploratory power results

Source and attribution — Nico Rosenberger and Markus Lienkamp (2025), CAN Data of a Porsche Taycan during Real-world Driving Scenarios, Technical University of Munich. https://doi.org/10.14459/2025mp1774217.001 • https://creativecommons.org/licenses/by/4.0/

The analysis snapshot includes 19 SHA-512 verified files from a 92-file manifest. Further requests timed out. See verified.csv for counts of nonmissing readings. No verified recording had temp_battery_avg. Only realdriving_2 and realdriving_92 contained the speed and electrical signals together. No claim is made about the remaining files.

Changes to source data include column selection, plausibility screening, one-second means and forward filling up to two seconds within a trip. Screening ranges in source units are 0–400 for speed, 100–1100 V, ±2000 A and −50 to 100 °C. These are analyst assumptions because a matching min/max dictionary was unavailable. seconds.parquet contains the two processed trips. The target is signed voltage times current divided by 1000 at t+30 seconds. The fixed 100-tree LightGBM predicts change from speed and its trailing ten-second average. The current power anchors the prediction. Each trip serves once as the test set with the other used for training. No validation or tuning was possible. The seed column identifies the fold.

| Average over two held-out trips | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| Persistence | 18.81 | 28.93 |
| Training mean | 26.07 | 31.69 |
| LightGBM | 25.66 | 34.48 |

Persistence performed best on average. LightGBM missed badly on trip 92. The two folds have unequal durations and receive equal weight. BMW data and weights never enter this experiment.

Run python second_vehicle/experiment.py from the project root to reproduce the table offline. For an expanded study in a separate copy, run python second_vehicle/acquire.py RAW_DIRECTORY with curl installed and then python second_vehicle/experiment.py RAW_DIRECTORY. Expanded runs change the sample and switch to three validation-based splits at five eligible trips.

## Expanded 26 December 2026 experiment (separate, provisional)

A bounded retry attempted all 92 manifest entries (20-second transfer limit per file, five workers). The current run verified 23 files by SHA-512; together with the original 19, the union is **33 distinct verified recordings** (14 new, 59 still unverified). The current probe logs are in `../validation/runs/completion/taycan_full_coverage.csv` and `.txt`. Nine recordings had usable simultaneous time, speed, voltage and current. No verified recording established usable average battery-temperature coverage. The source signal dictionary was not recovered, so source units, current sign and plausibility limits remain assumptions, not validated specifications. No new vehicle selector or temperature model is justified.

Each usable recording was resampled separately to one second. A LightGBM model predicts signed 30-second power change from speed and its trailing 10-second mean; current power anchors the prediction. Each seed uses seven training, one validation and one held-out test trip. No BMW data or model enters this experiment. Scores are averages across the three held-out trips, with sample standard deviations.

| Model | MAE (provisional kW) | RMSE (provisional kW) |
|---|---:|---:|
| Persistence | 28.63 ± 19.93 | 46.02 ± 32.93 |
| Training mean | 25.48 ± 9.84 | 37.46 ± 19.94 |
| LightGBM | 27.65 ± 18.68 | 43.77 ± 31.32 |

LightGBM improves on persistence, but the training mean is best on both average metrics. The high variation and small test sets preclude a definitive transfer claim. The original two-trip study remains intact. See `expanded/` for scores, splits, audit, derived samples, predictions and three fitted model files. Raw downloads are not included; attribution is unchanged.

Retry raw files: `python second_vehicle/retry_coverage.py RAW_DIRECTORY --include-previous --limit 92 --timeout 20 --output validation/runs/new_coverage.csv`. Rebuild from raw files: `python second_vehicle/expanded_experiment.py RAW_DIRECTORY --output second_vehicle/new_experiment`. Reproduce the same processed experiment from included cache: `python second_vehicle/expanded_experiment.py --processed second_vehicle/expanded/seconds.parquet --output second_vehicle/reproduced`.

The original dataset catalogue identifies a CC BY 4.0 licence. Preserve source attribution and describe preprocessing. Confirm the source dictionary and current licence before a public redistribution.
