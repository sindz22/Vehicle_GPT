# VehicleGPT — Person 3 Presentation Guide (`PERSON3.md`)

Covers **Slides 7 & 8**: Fault Detection, Qwen Routing, LoRA, and INT8 Quantization.
Every number, file name, and line number below is verified directly against the codebase and result files. No existing files were modified.

---

## 1. Beginner-Friendly Explanations (with Everyday Examples)

- **Fault injection:** Deliberately adding fake problems to healthy data to test whether our alarms work.
  *Example:* Pulling a toaster's fuse for a minute on purpose to verify your house's breaker trips.
- **Autoencoder:** A neural network trained only on *normal* examples to compress them and reconstruct them. When something weird shows up, it fails to reconstruct it well (high error = alarm).
  *Example:* A sketch artist who only ever draws dogs—if you hand them a bike, their drawing looks messy and obviously wrong.
- **Isolation Forest:** Randomly slices data with yes/no questions; weird outliers get isolated in very few cuts compared to normal points.
  *Example:* In a crowd of people wearing blue shirts, you only need one question ("Is the shirt bright yellow?") to spot the odd one out.
- **Forecast-error rule:** Compare what actually happened to what our predictor expected; if the gap is way bigger than normal, raise a flag.
  *Example:* Your weather app says 22 °C and it suddenly hits 30 °C—big surprise means something unusual happened.
- **Flatline rule:** Flags a sensor that stays completely frozen while another related signal keeps changing.
  *Example:* A car speedometer stuck at exactly `40 km/h` while the engine RPM keeps rising and falling.
- **Precision & Recall:**
  - *Precision:* Of all the alarms we raised, how many were real faults? (Low precision = too many false alarms.)
  - *Recall:* Of all the real faults, how many did we catch? (100% recall = missed nothing.)
  *Example:* A smoke detector that rings every time you cook toast has high recall (never misses fire) but low precision (lots of false alarms).
- **Qwen (Qwen2.5-0.5B-Instruct):** A small open-weight language model (0.5B parameters) used *only* to classify what kind of question the user asked (labels `A`–`G`), never to invent vehicle numbers.
  *Example:* A receptionist who reads your note and drops it into one of 7 labeled inbox trays—without doing the math.
- **LoRA (Low-Rank Adaptation):** Freezes the big base model and trains a tiny pair of small matrices on the side instead of retraining all 500M weights.
  *Example:* Putting a small sticky note with updated instructions on a textbook instead of reprinting the entire book.
- **INT8 Quantization:** Stores model weights as compact 8-bit integers (`-127` to `127`) plus a small scale factor per row instead of 32-bit floats, cutting memory ~4× so it runs on CPU.
  *Example:* Rounding `$14.992341` to `$15` for a quick budget sheet—much smaller, almost the same result.

---

## 2. How Each Works in OUR Code

| Concept | File & Lines | What the code does |
|---|---|---|
| Fault injection | `anomaly.py:24–41` | `inject(source, kind, start)` modifies a 60 s window (`rows = d.index[start:start+60]`) and sets `label=True`. |
| Window features | `anomaly.py:44–54` | `windows(d, model)` splits each trip into 60 s windows, computes `mean/std/min/max` of signals and max 30 s forecast error. |
| Isolation Forest | `anomaly.py:92` | `IsolationForest(random_state=seed).fit(x)` on standardized **clean training windows only**; score is `-forest.score_samples(z)` (`anomaly.py:100`). |
| Autoencoder | `anomaly.py:93–95` | `MLPRegressor(hidden_layer_sizes=(32, 8, 32), max_iter=500, random_state=seed).fit(x, x)`; score is mean squared reconstruction error (`anomaly.py:106`). |
| Flatline rule | `anomaly.py:101–105` | Triggers (`1.0`) when `battery_voltage_min > 0`, `min == max` (frozen), AND `battery_current_max > battery_current_min` (current still moving). |
| Forecast-error rule | `anomaly.py:45–46, 50, 112` | Max `\|actual - predicted_30s_ago\|` inside each 60 s window; threshold is `3 * mean(clean validation error)`. |
| LoRA Adapter | `language.py:103–110` | `class Adapter(nn.Module)` with `rank=16`, `self.a = Linear(4864, 16, bias=False)`, `self.b = Linear(16, 896, bias=False)`, `return 2 * self.b(self.a(x))`. |
| Frozen Qwen base | `language.py:122–135` | `Encoder` loads Qwen with `self.model.requires_grad_(False)` (L129) and caches the system prompt KV prefix. |
| LoRA training | `train_router.py:56–70` | `AdamW(lr=0.002)`, `CrossEntropyLoss`, 100 epochs, gradient clipping `1.0`, saves best validation-loss checkpoint to `router/adapter.safetensors`. |
| Merge + INT8 export | `quantize.py:30–49` | Merges `2 * (b @ a)` into layer `23`, `mlp.down_proj.weight` (L42–43), then computes per-output-channel scale `abs().amax(dim=1)/127` and saves `int8` tensors to `edge_model/0.safetensors`..`23.safetensors`. |
| CPU INT8 inference | `edge.py:15–83` | `EdgeRouter` loads the 24 INT8 layers, `tokens.bf16` embedding mmap, caches `PROMPT`, dequantizes one weight matrix into a reusable scratch buffer per linear call, applies softmax + confidence threshold (`self.cut = 0.4`), and validates with `parse()`. |
| Edge evaluation | `eval_edge.py:1–42` | Scores `EdgeRouter` on `router/test.jsonl` (315 rows) and `router/challenge.json` (30 rows), saving `router/edge_metrics.json`. |

---

## 3. How Each Fault Is Injected & How Thresholds Are Chosen

### Fault injection (`anomaly.py:30–37`)
On each validation and test trip, one 60 s window starting at `>= 60 s` is chosen and modified in 4 ways (creating 11 test fault windows per type):
1. **`temp_spike`**: `battery_temperature += 8` (°C)
2. **`dropout`**: `battery_voltage = 0` (V)
3. **`stuck_sensor`**: `battery_voltage = first value in the 60 s window` (constant)
4. **`current_spike`**: `battery_current *= 4` (A)
Then `batt_power_kw` and 10 s rolling averages are recomputed (`anomaly.py:38–40`).

### Threshold selection (`anomaly.py:111–119`) — strictly on **validation** set
- **`error`**: `3 * val[val.kind == "clean"]["error"].mean()` (`1.0037` °C in seed 42).
- **`forest`** & **`autoencoder`**: maximizes F1 score on the validation precision-recall curve (`precision_recall_curve`), saving the score just below that cutoff (`0.5380` for forest, `0.2730` for autoencoder).
- **`flatline`**: `0.5` (binary rule `0.0` or `1.0`).

---

## 4. Verification of Slide 7 & 8 Claims

| Claim | Status | Exact Source & Value |
|---|:---:|---|
| 11 windows per fault type | **Verified** | `results/battery_temperature/42/faults.csv`: `positives = 11` for every fault (596 total windows = clean + 11 fault windows). |
| Stuck voltage `11/11` with no false alarm | **Verified** | `results/battery_temperature/42/faults.csv` (`stuck_sensor,flatline`): `recall = 1.0` (11/11), `precision = 1.0` (no false alarms), `F1 = 1.0`, `AUC = 1.0`. |
| Voltage dropout `11/11` at `73%` precision | **Verified** | `results/battery_temperature/42/faults.csv` (`dropout,autoencoder`): `recall = 1.0` (11/11), `precision = 0.7333` (73.3%), `F1 = 0.846`, `AUC = 1.0`. |
| Temperature spike `11/11` at `44%` precision | **Verified** | `results/battery_temperature/42/faults.csv` (`temp_spike,autoencoder`): `recall = 1.0` (11/11), `precision = 0.44` (44.0%), `F1 = 0.611`, `AUC = 0.991`. |
| LoRA rank 16 on last layer of frozen Qwen2.5-0.5B-Instruct | **Verified** | `language.py:103–110` (`Adapter(rank=16)`), `language.py:129` (`requires_grad_(False)`), `quantize.py:42–43` (merged into layer `23`, `mlp.down_proj.weight`). |
| Routing accuracy `22.9%`, `83.8%`, `85.7%` on `315` questions | **Verified** | `router/metrics.json`: `n = 315`; `few_shot.exact = 0.2286` (**22.9%**, 24 false accepts), `adapted.exact = 0.8381` (**83.8%**, 6 false accepts), `deployed.exact = 0.8571` (**85.7%**, **0** false accepts, `threshold = 0.4`). |
| *Extra note (INT8 edge eval)* | **Verified** | `router/edge_metrics.json`: quantized INT8 model scored **`273/315` (86.7%)**, `0` false accepts, and **`28/30`** on `challenge.json`. |

---

## 5. 2–3 Minute Speaking Script

> "My part of VehicleGPT covers two safety-critical pieces: **fault detection** on the telemetry, and **local intent routing** with Qwen, LoRA, and INT8 quantization.
>
> First, fault detection. Since we don't have labeled real-world faults in the BMW i3 recordings, we inject four simulated 60-second faults into held-out test trips—11 windows per fault: an 8-degree temperature spike, a voltage dropout to zero, a stuck voltage sensor, and a 4× current spike. We train an Isolation Forest and a small autoencoder **only on clean training data**, and also test two simple rules: a forecast-error rule and a flatline rule. All thresholds are chosen strictly on the validation set.
>
> On the test set, the flatline rule caught **11 out of 11 stuck voltage faults with zero false alarms**. The autoencoder caught **11 out of 11 voltage dropouts at 73% precision**, and **11 out of 11 temperature spikes at 44% precision**. We label all of these honestly as simulated, unconfirmed alerts—not real car diagnoses.
>
> Second, routing. Our app never lets a language model generate numbers. Instead, a small local Qwen2.5-0.5B-Instruct model classifies the user's question into one of seven approved tools, and Python does all the math. Zero-shot, the frozen model only got **22.9%** on 315 test questions with 24 unsafe accepts. So we froze the whole model and trained a tiny **rank-16 LoRA adapter** on the very last layer's MLP down-projection. That jumped accuracy to **83.8%**, and adding our confidence threshold and safety guard brought it to **85.7% with zero false accepts**.
>
> Finally, we merged the LoRA weights directly into the base layer and quantized all 24 layers to **per-channel INT8** so it runs locally on CPU. That exported edge model scores **273 out of 315 (86.7%)** with zero false accepts, and **28 out of 30** on our harder challenge set. And if weights are missing or Qwen disagrees with the rules, the app falls back safely to Rules mode."

---

## 6. Demo File Order & What to Point At

1. **`anomaly.py`** — point at `inject()` (L24–41), `MLPRegressor` autoencoder (L93–95), flatline rule (L101–105), and validation threshold selection (L111–119).
2. **`results/battery_temperature/42/faults.csv`** — point at the `stuck_sensor/flatline` (`1.0 / 1.0`), `dropout/autoencoder` (`0.733 / 1.0`), and `temp_spike/autoencoder` (`0.44 / 1.0`) rows.
3. **`language.py`** — point at `class Adapter(rank=16)` (L103–110) and `self.model.requires_grad_(False)` (L129).
4. **`train_router.py`** — point at training loop (L56–70) and threshold sweep (L105–108).
5. **`quantize.py`** — point at layer `23` merge + INT8 scaling (L42–46).
6. **`router/metrics.json` & `router/edge_metrics.json`** — point at `0.229 → 0.838 → 0.857`, `false_accepts: 0`, and `273/315`.
7. **`edge.py`** — point at `EdgeRouter.route()` (L77–83) showing `eligible(q)` guard + confidence threshold + `parse()`.

---

## 7. 10 Evaluator Questions & Short Answers

1. **Why inject fake faults instead of using real ones?** — The BMW i3 dataset has no ground-truth fault labels; injection lets us measure precision/recall honestly, and we label results as synthetic.
2. **Why train the autoencoder only on clean windows?** — So it learns what normal driving looks like and produces high reconstruction error when a fault appears.
3. **Why did Isolation Forest perform worse than the autoencoder?** — On `temp_spike` it only got `9%` recall (`0.091`), likely because isolated high-dimensional window stats overlap normal variation more than correlated reconstruction errors do.
4. **Why is `temp_spike` precision only 44%?** — Natural driving shifts occasionally trigger reconstruction errors above the `0.273` validation cutoff, trading false alarms to keep 100% recall (`11/11`).
5. **What prevents a stuck sensor rule from firing when the car is parked?** — `anomaly.py:104` requires `battery_current_max > battery_current_min`, so voltage must be frozen *while current is actively changing*.
6. **Why freeze Qwen and use LoRA rank 16 on only the last layer?** — Fast CPU training on a small dataset, preserves pretrained language understanding, and only needs a tiny adapter (`4864→16→896`).
7. **Why did accuracy jump from 83.8% to 85.7% in `deployed`?** — Adding the `eligible(q)` safety guard and `threshold=0.4` confidence cutoff eliminated all 6 false accepts (`false_accepts: 6 → 0`).
8. **How does INT8 quantization change accuracy?** — It stayed slightly higher on the test set (`273/315 = 86.7%` vs `85.7%` float) with `0` false accepts, likely from slight rounding around the decision boundary.
9. **Can Qwen ever invent a wrong battery temperature or unlock the car?** — No. Qwen only outputs a label `A`–`G`; `conversation.py` blocks control commands and Python computes all numbers from `vehicle.db`.
10. **What happens if `edge_model/` is deleted or missing?** — `app.py` catches the error, shows a warning, and stays in Rules mode with zero crash (verified by `test_language_app.py`).
