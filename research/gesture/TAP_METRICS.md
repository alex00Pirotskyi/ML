# Which metric should pick the TAP model? (2026-11-29)

**Question.** The trainer picks its candidates by F1 at 0.85 (rows, legacy labels) and model size. Is F1 the right
yardstick when the problem is false taps, or would ROC AUC, PR AUC, log loss or something else pick better models?

**Answer.**

- **The metric depends on the false-tap rate you accept, and F1 at 0.85 fits only a loose one.** Its picks are fine
  when ~5–7 false taps per minute are acceptable: 96% of the best model's U, where U = taps (%) − 2 × false taps per
  minute. But **under a strict budget of 1 false tap per minute they get 0 taps**: no FIRE from 0.60 to 0.95
  brings them under the budget. F1 only counts tap rows above 0.85. It never sees the movement rows that score
  0.6–0.85, so it rewards trigger-happy models.
- **It explains your device result.** On F1 at 0.85 the trainer's best LightGBM (`lgbm_rank3`) beats every XGBoost.
  Under the 1-per-minute budget (half A), 4 of the 5 LightGBM candidates cannot reach it at all. Every XGBoost
  candidate can: `xgb_rank1` keeps 67% of the taps, the best of all 89 models on that half.
- **Proper scoring rules and ranking metrics pick the models that stay accurate at a low false-tap rate.**
  - Brier score: its picks keep 96% of the best taps at 1 false tap per minute.
  - Log loss: 94%.
  - ROC AUC and PR AUC: 92%.
  - They look at the whole score distribution, movement rows included.
  - Their limit: they ignore where the scores sit. A calibrated model's tap peaks are often below 0.6 (only the top
    of a tap is labeled 1), so the back test needs FIRE values down to ~0.25.
- **The event metric is the truth, but a noisy selector.** On ~290 recordings per half, choosing by
  "taps at 1 false tap per minute" itself reached 89%, below Brier. Rows are many, false events are few.
- **Ignoring the rows at tap edges changes nothing.** PR AUC with the rise and tail of each tap left out picks the
  same model. The label edges inflate the row FP count, but they are not what misleads model selection.

## Options

| | Trainer objective (with size, as now) | Back test picks by | At 1 false tap/min | U (λ = 2) | Work |
|---|---|---|---|---|---|
| **A (recommended)** | **Brier score** (or log loss) on the validation rows | taps at ≤ B false taps/min, FIRE 0.25–0.95 | **96%** (log loss 94%) | 87% (93%) | small: one metric in the trainer, one rule in the back test |
| B | taps at ≤ B false taps/min on the validation recordings (the firmware tap rule replayed per trial) | the same | 89% (noisier per trial) | 92% | larger: the trainer needs whole validation recordings and the replay |
| C | PR AUC or ROC AUC | taps at ≤ B false taps/min, FIRE 0.25–0.95 | 92% | 85% | small |
| D (today) | F1 at 0.85 | U (λ = 2), FIRE 0.60–0.95 | **0%** | 96% | none; only if several false taps per minute are fine |

B is the budget: 1 false tap per minute here, the mean over the movement kinds with fist and finger counted twice,
as in the back test. The two percentage columns show what each pick keeps of the best of the 89 models, on the half
it was not chosen on: taps under the 1-per-minute budget, and U.

## All metrics

The selector was computed on one half of the held-out recordings and the outcome measured on the other half, both
ways, then averaged. ρ = Spearman rank correlation over the 89 models. "% of best" = the pick's outcome over the best
model's outcome on that half.

| Selector | ρ with taps at 1 false/min | % of best | ρ with U (λ = 2) | % of best | False/min at the pick's best FIRE |
|---|---|---|---|---|---|
| F1 at 0.85 (today) | 0.00 | 0% | 0.73 | 96% | 6.8 |
| F1 at its best threshold | 0.64 | 91% | 0.23 | 79% | 0.7 |
| ROC AUC | 0.78 | 92% | 0.11 | 85% | 1.0 |
| ROC AUC up to 1% false rows | 0.66 | 81% | 0.16 | 71% | 0.6 |
| PR AUC (average precision) | 0.73 | 92% | 0.17 | 85% | 1.0 |
| PR AUC, tap edges ignored | 0.79 | 92% | 0.15 | 85% | 1.0 |
| **log loss** | **0.81** | 94% | 0.25 | 93% | 1.6 |
| log loss, tap edges ignored | 0.75 | 87% | 0.51 | 97% | 3.2 |
| **Brier score** | 0.73 | **96%** | 0.08 | 87% | 1.1 |
| recall at 0.5% false rows | 0.66 | 81% | 0.16 | 71% | 0.6 |
| false rows of no-tap recordings at 0.85 | 0.43 | 65% | −0.40 | 75% | 1.7 |
| event U at FIRE 0.85 | −0.02 | 0% | 0.81 | 96% | 6.8 |
| event U at the best FIRE (the back test today) | 0.38 | 88% | **0.97** | **98%** | 3.5 |
| event taps at 1 false/min | **0.88** | 89% | 0.38 | 92% | 2.1 |

What the columns say:
- **Two outcomes, two different winners.** U with λ = 2 accepts ~3–7 false taps per minute for more taps, so F1 at
  0.85 and the back test's U predict it. The strict budget, the FP problem, is predicted by log loss, Brier, ROC AUC
  and PR AUC, and not at all by F1 at 0.85.
- **"Fewest false rows at 0.85" is a trap.** It ranks timid models first. Their scores rarely reach 0.85 on movement,
  but they miss taps too (65% of the best).
- **26–27 of the 89 models cannot get under 1 false tap per minute** anywhere from FIRE 0.60 to 0.95. F1 at 0.85
  ranks several of them near the top.
- **Score scale.** At the best FIRE from 0.10 to 0.95 the models' median best is FIRE 0.25. The best model on that
  scale peaks at 0.45. With threshold-free metrics, the back test's FIRE range must reach down there; with today's
  floor of 0.60, their U suffers (85–93%).

## How it was measured

- **Models:** 89. These are the 9 candidates of a reduced `make train` (347 recordings, 20 trials) plus 80 XGBoost /
  LightGBM models with random size, depth, learning rate, class weight (1, 3, 10), regularization and subsampling. All
  were trained on the same training folds, with the same 40 RFE inputs and the augmented rows
  (`tap_metric_study.py train`).
- **Held-out data:** every recording of fold 0, 580 in total, read from the raw files and never trained on. Labels
  use the legacy preset, as `make train`. The recordings were split by file into two gesture-balanced halves of ~290.
  Each half has ~2,250 pointer presses and 15–17 minutes of no-tap recordings: fist 1.0 / 1.8, finger 6.3 / 6.6,
  wrist 3.6 / 4.4, arm 2.5 / 3.4, band 1.4 / 0.9 minutes.
- **Events:** exactly the back test, i.e. the firmware's tap rule. That means nearest-0.05 Q20, the 1.1 s warm-up,
  HID clicks, and U = taps − 2 × the mean false rate over the movement kinds (fist and finger twice).
  - The "taps at 1 false tap/min" outcome uses the lowest FIRE that keeps that mean under 1 per minute; it counts
    0 if no FIRE does.
  - FIRE 0.60–0.95 is today's back-test range.
- **Row metrics:** all rows of the half. "Tap edges ignored" leaves out the non-tap rows from 200 ms before to
  300 ms after a labeled tap top in TAP / SWIPE recordings.
- **Limits:**
  - A reduced training set and random hyper-parameters, not Optuna's search path.
  - One held-out fold, cut in two.
  - Only a few minutes of fist per half.
  - The full data will make every model better. The order of the metrics is what this tells us, not the
    percentages.

Reproduce, with a `make train` output and its `DATA_TAP_F1` (~15 minutes on 2 CPUs):

    python research/gesture/tap_metric_study.py prepare  TAP_MODELS_F1_FILEFOLDS
    python research/gesture/tap_metric_study.py train    TAP_MODELS_F1_FILEFOLDS --data DATA/DATA_TAP_F1 --n 80
    python research/gesture/tap_metric_study.py evaluate TAP_MODELS_F1_FILEFOLDS
    python research/gesture/tap_metric_study.py report   TAP_MODELS_F1_FILEFOLDS
