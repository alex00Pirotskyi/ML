# Brier objective + a false-tap budget in the back test: deep dive and what to expect (2026-11-29)

**Question.** Option 1 of TAP_METRICS.md:
- Optuna's first objective becomes the Brier score (or log loss) instead of F1 at 0.85; the model size stays the
  second objective.
- The back test picks the model and FIRE with the most taps under a false-tap budget, fist and finger counted twice,
  searching FIRE from 0.25 to 0.95.

How does it work in the pipeline, and what performance should we expect?

**Answer.**

- **The budget in the back test is what removes the false taps. The objective hardly matters.**
  - The models of one reduced run were measured on all 580 held-out recordings:
    - Today's rule (U = taps − 2 × false taps per minute) picks FIRE 0.65: 76% of taps, 3.9 false taps per minute
      (fist 2.2, finger 4.4, wrist 6.5).
    - The budget rule (1 per minute, +1 standard error, band changes included) picks the same XGBoost model at FIRE
      0.95: 49% of taps, 0.5 false taps per minute (fist 0, finger 0.5, wrist 1.1).
  - The FIREs between those two are points on one curve, in the table below. Choosing the budget means choosing a
    point on it.
- **The Brier objective gives the same results as F1 once the back test chooses by the budget.** This held over
  three Optuna seeds per objective, with the choice made on one half of the held-out recordings and measured on the
  other half:
  - Budget 1 per minute: F1 53.6 ± 2.0% of taps at 0.70 false taps per minute; Brier 52.9 ± 5.5% at 0.61.
  - Budget 2 per minute: F1 65.1 ± 2.5% at 1.6; Brier 66.6 ± 0.7% at 1.5.
  - Budget 0.5 per minute: F1 41.1 ± 5.1% at 0.28; Brier 36.1 ± 5.5% at 0.24.
  - Brier's picks were larger (28 vs 21 KB at budget 1 per minute) and varied two to three times more between
    seeds.
  - Why it doesn't matter: the back test chooses among the ~10 exported candidates, and F1's search already exports
    XGBoost models that work under a strict budget. F1 at 0.85 picks badly only when it alone picks
    (TAP_METRICS.md).
- **Recommendation, revised from TAP_METRICS.md:**
  - Keep `OBJECTIVE=f1`.
  - Switch the back test to `RULE=budget` with the budget you want.
  - `OBJECTIVE=brier` is in the trainer for an A/B on the full data; it is cheap on the server.
- **Expect more taps on the server than these numbers show.**
  - The reduced run's model is weak. On the same held-out rows, at 0.85, it catches 42% of the tap rows at 67%
    precision; the server model catches 81% at 73% (your matrix: the same 17,423 tap rows).
  - At the same false-tap budget, the server model should keep clearly more than 54% of the taps.
  - To get the real numbers, run the back test again on the models you already have, without retraining (below).

## What to expect: the curve

`xgb_rank2` of the reduced F1 run, on all 580 held-out recordings, without band changes:
- Taps: the share of the 4,532 pointer presses that got a click.
- False: clicks per minute of the no-tap recordings (about 32 minutes).
- Weighted: the mean over the movement kinds, with fist and finger counted twice; this is what the budget limits.

| FIRE | Taps | False/min (weighted) | Fist/min | Finger/min | Wrist/min | With band changes: false (weighted) ± SE |
|---|---|---|---|---|---|---|
| 0.60 | 78.5% | 4.65 (3.56) | 2.88 | 5.33 | 7.72 | 4.21 ± 0.51 |
| 0.65 (today's choice) | 76.1% | 3.87 (2.94) | 2.16 | 4.40 | 6.47 | 3.55 ± 0.48 |
| 0.70 | 73.2% | 3.28 (2.39) | 1.08 | 3.86 | 5.35 | 3.05 ± 0.46 |
| 0.75 | 70.6% | 2.76 (2.05) | 1.08 | 3.25 | 4.60 | 2.56 ± 0.44 |
| 0.80 | 67.1% | 2.26 (1.65) | 0.72 | 2.63 | 3.86 | 2.09 ± 0.42 |
| 0.85 | 63.3% | 1.67 (1.17) | 0.36 | 1.93 | 2.99 | 1.56 ± 0.39 |
| 0.90 | 58.2% | 0.93 (0.63) | 0.36 | 0.93 | 1.99 | 1.06 ± 0.37 |
| 0.95 (budget 1/min) | 48.8% | 0.50 (0.31) | 0.00 | 0.46 | 1.12 | 0.61 ± 0.36 |

**Reading the curve:**
- From today's FIRE 0.65 up to 0.85, the false taps fall by more than half (3.9 → 1.7 per minute, fist 2.2 → 0.4) for
  13 points of taps.
- Above 0.85 every step costs more taps.
- Band changes raise the false rate at 0.90 to 1.06 per minute, just over a budget of 1. So 0.95 stays the choice
  even without the one-standard-error margin (`BACKTEST_SE=0`; the margin is ~0.36 per minute on this fold).
- A budget of 1.5 per minute (with the margin) would take 0.90: 58% of taps at 0.9 false taps per minute.
- The held-out fold is the same on the server, so the margin will be about as large there.

The Brier run's pick (`xgb_rank4`) traces almost the same curve on a lower score scale: 67% of taps at 1.8 false
taps per minute at FIRE 0.70, 54% at 0.9 at FIRE 0.85, 46% at 0.46 at FIRE 0.90. At about one false tap per minute it
lets more fists through (1.8 vs 0.4 per minute at the same overall rate) and fewer wrist movements.

## What to expect: both objectives, three seeds

The choice was made on one half of the held-out fold and measured on the other half, both ways; the table shows the
mean ± SD over three Optuna seeds. Recordings are clean, models come from the reduced data, 20 trials per family.

| Objective | Back-test rule | Taps | False/min (weighted) | All no-tap clicks/min | Fist/min | Finger/min | Wrist/min | FIRE | Bytes |
|---|---|---|---|---|---|---|---|---|---|
| F1 | U (today) | 74.0 ± 2.3% | 2.83 ± 0.24 | 3.30 | 2.78 | 4.25 | 4.12 | 0.66 | 10.7 K |
| Brier | U (today) | 63.7 ± 7.1% | 1.54 ± 0.96 | 1.76 | 1.82 | 2.52 | 1.92 | 0.61 | 15.2 K |
| F1 | budget 0.5/min | 41.1 ± 5.1% | 0.28 | 0.38 | 0.10 | 0.51 | 0.51 | 0.91 | 15.6 K |
| Brier | budget 0.5/min | 36.1 ± 5.5% | 0.24 | 0.27 | 0.29 | 0.35 | 0.31 | 0.70 | 28.4 K |
| **F1** | **budget 1/min** | **53.6 ± 2.0%** | **0.70** | 0.95 | 0.67 | 1.10 | 1.70 | 0.88 | 21.4 K |
| Brier | budget 1/min | 52.9 ± 5.5% | 0.61 | 0.85 | 0.38 | 1.15 | 1.33 | 0.68 | 27.9 K |
| F1 | budget 2/min | 65.1 ± 2.5% | 1.63 | 1.99 | 1.52 | 2.55 | 2.62 | 0.78 | 10.8 K |
| Brier | budget 2/min | 66.6 ± 0.7% | 1.53 | 1.88 | 1.33 | 2.48 | 2.42 | 0.49 | 20.7 K |

- **The budget holds on recordings the choice never saw.** With the +1 SE margin, the measured weighted false rate
  was 0.5–0.8 of the budget in every case.
- **Brier with today's U rule is stricter by accident.** Its calibrated scores sit low, and the U rule's FIRE floor
  of 0.60 pushes it to a stricter point; it varied the most between seeds (57–71% of taps).
- **Under the budget rule 34 of the 36 picks were XGBoost**, and every pick under today's rule was. That matches
  what you saw on the device.

## How it works

The trainer: `TAP_F1_OBJECTIVE`, or `make train OBJECTIVE=…`.
- `f1` (default, unchanged) is F1 at 0.85 of the validation rows.
- `brier` is the Brier skill score: 1 − Brier / (p (1 − p)), with p the share of tap rows in the validation fold.
- `logloss` is the log-loss skill score.
- All three are "higher is better", so the study keeps working unchanged, with the model size as the second
  objective, the Pareto front, the top 5 per family exported, and the CV over the training folds.
- A trial with no skill (≤ 0) on its first two folds is pruned, like an all-zero F1 today.
- The Optuna study gets the objective in its name, so studies are never mixed.
- `TAP_F1_OPTUNA_SEED` (42) changes the search path, for A/B runs.

The back test: `BACKTEST_RULE`, or `make train RULE=…`.
- `u` (default, unchanged) is the best U, with FIRE 0.60–0.95.
- `budget` takes, per model, the lowest FIRE in 0.25–0.95 whose weighted false-tap rate stays under
  `BACKTEST_BUDGET` per minute (1 by default, `make train BUDGET=…`):
  - The rate is the mean over the movement kinds with fist and finger counted twice, and the mean over clean,
    placement, hum and rotation.
  - `BACKTEST_SE` standard errors (1) are added to it before the comparison.
- The model is the one with the most taps (band changes included) at its FIRE. Models within one standard error of
  it count as equally good, and among those XGBoost goes first, then the smallest.
- If no model meets the budget with the margin, it tries without the margin. If still none does, it takes today's
  best-U choice; "the fewest false taps" would pick a model that never fires. The firmware files say which case
  happened.
- `backtest.md` lists every FIRE with taps and false taps, with and without band changes.

The firmware: `TG_FIRE_Q20` / `TG_SECOND_Q20` come from the choice, as today.
- With F1 models the FIRE ends up high: 0.80–0.95 at 1 false tap per minute.
- With Brier models it ends up lower, 0.45–0.90, because the score scale is calibrated.
- Nothing changes on the device: the same code, model sizes within the same limit, and FIRE is only a different
  number.

## Getting the real numbers on the server

The back-test rule needs no retraining. On the models you already have:

    BACKTEST_RULE=budget BACKTEST_BUDGET=1 python backtest_tap_f1.py TAP_MODELS_F1_FILEFOLDS
    python export_tap_bundle.py TAP_MODELS_F1_FILEFOLDS        # the firmware files at the new FIRE

`backtest.md` then shows the curve for your model. Choose the budget from it, and for the next training run use
`make train RULE=budget BUDGET=<it>`. An A/B on the objective: `make train OBJECTIVE=brier RULE=budget`.

## Limits

- **Reduced models:** 278 training recordings and 20 trials per family, about half the tap recall of the server
  model. The percentages will move up on the full data. What carries over is how the rules and objectives compare.
- **Clean recordings only for the three-seed estimate:** the back test also averages in band changes; the
  full-fold back tests did, with the same conclusion.
- **Few fist minutes:** about 2.8 minutes in the whole held-out fold. A single fist false tap moves the fist rate by
  0.36 per minute.

Reproduce: research/gesture/tap_objective_estimate.py (the choice on one half, the measurement on the other), after
tap_metric_study.py prepare. The trainer runs: `TAP_F1_OBJECTIVE=f1|brier TAP_F1_OPTUNA_SEED=42|7|13
LEGACY_N_TRIALS=20`.
