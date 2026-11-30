# TAP back test: held-out fold 0, 584 recordings

Every row scored, then what the firmware runs (model_execution.c + tap_gestures.h): q = the model's nearest-0.05 Q20 (FIRE 0.70 fires from p >= 0.675), the tap rule from 1.1 s after the stream start, a tap once q has stayed >= FIRE on every model run for 13 ms (TG_CONFIRM_MS; at 225 Hz 4 runs in a row), 150 ms refractory, the next tap 150..400 ms later after a dip below 0.20 with q >= SECOND (FIRE - 0.15) held 13 ms too; HID clicks (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1): one click per tap at once. taps = pointer presses matched by a click -100..+250 ms; false = clicks per minute of the no-tap recordings. U = taps (%) - 2 x the mean false rate over the movement kinds (fist, finger and tap on hand count twice); U with band changes = the mean of U over clean, placement, hum (mean of the zones) and rotation. FIRE per model: the highest whose U with band changes is within 1 standard error(s) of its best (thin evidence leans to fewer false taps). Model: the best U with band changes; the models within 1 standard error(s) of it (*) are as good, XGBoost first, then the smallest.

**Chosen: `TAP_testfold0_xgb_rank3_20261130_100734` (XGBoost, 24476 bytes), FIRE 0.90, SECOND 0.75.** Taps 90.4%, false 2.29/min (fist 2.52, finger 3.37, tap on hand 3.26).

Held-out exposure: 2477 tap presses, 139 double-tap pairs, 1886 single taps, 32.7 minutes of no-tap recordings (fist 2.8, finger 13.1, tap on hand 3.7); one false event in the fist recordings is 0.36 per minute.

| Model | Type | Bytes | FIRE | U | Taps | Soft | 240 bpm | Doubles clicked twice | Singles with an extra click | False/min | Fist/min | Finger/min | Tap on hand/min | Wrist/min | Arm/min | Band/min | U with band changes | Best of it (FIRE) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **TAP_testfold0_xgb_rank3_20261130_100734** * | XGBoost | 24476 | 0.90 | 85.7 | 90.4% | 90.7% | 95.4% | 89.2% | 2.7% | 2.29 | 2.52 | 3.37 | 3.26 | 0.43 | 0.00 | 4.47 | 85.3 | 85.3 (0.90) |
| TAP_testfold0_xgb_rank1_20261130_100734 * | XGBoost | 40996 | 0.90 | 85.2 | 89.1% | 90.3% | 92.9% | 86.3% | 2.1% | 1.89 | 1.44 | 2.60 | 2.72 | 0.21 | 0.00 | 5.82 | 84.7 | 85.1 (0.85) |
| TAP_testfold0_xgb_rank2_20261130_100734 * | XGBoost | 33272 | 0.90 | 84.8 | 88.6% | 86.3% | 92.3% | 87.8% | 1.8% | 1.80 | 1.80 | 1.99 | 2.17 | 0.85 | 0.51 | 5.82 | 84.5 | 84.7 (0.85) |
| TAP_testfold0_lgbm_rank1_20261130_100734 * | LightGBM | 82120 | 0.95 | 85.2 | 89.0% | 89.6% | 92.9% | 88.5% | 2.3% | 1.71 | 1.80 | 2.14 | 3.26 | 0.43 | 0.00 | 4.03 | 84.5 | 84.5 (0.90) |
| TAP_testfold0_lgbm_rank5_20261130_100734 * | LightGBM | 42328 | 0.95 | 84.3 | 88.7% | 88.2% | 95.4% | 87.1% | 2.3% | 2.02 | 2.16 | 2.53 | 3.26 | 0.85 | 0.00 | 4.92 | 83.8 | 84.5 (0.90) |
| TAP_testfold0_lgbm_rank2_20261130_100734 * | LightGBM | 67112 | 0.95 | 84.7 | 89.4% | 90.0% | 93.9% | 87.1% | 2.7% | 1.93 | 1.80 | 1.99 | 5.71 | 0.21 | 0.00 | 4.47 | 84.3 | 84.5 (0.90) |
| TAP_testfold0_lgbm_rank4_20261130_100734 * | LightGBM | 44916 | 0.95 | 84.1 | 89.3% | 89.1% | 94.4% | 83.5% | 2.5% | 2.44 | 2.88 | 3.29 | 4.35 | 0.85 | 0.00 | 4.03 | 84.4 | 84.4 (0.90) |
| TAP_testfold0_lgbm_rank3_20261130_100734 | LightGBM | 54140 | 0.95 | 83.8 | 88.6% | 88.4% | 92.9% | 86.3% | 2.3% | 2.20 | 2.16 | 2.60 | 3.26 | 0.64 | 0.34 | 6.71 | 83.9 | 83.9 (0.95) |
| TAP_testfold0_xgb_rank4_20261130_100734 | XGBoost | 21572 | 0.95 | 83.5 | 88.3% | 87.2% | 93.9% | 87.1% | 2.3% | 2.29 | 2.16 | 2.68 | 3.53 | 1.07 | 0.51 | 5.82 | 83.3 | 83.5 (0.90) |
| TAP_testfold0_xgb_rank5_20261130_100734 | XGBoost | 16004 | 0.95 | 83.4 | 88.1% | 86.1% | 94.4% | 87.1% | 2.2% | 2.11 | 2.16 | 2.60 | 4.08 | 0.85 | 0.00 | 4.47 | 82.8 | 83.1 (0.90) |

Chosen model, every FIRE (SECOND = FIRE - 0.15; +- one standard error):

| FIRE | U | Taps | Doubles clicked twice | Singles with an extra click | False/min | Fist/min | Finger/min | Tap on hand/min | Next-tap clicks/min | Clicks no press explains in tap recordings/min | U with band changes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.60 | 74.5 +- 1.6 | 96.0% | 93.5% | 6.8% | 9.99 | 11.88 | 12.49 | 19.30 | 2.23 | 16.32 | 76.1 +- 1.5 |
| 0.65 | 77.6 +- 1.4 | 95.4% | 93.5% | 5.9% | 8.37 | 9.72 | 10.88 | 15.22 | 1.59 | 15.57 | 78.8 +- 1.4 |
| 0.70 | 79.3 +- 1.4 | 95.0% | 92.8% | 5.2% | 7.36 | 7.92 | 9.58 | 13.86 | 1.31 | 14.95 | 80.9 +- 1.3 |
| 0.75 | 82.3 +- 1.3 | 94.5% | 92.8% | 4.7% | 5.84 | 6.48 | 7.97 | 10.33 | 0.95 | 14.29 | 82.7 +- 1.2 |
| 0.80 | 84.0 +- 1.2 | 93.6% | 92.8% | 4.1% | 4.58 | 4.32 | 6.13 | 8.43 | 0.61 | 13.46 | 84.5 +- 1.1 |
| 0.85 | 85.2 +- 1.1 | 92.2% | 89.9% | 3.4% | 3.27 | 3.24 | 4.29 | 6.25 | 0.43 | 12.77 | 85.0 +- 1.1 |
| 0.90 (chosen) | 85.7 +- 1.0 | 90.4% | 89.2% | 2.7% | 2.29 | 2.52 | 3.37 | 3.26 | 0.24 | 11.75 | 85.3 +- 1.0 |
| 0.95 | 84.3 +- 1.0 | 86.6% | 86.3% | 1.7% | 1.13 | 1.44 | 1.53 | 0.82 | 0.06 | 10.63 | 83.6 +- 1.0 |
| 1.00 | 73.2 +- 1.1 | 74.0% | 73.4% | 1.2% | 0.28 | 1.08 | 0.15 | 0.00 | 0.03 | 8.39 | 72.1 +- 1.1 |

Band changes (tap_f1_augment.stress, each held-out recording its own random draw), at each model's FIRE, the best models:

| Model | Change | U | Taps | False/min | Fist/min | Finger/min | Tap on hand/min |
|---|---|---|---|---|---|---|---|
| TAP_testfold0_xgb_rank3_20261130_100734 | clean | 85.7 | 90.4% | 2.29 | 2.52 | 3.37 | 3.26 |
| TAP_testfold0_xgb_rank3_20261130_100734 | placement | 85.4 | 89.4% | 2.51 | 2.16 | 4.44 | 0.54 |
| TAP_testfold0_xgb_rank3_20261130_100734 | hum0 | 86.3 | 90.5% | 2.44 | 2.52 | 4.37 | 1.09 |
| TAP_testfold0_xgb_rank3_20261130_100734 | hum1 | 86.3 | 90.5% | 2.54 | 2.88 | 4.52 | 0.82 |
| TAP_testfold0_xgb_rank3_20261130_100734 | hum2 | 85.5 | 90.1% | 2.60 | 2.88 | 4.37 | 1.36 |
| TAP_testfold0_xgb_rank3_20261130_100734 | hum3 | 85.8 | 90.8% | 2.78 | 3.24 | 4.67 | 2.17 |
| TAP_testfold0_xgb_rank3_20261130_100734 | hum4 | 85.7 | 89.4% | 2.11 | 2.88 | 3.60 | 0.54 |
| TAP_testfold0_xgb_rank3_20261130_100734 | rotation | 84.1 | 89.3% | 2.44 | 2.16 | 2.99 | 4.35 |
| TAP_testfold0_xgb_rank1_20261130_100734 | clean | 85.2 | 89.1% | 1.89 | 1.44 | 2.60 | 2.72 |
| TAP_testfold0_xgb_rank1_20261130_100734 | placement | 84.9 | 88.9% | 2.17 | 1.80 | 3.14 | 1.36 |
| TAP_testfold0_xgb_rank1_20261130_100734 | hum0 | 86.6 | 89.7% | 1.93 | 1.80 | 3.52 | 0.27 |
| TAP_testfold0_xgb_rank1_20261130_100734 | hum1 | 86.8 | 90.1% | 1.99 | 1.80 | 3.52 | 0.27 |
| TAP_testfold0_xgb_rank1_20261130_100734 | hum2 | 86.3 | 89.7% | 1.96 | 2.16 | 3.29 | 0.27 |
| TAP_testfold0_xgb_rank1_20261130_100734 | hum3 | 85.6 | 89.5% | 2.08 | 2.16 | 3.29 | 1.63 |
| TAP_testfold0_xgb_rank1_20261130_100734 | hum4 | 85.6 | 88.7% | 1.77 | 1.80 | 2.99 | 0.27 |
| TAP_testfold0_xgb_rank1_20261130_100734 | rotation | 82.5 | 87.2% | 2.02 | 1.80 | 2.14 | 3.81 |
| TAP_testfold0_xgb_rank2_20261130_100734 | clean | 84.8 | 88.6% | 1.80 | 1.80 | 1.99 | 2.17 |
| TAP_testfold0_xgb_rank2_20261130_100734 | placement | 84.4 | 88.0% | 1.93 | 2.16 | 2.91 | 0.54 |
| TAP_testfold0_xgb_rank2_20261130_100734 | hum0 | 85.6 | 88.7% | 1.83 | 2.16 | 3.06 | 0.00 |
| TAP_testfold0_xgb_rank2_20261130_100734 | hum1 | 85.8 | 88.9% | 1.77 | 2.16 | 2.83 | 0.00 |
| TAP_testfold0_xgb_rank2_20261130_100734 | hum2 | 85.4 | 88.5% | 1.83 | 1.44 | 2.99 | 0.82 |
| TAP_testfold0_xgb_rank2_20261130_100734 | hum3 | 85.2 | 88.9% | 1.86 | 2.52 | 2.68 | 1.36 |
| TAP_testfold0_xgb_rank2_20261130_100734 | hum4 | 85.2 | 87.8% | 1.56 | 1.44 | 2.53 | 0.27 |
| TAP_testfold0_xgb_rank2_20261130_100734 | rotation | 83.3 | 87.8% | 1.96 | 1.80 | 1.92 | 3.81 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | clean | 85.2 | 89.0% | 1.71 | 1.80 | 2.14 | 3.26 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | placement | 84.6 | 88.6% | 2.11 | 2.16 | 3.06 | 1.63 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | hum0 | 86.2 | 89.5% | 1.89 | 2.16 | 3.37 | 0.54 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | hum1 | 85.5 | 89.1% | 1.96 | 2.52 | 3.22 | 0.27 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | hum2 | 85.5 | 89.7% | 1.99 | 3.24 | 2.76 | 1.63 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | hum3 | 84.8 | 89.3% | 2.26 | 3.60 | 3.37 | 1.63 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | hum4 | 85.7 | 88.8% | 1.65 | 2.52 | 2.60 | 0.27 |
| TAP_testfold0_lgbm_rank1_20261130_100734 | rotation | 82.4 | 87.3% | 2.08 | 1.80 | 2.14 | 4.62 |
