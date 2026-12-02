# TAP firmware files: `TAP_testfold0_xgb_rank3_20261130_100734`

Generated 2026-11-30 10:35 UTC by export_tap_bundle.py from the back test (backtest.md).

## Files

- `core_type_def.h`: the firmware's core header (t_core, Lean-lite), unchanged. Every field the model reads is in it, and the model reads no WL, WL_head or WL_tail.
- `tap_gestures.h`: the tap rule with TG_FIRE_Q20 = 18 (0.90), TG_SECOND_Q20 = 15 (0.75) and TG_CONFIRM_MS = 13 (4 runs in a row at 225 Hz: a tap needs the score held that long, never one sample), set by the back test.
- `TAP_testfold0_xgb_rank3_20261130_100734_model.h`: the model as the trainer exported it (XGB, 187 trees, 59 inputs, 24476 bytes of model data). Include it in your model file in place of the TAP_SWIPE model.
- `model_execution.c`: replaces model_execution() and test_air_touch_models() in your file; calls `tap_probability_q20(&m_feat_core)` and `tg_update()`, HID clicks at once (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1).

Keep `lean_lite_features_handler(&m_feat_core)` once per new EMG frame (the model reads cload_lite dev3, fall10, range10, rise10, xm).

## Back test

Held-out fold 0, 584 recordings, through the code above: model_execution.c's HID clicks (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1), nearest-0.05 Q20, from 1.1 s after the stream start. Taps 90.4% (soft 90.7%, 240 bpm 95.4%), false 2.29/min (fist 2.52, finger 3.37, tap on hand 3.26, wrist 0.43, arm 0.00, band 4.47).

| Band change | Taps | False/min | Fist/min | Finger/min | Tap on hand/min |
|---|---|---|---|---|---|
| clean | 90.4% | 2.29 | 2.52 | 3.37 | 3.26 |
| placement | 89.4% | 2.51 | 2.16 | 4.44 | 0.54 |
| hum0 | 90.5% | 2.44 | 2.52 | 4.37 | 1.09 |
| hum1 | 90.5% | 2.54 | 2.88 | 4.52 | 0.82 |
| hum2 | 90.1% | 2.60 | 2.88 | 4.37 | 1.36 |
| hum3 | 90.8% | 2.78 | 3.24 | 4.67 | 2.17 |
| hum4 | 89.4% | 2.11 | 2.88 | 3.60 | 0.54 |
| rotation | 89.3% | 2.44 | 2.16 | 2.99 | 4.35 |

FIRE is the highest within 1 standard error of the best U with band changes (best at 0.90); the model is the best of that U, XGBoost first among the ones as good, then the smallest. Every FIRE is in backtest.md; to move along it, define TG_FIRE_Q20 / TG_SECOND_Q20 at build time.

## Cost

- Flash, Cortex-M4F (clang -Os), the four files together: n/a (no clang).
- Per model run: the full score, 187 trees, 912 tree nodes on average (p99 1008), roughly 7.3-12.8k cycles, plus 59 inputs (168 bytes of helper cache on the stack).
- RAM: 12 bytes of tap-rule state (tg_state_t) and ~10 bytes of counters in model_execution.c.

## Checks

- C replay of 584 held-out recordings through model_execution() and test_air_touch_models() (these files, host build) vs the Python back test: 584 of 584 give identical clicks (C 4449, Python 4449); the Q20 score is identical on 1,136,987 of 1,136,987 rows.
- Host build of the four files with -Wall -Wextra -Werror: clean.
- The two headers core_type_def.h includes (arm_math.h, psd_configuration_table.h) were stand-ins with the recordings' sizes (ACC history 10 x 6 zones, EMG history 15 x 5 zones); diff() and ratio() as in the firmware: ref - den saturated to int16, (ref + 1) / (den + 1).

Fields the model reads:

- `p_core->acc_psd[0][X][0]`
- `p_core->acc_psd[0][X][1]`
- `p_core->acc_psd[0][X][5]`
- `p_core->acc_psd[0][Y][0]`
- `p_core->acc_psd[0][Z][0]`
- `p_core->acc_psd[0][Z][2]`
- `p_core->acc_psd[0][Z][3]`
- `p_core->acc_psd[0][Z][5]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][X][0]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][X][5]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Y][0]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Y][2]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Y][4]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Z][0]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Z][4]`
- `p_core->acc_psd[ACC_PSD_HISTORY_SIZE - 1][Z][5]`
- `p_core->acc_psd_mean[X][0]`
- `p_core->acc_psd_mean[X][1]`
- `p_core->acc_psd_mean[X][4]`
- `p_core->acc_psd_mean[X][5]`
- `p_core->acc_psd_mean[Y][0]`
- `p_core->acc_psd_mean[Y][4]`
- `p_core->acc_psd_mean[Z][0]`
- `p_core->acc_psd_mean[Z][1]`
- `p_core->acc_psd_mean[Z][2]`
- `p_core->acc_psd_mean[Z][3]`
- `p_core->acc_psd_mean[Z][4]`
- `p_core->acc_psd_mean[Z][5]`
- `p_core->acc_rate[X][0]`
- `p_core->acc_rate[Y][5]`
- `p_core->acc_rate[Z][0]`
- `p_core->acc_rate[Z][5]`
- `p_core->cload_lite.dev3[CH1]`
- `p_core->cload_lite.fall10[CH1]`
- `p_core->cload_lite.range10[CH1]`
- `p_core->cload_lite.range10[CH2]`
- `p_core->cload_lite.range10[CH3]`
- `p_core->cload_lite.rise10[CH1]`
- `p_core->cload_lite.rise10[CH2]`
- `p_core->cload_lite.rise10[CH3]`
- `p_core->cload_lite.xm[CH1]`
- `p_core->cload_lite.xm[CH2]`
- `p_core->emg_psd[0][CH1][1]`
- `p_core->emg_psd[0][CH1][2]`
- `p_core->emg_psd[0][CH1][3]`
- `p_core->emg_psd[0][CH1][4]`
- `p_core->emg_psd[0][CH2][3]`
- `p_core->emg_psd[0][CH2][4]`
- `p_core->emg_psd[EMG_PSD_HISTORY_SIZE - 1][CH1][2]`
- `p_core->emg_psd[EMG_PSD_HISTORY_SIZE - 1][CH1][3]`
- `p_core->emg_psd_mean[CH1][1]`
- `p_core->emg_psd_mean[CH1][2]`
- `p_core->emg_psd_mean[CH1][3]`
- `p_core->emg_psd_mean[CH1][4]`
- `p_core->emg_psd_mean[CH2][3]`
- `p_core->emg_psd_mean[CH2][4]`
