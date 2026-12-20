# Muscle activity · 3 channels

Use [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) directly, or retrain it from the full workstation. The output is a continuous relative EMG level from 0 to 1 per electrode. A quiet finger hold can give low scores. Keep hold state and contact quality separate from these levels.

## Start the workstation

Use a Linux checkout with the original `DATA/DATA_LONG_PRESS` files and the bundled contact model. Install a C compiler and binutils for export. Clang with an ARM backend enables a Cortex-M4F size check. On Ubuntu, `build-essential binutils clang` provides these tools.

From the repository root, in your Python environment, run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation --host 0.0.0.0 --port 8769
```

Open `http://YOUR_SERVER_IP:8769/muscle-activity` on your trusted network. Use the token printed in the terminal. For local-only access omit `--host 0.0.0.0` and use [localhost](http://127.0.0.1:8769/muscle-activity). The isolated `--tap-only` mode does not serve this page.

1. Click **Auto-label & train**. The default is 40 Optuna trials. The server reads the recordings and stores results under the selected state directory in `lp_activity/`. The default state directory is `event_workstation/state/`. Training continues if you close the page.
2. Check **Held-out results**, especially weak activity recall and the rest activation rate. Expand **Activity by group** to inspect bias at different levels. **Train from saved labels** reuses the latest compatible label run.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, model metadata and fitted Python model are available separately. Old V1 labels require a new labeling run.

The FIT CHECK and activity workers share a job lock. Set `LP_ACTIVITY_WORKERS` for labeling processes and `LP_ACTIVITY_THREADS` for LightGBM threads. Each defaults to the smaller of 8 and the available CPU count. Set `LP_ACTIVITY_TRIALS` to change the initial trial count.

## Firmware

Use the existing `t_core` with raw log PSD codes, 15 EMG history slots, WL, both half-window WL fields, `diff`, `ratio` and the five relative Lean-lite fields per channel. See [core_type_def.h](../firmware_templates/core_type_def.h). The predictor uses a single set of trees three times. Initialize both helper pointers. The difference saturates to int16 and the ratio is (a + 1) / (b + 1) in float.

Reset Lean-lite on stream restart or band reattachment. Update it once per completed EMG frame after the WL and PSD update. If TAP already updates it, reuse the same state and skip the second update. Allow at least one second for history to build. Run the predictor once per new EMG frame.

```c
#include "LP_ACTIVITY.h"

float muscle_activity[LP_ACTIVITY_NUM_OUTPUTS];
lp_activity_predict_probabilities(&m_feat_core, muscle_activity);
```

The equivalent alias is `lp_activity_predict_activity`. Check for finite outputs before scaling to 0–100. Missing helper pointers yield NaN. Ignore scores from electrodes rejected by your contact check. Poor contact can mimic contraction. A score of 0.15 is a diagnostic threshold only. Keep the floating-point values when displaying the level.

For host replay, define `LP_ACTIVITY_ARRAY_ONLY` and pass a flat vector with all selected features for CH1, then CH2, then CH3. `LP_ACTIVITY_SCALAR_INPUTS` gives the width per electrode. `LP_ACTIVITY_ARRAY_INPUTS` is the total. The array API returns 0 and fills the outputs with NaN on invalid input. Compile without fast-math and with `-ffp-contract=off`.

## How the trainer works

- Decompressed file hashes remove duplicates before splitting. The split uses the contact study's filename groups, which combine hand and session aliases. These approximate person identities. The fixed fold-0 contact model excludes reserved groups. Development participants can have contributed to the frozen contact teacher.
- On a 10 ms grid, ignore the first second. Keep plausible, unsaturated WL with contact-fault score below 0.2. Require two seconds of good contact per electrode. The table protocol has no wearer and supplies no muscle labels. Off and uncertain electrodes have zero training weight. Other electrodes at the same instant remain eligible.
- The offline target uses 20 log10(WL + 1) above the fifth percentile of the electrode's good-contact frames. A five-tick median within each good interval suppresses spikes. A piecewise linear curve maps 2.5, 4.5, 6, 12 and 21 dB to 0, 0.15, 0.25, 0.60 and 1. These are engineering choices informed by the [LP research](../claude_research_lp/LONG_PRESS_CHANNEL_STATE_RESEARCH_2026-11-17.md). No force sensor was available.
- Sample one observation per 40 ms bin for LP and contact contexts and per 100 ms bin for TAP and SWIPE, capped at 512 per recording. Model inputs are causal. Folder, user, pointer and future values are excluded. Current and historical PSD, WL, Lean-lite, differences and ratios are eligible.
- Search up to 120,000 valid development channel samples. Recursive feature elimination runs separately inside each participant split. The search balances participant error with weak and soft activity sensitivity and false activation at rest. The selected model refits on all valid development channels. Fold 0 stays out of feature selection and model fitting.
- The search reserves 2,560 bytes of the 20,480-byte cap for code. The exporter checks actual static bytes, compiles the C interface, checks predictions and measures the standalone predictor. Without an ARM compiler the host object is only a proxy. Check the final firmware map for the actual linked total, including any additional feature extraction.

## Reference run

[Validation report](reference/validation.json) · [Firmware header](reference/LP_ACTIVITY.h)

The 40-trial run used 2,313 distinct recordings from 2,431 source files and 693,345 development channel observations. Of 11 reserved participant groups, 10 contributed usable labels across 313 recordings. The 94-tree model selected 24 features per channel. Its static data uses 15,416 bytes. Clang 19 measured 16,378 bytes of Cortex-M4F predictor code and constants before final linking. Compiled C matched Python within 0.00000041 on 2,048 three-channel inputs.

| Held-out measure | Result |
| --- | ---: |
| Mean absolute error, 0–1 scale | 0.0901 |
| RMSE | 0.1488 |
| Constant predictor RMSE | 0.3160 |
| Recall for target levels 0.15 to below 0.40 | 83.3% |
| Recall for active samples in soft long presses | 84.2% |
| Activation on reference rest samples at or below 0.08 | 7.0% |

These sample rates use the 0.15 threshold and automatic targets. The model tends to compress strong signals. For target levels of at least 0.60, the mean prediction was 0.59 against a mean target of 0.81. Use the values for relative activity rather than physical grip force.

For a separate check against pointer timing, run

```bash
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h
```

This compiles the header and replays the logged EMG frames through the firmware Lean-lite handler. A response requires two consecutive frames at or above 0.15 on the same electrode within 65 ms of one another. The window spans 300 ms before to 500 ms after pointer down. The model responded in 49 of 49 soft onset windows across seven recordings from two groups, and in 6 of 132 equal-duration quiet windows from four groups. This small check does not establish sustained hold recognition or sensitivity for all new wearers.
