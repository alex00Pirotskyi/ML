# Muscle activity · V9.5 regression

V9 trains one continuous LightGBM regressor. Each electrode gets its own 0–1 score from its own raw PSD history. A higher score indicates stronger evidence of activity. The score is uncalibrated and does not measure force. The model has no FIT CHECK, TAP, gesture state, neighboring electrode, waveform length or IMU input.

## Train from the workstation

From the repository root, install the [workstation requirements](../requirements.txt) and start the server.

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity). Set **Optuna trials** (default 40), then choose **Train V9.5 from snapshot** if you have a V9 label cache. Otherwise choose **Rebuild & train V9.5**. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F size check. Leave several GB of memory available. The reference feature matrix alone is about 2.1 GiB.

The worker extracts 100 causal PSD features including differences and ratios. Recursive feature elimination (RFE) runs separately inside each training fold. Optuna compares regression configurations on validation files. The winner goes through final RFE on development files and a full refit before export. The [protocol](PROTOCOL.md) describes how scoring and selection work.

The split uses **recording files only**. All three electrodes and every frame in a file stay together. Different recordings from one person can land in any fold. This evaluates other files and cannot establish performance on new people.

Expand **Optuna trial results** to see the best ten trials and download [all trials](reference/trials.json). Under **Selected features and training files** you can download the [RFE choices](reference/rfe_report.json), [feature map](reference/feature_schema.json) and [LightGBM model](reference/model.txt). The model uses the selected columns in the order recorded in [model.json](reference/model.json).

**Train V9.5 from snapshot** reuses V9.1 through V9.4 raw snapshots and saved reviews. File folds are recalculated on load. The original journal stays keyed to its source queue. Priority clips come first, with stable IDs. Rebuilding can change the source queue when recordings change. The V9.5 selector lists `lp_activity_v9/regression_runs_v95` and the bundled run. Previous runs stay on disk, including V9.4 in `regression_runs_v94`. See [V9.4](https://github.com/alex00Pirotskyi/ML/tree/bd8da198fbea2209eb9943ecece2cb133ad8002b/event_workstation/activity_v9), [V9.3](https://github.com/alex00Pirotskyi/ML/tree/eda76615add9f614c6e80278cf1e1fe1b520779c/event_workstation/activity_v9), [V9.2](https://github.com/alex00Pirotskyi/ML/tree/c09395b77023fc79f25cfe611e177e0424dd5086/event_workstation/activity_v9) and [V9.1](https://github.com/alex00Pirotskyi/ML/tree/e0235f13f0861fa14fd3451e90146dbfda109109/event_workstation/activity_v9) for previous headers and code.

## What changed

Optuna now rewards performance in the weakest orientation and penalizes the gap between positions. Each trial uses the same extra weight for labeled rest as the exported model. The new balance parameter adjusts how much underrepresented positions contribute to training, using counts only from the training files of each fold. The C header needs no position input, IMU data or extra state.

### Validation on the bundled study

The first trial replays the V9.4 configuration. A preliminary 40-trial development study informed the choice of the gap penalty and two starting configurations. The final search ran 40 trials using Optuna 5.1.0. The workstation also supports its pinned Optuna 4.x range. TPE proposals after the seeded trials can differ by version. Trial 3 won with 24 features, 57 trees and a balance exponent of 0.045. Both rows use the final V9.5 loss. Previous loss values logged by the V9.4 trainer use a different formula.

| Configuration | Loss | Mean | Weakest | Gap (pp) | Orientation score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9.4 | 0.43307 | 78.31% | 75.94% | 5.05 | 76.37% |
| 9.5 | 0.42054 | 79.63% | 77.41% | 4.82 | 77.79% |

Mean and weakest rates combine hold coverage, low activity between holds and low activity during movement recovery. For each task and cutoff, the weakest rate is the lowest of the three position averages. Gap is the difference between the highest and lowest averages in percentage points. The [protocol](PROTOCOL.md) gives the weights and rules for missing positions.

### Held-out file replay

The [report](reference/report.json) and [archived V9.4 replay](v94_test.json) cover 680 test recordings from the [3,206-file snapshot](reference/manifest.json). Both rows use 40/100 as a diagnostic cutoff. The workstation slider changes only the preview.

| Export | Soft hits | Mid coverage | Strong coverage | High after activity during motion | Quiet time high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9.4 | 89.24% | 84.74% | 75.05% | 3.81% | 24.78% |
| 9.5 | 86.64% | 83.62% | 75.19% | 3.71% | 21.10% |

A hit means the labeled electrode reached the cutoff at least once. Coverage measures time above cutoff during labeled holds of at least 500 ms. Movement recovery counts high scores during labeled rest within 160 ms after local activity. This is a proxy for residual activation. Measuring physical release latency requires independent timing.

All five measures have enough files for validation. The test set has no reverse soft files and no horizontal mid files. Only two measures of rest have at least two test files per orientation. Avoid comparing their combined score to the five-measure validation score. Quiet recordings may have contact problems. The results rely on automatic intervals.

### Extra orientation checks

These [three recordings](orientation_checks) are mostly relaxed with possible light contractions. They preserve the original PSD columns, repeated rows and relative timestamps. Each C export starts fresh on each recording. The percentages below count valid electrode time at or above 40/100, excluding warmup and gaps. These files never enter model selection. They cannot establish a false press rate or isolate wrist orientation from changes in effort or electrode contact.

| Orientation | Distinct PSD frames | Duration | V9.4 high | V9.5 high |
| --- | ---: | ---: | ---: | ---: |
| Horizontal | 1,961 | 42.66 s | 51.38% | 49.48% |
| Vertical | 1,181 | 25.49 s | 28.06% | 22.48% |
| Reverse | 1,209 | 26.08 s | 27.11% | 22.61% |

At 40/100, all three high-time rates decreased, but the range across these three recordings widened from 24.27 to 27.00 percentage points. The horizontal recording had a larger sustained PSD rise across all three electrodes, especially 15–25 seconds into the file. A single mostly relaxed recording per position cannot distinguish posture, contact and actual muscle tone. The improvement in the development score does not establish orientation independence in use.

## Firmware

Download [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) from the selected run. Check for `LP_ACTIVITY_RUNTIME_VERSION 9` and `LP_ACTIVITY_REGRESSION_REVISION 5`.

1. Call `lp_activity_reset()` at startup, on reconnect or band repositioning, and after gaps over 150 ms. Keep the hand relaxed for 32 fresh spectra per electrode. Starting active can mask a hold. A sudden gain change can raise scores at rest.
2. Call `lp_activity_predict_probabilities(&core, scores)` on raw `emg_psd[0][3][5]` before mean subtraction. Use a float array of length three. The function reuses cached scores on identical spectra.
3. For validity bits use `lp_activity_v9_update(&core, 0, scores)` instead. Pass 1 only once per counter-confirmed fresh triplet. During warmup or invalid input the score is zero and the corresponding bit is clear.
4. Keep reset and prediction in the same translation unit. Compile with `-ffp-contract=off` and without fast-math. Check the final link map and timing on your board.

The reference Cortex-M4F probe linked at **16,785 / 20,480 flash bytes**, including 12,768 bytes of tree data. Static RAM was 3,180 bytes and the compiler stack bound was 720 bytes. Host C matched the float32 reference and integer scores on all 390,019 test frames. Board timing remains unmeasured.
