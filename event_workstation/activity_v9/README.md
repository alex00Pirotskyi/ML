# Muscle activity · V9.2 regression

V9 trains one continuous LightGBM regressor. Each electrode gets its own 0–1 score from its own raw PSD history. A higher score indicates stronger evidence of activity. The score is uncalibrated and does not measure force. The model has no FIT CHECK, TAP, gesture state, neighboring electrode, waveform length or IMU input.

## Train from the workstation

From the repository root, install the [workstation requirements](../requirements.txt) and start the server.

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity). Set **Optuna trials** (default 40), then choose **Train V9 from snapshot** if you have a V9 label cache. Otherwise choose **Rebuild & train V9**. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F size check. Leave several GB of memory available. The reference feature matrix alone is about 2.1 GiB.

The worker extracts 100 causal PSD features including differences and ratios. Recursive feature elimination (RFE) runs separately inside each training fold. Optuna compares regression configurations on validation files. The winner goes through final RFE on development files and a full refit before export. The [protocol](PROTOCOL.md) describes how scoring and selection work.

The split uses **recording files only**. All three electrodes and every frame in a file stay together. Different recordings from one person can land in any fold. This evaluates other files and cannot establish performance on new people.

Expand **Optuna trial results** to see the best ten trials and download [all trials](reference/trials.json). Under **Selected features and training files** you can download the [RFE choices](reference/rfe_report.json), [feature map](reference/feature_schema.json) and [LightGBM model](reference/model.txt). The model uses the selected columns in the order recorded in [model.json](reference/model.json).

V9.1 raw snapshots and saved reviews are reusable with **Train V9 from snapshot**. File folds are recalculated on load. The original journal stays keyed to its source queue. Rebuilding creates a new queue if its contents change. Earlier linear runs remain in `lp_activity_v9/runs`. The current selector lists only `lp_activity_v9/regression_runs` and the bundled regression. The [previous V9.1 code and header](https://github.com/alex00Pirotskyi/ML/tree/e0235f13f0861fa14fd3451e90146dbfda109109/event_workstation/activity_v9) remain available.

## Bundled run

The [manifest](reference/manifest.json) contains 3,206 recordings. Trial 27 of 40 selected 64 features and 154 trees. The final fit used 3,277,631 eligible development electrode samples. Test regression RMSE was 0.1960 and MAE was 0.1234 over 892,415 labeled, valid electrode samples in the 680 non-diagnostic test files.

**Use for logging and validation.** The [report](reference/report.json) uses automatic interval proposals and presumed quiet periods. No independent reviewer confirmed these labels. The following diagnostics count a hit when a local event reaches a cutoff at least once on the same electrode. Weak sensitivity gives each eligible file equal weight. Sustained coverage measures the fraction of time above the cutoff during events lasting at least 500 ms.

| Development quiet budget | Cutoff out of 100 | Test weak sensitivity | Sustained coverage | Test quiet time high | Episodes per quiet electrode-minute |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1% | 85 | 4.72% | 28.79% | 0.17% | 1.17 |
| 3% | 72 | 14.06% | 50.28% | 1.36% | 10.13 |
| 5% | 65 | 22.71% | 59.57% | 2.78% | 19.48 |

The test exposure is 7.70 quiet electrode-minutes. With cutoff 65 the model reached the cutoff on 257/444 mid-protocol events and 390/688 strong-protocol events. Recording names indicate intended effort. They cannot confirm each contraction or its duration. Weak recall and sustained coverage remain limited. Real release latency during movement and robustness to strap shifts need physical tests. The [development curves](reference/curves.json) let you inspect other cutoffs without changing the exported signal.

## Firmware

Download [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) from the selected run. Check for `LP_ACTIVITY_RUNTIME_VERSION 9` and `LP_ACTIVITY_REGRESSION_REVISION 2`.

1. Call `lp_activity_reset()` at startup, on reconnect or band repositioning, and after gaps over 150 ms. Keep the hand relaxed for 32 fresh spectra per electrode. Starting active can mask a hold. A sudden gain change can raise scores at rest.
2. Call `lp_activity_predict_probabilities(&core, scores)` on raw `emg_psd[0][3][5]` before mean subtraction. Use a float array of length three. The function reuses cached scores on identical spectra.
3. For validity bits use `lp_activity_v9_update(&core, 0, scores)` instead. Pass 1 only once per counter-confirmed fresh triplet. During warmup or invalid input the score is zero and the corresponding bit is clear.
4. Keep reset and prediction in the same translation unit. Compile with `-ffp-contract=off` and without fast-math. Check the final link map and timing on your board.

The reference Cortex-M4F probe linked at **16,378 / 20,480 flash bytes**, including 12,320 bytes of tree data. Static RAM was 3,180 bytes and the compiler stack bound was 880 bytes. Host C matched the float32 leaf-sum reference and integer scores on all 390,019 test frames. Board timing remains unmeasured.
