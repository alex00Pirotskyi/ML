# Muscle activity · V9.4 regression

V9 trains one continuous LightGBM regressor. Each electrode gets its own 0–1 score from its own raw PSD history. A higher score indicates stronger evidence of activity. The score is uncalibrated and does not measure force. The model has no FIT CHECK, TAP, gesture state, neighboring electrode, waveform length or IMU input.

## Train from the workstation

From the repository root, install the [workstation requirements](../requirements.txt) and start the server.

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity). Set **Optuna trials** (default 40), then choose **Train V9.4 from snapshot** if you have a V9 label cache. Otherwise choose **Rebuild & train V9.4**. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F size check. Leave several GB of memory available. The reference feature matrix alone is about 2.1 GiB.

The worker extracts 100 causal PSD features including differences and ratios. Recursive feature elimination (RFE) runs separately inside each training fold. Optuna compares regression configurations on validation files. The winner goes through final RFE on development files and a full refit before export. The [protocol](PROTOCOL.md) describes how scoring and selection work.

The split uses **recording files only**. All three electrodes and every frame in a file stay together. Different recordings from one person can land in any fold. This evaluates other files and cannot establish performance on new people.

Expand **Optuna trial results** to see the best ten trials and download [all trials](reference/trials.json). Under **Selected features and training files** you can download the [RFE choices](reference/rfe_report.json), [feature map](reference/feature_schema.json) and [LightGBM model](reference/model.txt). The model uses the selected columns in the order recorded in [model.json](reference/model.json).

**Train V9.4 from snapshot** reuses V9.1 through V9.3 raw snapshots and saved reviews. File folds are recalculated on load. The original journal stays keyed to its source queue. Priority clips come first, with stable IDs. Rebuilding can change the source queue when recordings change. The V9.4 selector lists `lp_activity_v9/regression_runs_v94` and the bundled run. Previous runs stay on disk, including V9.3 in `regression_runs_v93`. See [V9.3](https://github.com/alex00Pirotskyi/ML/tree/eda76615add9f614c6e80278cf1e1fe1b520779c/event_workstation/activity_v9), [V9.2](https://github.com/alex00Pirotskyi/ML/tree/c09395b77023fc79f25cfe611e177e0424dd5086/event_workstation/activity_v9) and [V9.1](https://github.com/alex00Pirotskyi/ML/tree/e0235f13f0861fa14fd3451e90146dbfda109109/event_workstation/activity_v9) for previous headers and code.

## What changed

V9.4 refits the selected regression with 12% more weight on zero targets. Labeled REST within 160 ms after local activity gets a further 25%, for a combined 40% increase relative to positives. The same recipe applies to validation replays and the full fit. There is no new runtime threshold, timer or score transformation.

The training pass uses additional evidence from multiple PSD bands on the same electrode to identify faint, sustained activity. An isolated uncertain dip may receive a positive target only with local support. Definite rest, invalid observations and manual decisions block the additional labels. The same rules run on rebuilt and existing snapshots. None of this offline lookahead enters the firmware.

The bundled study used 11,136 soft-protocol rows in 125,712 search samples (8.86%), up from 1,392 in 113,328 (1.23%). It added 63,917 automatic training samples from previously uncertain intervals. There are 87 additional review clips from 29 soft development files and 48 from movement protocols. No manual reviews were used in this run.

## Bundled run

The reference reuses the [40-trial V9.3 study](reference/trials.json) and its fold-local RFE. The recording set, labels, sampled rows, search objective and selected configuration are unchanged. The search selected trial 20, with 24 features and 86 trees. We refit its four validation folds and trained the final model on 3,341,548 development samples. A new workstation training job runs the entire search.

Three weighting choices were evaluated on development files. At a fixed cutoff of 40, the original model stayed high during 4.78% of early rest samples in movement recordings. Giving zero targets 10% or 20% more weight reduced this to 4.37% or 4.08%. The selected combination reduced it to 3.68% and gave the lowest fraction at each tested cutoff (25, 40, 50, 60, 63). Mid and strong coverage at 40 fell from 80.97% and 76.90% to 79.28% and 75.91%.

### Held-out C replay

The [report](reference/report.json) and [archived V9.3 replay](v93_test.json) cover 680 test recordings from the [3,206-file snapshot](reference/manifest.json). The table uses the same cutoff for both exports. The workstation supports every integer cutoff from 1 to 100. The preview does not change the downloaded model.

| Export | Cutoff | Quiet time high | High after activity during motion | Soft hits | Mid coverage | Strong coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V9.3 | 25 | 36.42% | 11.42% | 94.00% | 94.69% | 87.46% |
| V9.4 | 25 | 34.77% | 8.68% | 94.00% | 92.61% | 84.28% |
| V9.3 | 40 | 25.64% | 4.81% | 89.81% | 86.62% | 76.43% |
| V9.4 | 40 | 24.78% | 3.81% | 89.24% | 84.74% | 75.05% |
| V9.3 | 60 | 5.89% | 1.24% | 56.40% | 61.29% | 55.30% |
| V9.4 | 60 | 5.64% | 1.02% | 57.64% | 61.69% | 54.64% |

At a cutoff of 40, high scores during early rest fell by 1.00 percentage point. Mid and strong coverage fell by 1.88 and 1.38 points. Across 892,415 labeled samples, RMSE increased from 0.1942 to 0.2001. The adjustment trades some hold coverage and regression accuracy for lower sensitivity.

A hit requires the labeled electrode to reach the cutoff at least once. Coverage measures time high within labeled holds lasting at least 500 ms. The movement result counts labeled rest samples that remained high within 160 ms after activity in ARM, WRIST, SWIPE and DRAG_AND_DROP recordings. This measures residual scores. Physical release latency requires independent timing.

The 16 presumed quiet recordings may include poor electrode contact. The page shows the share of high quiet time from the largest contributor at each cutoff. No file is discarded for elevated scores. The quiet percentage cannot establish a false press rate. These results use automatic intervals and protocol effort names. New placements and new wearers still require field testing.

## Firmware

Download [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) from the selected run. Check for `LP_ACTIVITY_RUNTIME_VERSION 9` and `LP_ACTIVITY_REGRESSION_REVISION 4`.

1. Call `lp_activity_reset()` at startup, on reconnect or band repositioning, and after gaps over 150 ms. Keep the hand relaxed for 32 fresh spectra per electrode. Starting active can mask a hold. A sudden gain change can raise scores at rest.
2. Call `lp_activity_predict_probabilities(&core, scores)` on raw `emg_psd[0][3][5]` before mean subtraction. Use a float array of length three. The function reuses cached scores on identical spectra.
3. For validity bits use `lp_activity_v9_update(&core, 0, scores)` instead. Pass 1 only once per counter-confirmed fresh triplet. During warmup or invalid input the score is zero and the corresponding bit is clear.
4. Keep reset and prediction in the same translation unit. Compile with `-ffp-contract=off` and without fast-math. Check the final link map and timing on your board.

The reference Cortex-M4F probe linked at **17,086 / 20,480 flash bytes**, including 13,072 bytes of tree data. Static RAM was 3,180 bytes and the compiler stack bound was 720 bytes. Host C matched the float32 leaf-sum reference and integer scores on all 390,019 test frames. Board timing remains unmeasured.
