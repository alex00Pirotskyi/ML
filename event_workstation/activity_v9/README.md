# Muscle activity · V9.3 regression

V9 trains one continuous LightGBM regressor. Each electrode gets its own 0–1 score from its own raw PSD history. A higher score indicates stronger evidence of activity. The score is uncalibrated and does not measure force. The model has no FIT CHECK, TAP, gesture state, neighboring electrode, waveform length or IMU input.

## Train from the workstation

From the repository root, install the [workstation requirements](../requirements.txt) and start the server.

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity). Set **Optuna trials** (default 40), then choose **Train V9.3 from snapshot** if you have a V9 label cache. Otherwise choose **Rebuild & train V9.3**. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F size check. Leave several GB of memory available. The reference feature matrix alone is about 2.1 GiB.

The worker extracts 100 causal PSD features including differences and ratios. Recursive feature elimination (RFE) runs separately inside each training fold. Optuna compares regression configurations on validation files. The winner goes through final RFE on development files and a full refit before export. The [protocol](PROTOCOL.md) describes how scoring and selection work.

The split uses **recording files only**. All three electrodes and every frame in a file stay together. Different recordings from one person can land in any fold. This evaluates other files and cannot establish performance on new people.

Expand **Optuna trial results** to see the best ten trials and download [all trials](reference/trials.json). Under **Selected features and training files** you can download the [RFE choices](reference/rfe_report.json), [feature map](reference/feature_schema.json) and [LightGBM model](reference/model.txt). The model uses the selected columns in the order recorded in [model.json](reference/model.json).

**Train V9.3 from snapshot** reuses V9.1 and V9.2 raw snapshots and saved reviews. File folds are recalculated on load. The original journal stays keyed to its source queue. Priority clips come first, with stable IDs. Rebuilding can change the source queue when recordings change. The V9.3 selector lists `lp_activity_v9/regression_runs_v93` and the bundled run. Earlier linear and regression runs remain on disk in `runs` and `regression_runs`. See [V9.2](https://github.com/alex00Pirotskyi/ML/tree/c09395b77023fc79f25cfe611e177e0424dd5086/event_workstation/activity_v9) and [V9.1](https://github.com/alex00Pirotskyi/ML/tree/e0235f13f0861fa14fd3451e90146dbfda109109/event_workstation/activity_v9) for previous headers and code.

## What changed

The training pass uses additional evidence from multiple PSD bands on the same electrode to identify faint, sustained activity. An isolated uncertain dip may receive a positive target only with local support. Definite rest, invalid observations and manual decisions block the additional labels. The same rules run on rebuilt and existing snapshots. None of this offline lookahead enters the firmware.

The bundled study used 11,136 soft-protocol rows in 125,712 search samples (8.86%), up from 1,392 in 113,328 (1.23%). It added 63,917 automatic training samples from previously uncertain intervals. There are 87 additional review clips from 29 soft development files and 48 from movement protocols. No manual reviews were used in this run.

## Bundled run

**The sensitivity gain comes with more time high at rest.** At the 5% development budget, soft-event hits increased from 44.17% to 56.40%, while actual quiet time high increased from 2.78% to 5.89%. Comparing the same numerical cutoff of 65 on both exports gave 44.17% and 44.05% soft hits respectively. The new training procedure has yet to demonstrate better soft discrimination at equal quiet time.

The [manifest](reference/manifest.json) contains 3,206 recordings. Trial 20 of 40 selected 24 features and 86 trees. The full fit used 3,341,548 eligible development electrode samples. Test RMSE was 0.1942 and MAE was 0.1233 over 892,415 valid labeled samples.

**Use for logging and validation.** The [report](reference/report.json) compares both exports on the same 680 historical test files with unchanged automatic proposals. [V9.2 reference metrics](v92_test.json) come from replaying its C header. Each model has its own cutoff chosen on development files at the specified quiet-time budget. Actual quiet time on the test files differs. No cutoff is embedded in the model.

| Version | Dev budget | Cutoff | Weak hits | Soft hits | Soft coverage | Mid coverage | Strong coverage | Quiet time high | High after activity during motion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9.2 | 1% | 85 | 4.72% | 15.29% | 11.76% | 11.16% | 5.84% | 0.17% | 0.16% |
| 9.3 | 1% | 78 | 8.49% | 21.29% | 18.46% | 20.84% | 18.74% | 0.57% | 0.32% |
| 9.2 | 3% | 72 | 14.06% | 31.48% | 25.52% | 35.38% | 30.76% | 1.36% | 0.58% |
| 9.3 | 3% | 63 | 28.22% | 49.04% | 35.94% | 55.23% | 49.95% | 4.16% | 1.02% |
| 9.2 | 5% | 65 | 22.71% | 44.17% | 33.30% | 49.79% | 48.37% | 2.78% | 0.89% |
| 9.3 | 5% | 60 | 34.42% | 56.40% | 39.87% | 61.29% | 55.30% | 5.89% | 1.24% |

A hit requires the same electrode to reach the cutoff at least once. Weak hits average files equally. Soft hits pool events from four test recordings with the soft designation. Coverage measures time above the cutoff within local events lasting at least 500 ms for each protocol. The last column counts high scores among labeled REST samples within 160 ms after activity on movement files. The [development curves](reference/curves.json) expose other cutoffs.

### Matched quiet-time diagnostic

After selection, replay both C exports over all integer thresholds. Compare mean event hit rates across the same 1–5% range of actual test quiet time high. Interpolate linearly between neighboring points and divide the integrated area by the width of the range. This diagnostic sets no firmware threshold and has no effect on training.

| Version | Weak hits | Soft hits | Mid hits | Strong hits | High after activity during motion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9.2 | 23.34% | 44.88% | 59.64% | 55.29% | 0.94% |
| 9.3 | 22.58% | 42.03% | 58.35% | 53.19% | 0.83% |

The recording protocol indicates intended effort. It cannot establish force or the exact physical boundaries of a hold. Measured release latency during movement, performance across band placements and new-person generalization still need independent tests.

## Firmware

Download [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) from the selected run. Check for `LP_ACTIVITY_RUNTIME_VERSION 9` and `LP_ACTIVITY_REGRESSION_REVISION 3`.

1. Call `lp_activity_reset()` at startup, on reconnect or band repositioning, and after gaps over 150 ms. Keep the hand relaxed for 32 fresh spectra per electrode. Starting active can mask a hold. A sudden gain change can raise scores at rest.
2. Call `lp_activity_predict_probabilities(&core, scores)` on raw `emg_psd[0][3][5]` before mean subtraction. Use a float array of length three. The function reuses cached scores on identical spectra.
3. For validity bits use `lp_activity_v9_update(&core, 0, scores)` instead. Pass 1 only once per counter-confirmed fresh triplet. During warmup or invalid input the score is zero and the corresponding bit is clear.
4. Keep reset and prediction in the same translation unit. Compile with `-ffp-contract=off` and without fast-math. Check the final link map and timing on your board.

The reference Cortex-M4F probe linked at **17,090 / 20,480 flash bytes**, including 13,072 bytes of tree data. Static RAM was 3,180 bytes and the compiler stack bound was 720 bytes. Host C matched the float32 leaf-sum reference and integer scores on all 390,019 test frames. Board timing remains unmeasured.
