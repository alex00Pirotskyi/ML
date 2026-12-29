# Muscle activity · V12, V11.1, V11, V10.2, V10.1, V10 and V9.5

V12 evaluates stability inside each effort zone and compares two labeling strategies. V11.1 adds four effort zones to V11. V11 trains a continuous per-electrode regression model for relaxed readings, uninterrupted holds and timely releases. V10.2 adds five PSD-based `cload_lite` candidates to the V10.1 workflow. V10.1 selects a binary classifier for whole holds and timely releases. V10 selects a binary classifier on local activity and orientation. V9.5 trains a LightGBM regressor for graded activity evidence. Each electrode gets its own 0–1 score from its own raw PSD history. A higher score indicates stronger evidence of activity. The score is uncalibrated and does not measure force. The model has no FIT CHECK, TAP, gesture state, neighboring electrode, waveform length or IMU input.

## Train from the workstation

From the repository root, install the [workstation requirements](../requirements.txt) and start the server.

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

### V12 hold stability

Run `make` in the activated server environment for the latest code. Open the printed network link from another computer, or [V12 Hold stability](http://127.0.0.1:8765/muscle-activity/v12) from the server itself. Choose **Bundled V12 · 400 trials** to download [LP_ACTIVITY.h](v12_reference/LP_ACTIVITY.h) immediately. Check for `LP_ACTIVITY_RUNTIME_VERSION 12` and `LP_ACTIVITY_REGRESSION_REVISION 1`.

**Train V12 from snapshot** reuses the same review journal and source files. Choose **Rebuild & train V12** if the source files changed. Keep the original PSD files available for pointer replay. Each run goes into `lp_activity_v9/regression_runs_v12`. V11.1 remains selectable on its own page.

The [research and validation report](V12_RESEARCH.md) explains the [label comparison](v12_reference/rfe_report.json), [400 trials](v12_reference/trials.json), [selection](v12_reference/selection.json), [firmware replay](v12_reference/report.json) and further tests on the band. The [protocol](PROTOCOL.md#v12-hold-stability) documents the new loss.

Use `lp_activity_predict_probabilities(&m_feat_core, activity)` as before. If firmware knows when new spectra arrive, `lp_activity_v12_update(&m_feat_core, counted, activity)` returns validity bits. Set `counted` only on a counter-confirmed fresh triplet. The V11 counter-aware function is an alias. Call `lp_activity_reset()` in the same translation unit after a refit, reconnect, startup or PSD gap over 150 ms. Keep the hand relaxed for 32 fresh spectra. Detect stale data in the caller. Duplicate inputs can return the last score until reset. Build with `-ffp-contract=off` and fast math disabled.

**Bent wrist · no finger gestures** shows a [separate horizontal challenge](bent_wrist_checks/README.md) for the bundled V12 model and new V12 runs. The nine recordings are evaluated after selection and never treated as quiet training labels.

### V11.1 four zones

Open [V11.1 Four zones](http://127.0.0.1:8765/muscle-activity/v11.1) and choose **Download V11.1 LP_ACTIVITY.h** for the [bundled model](v111_reference/LP_ACTIVITY.h). It keeps the [V11 firmware calls and warmup](#v11-regression). Check for `LP_ACTIVITY_RUNTIME_VERSION 11` and `LP_ACTIVITY_REGRESSION_REVISION 2`. Use the three output scores as before. For a single display value during testing, take the largest valid channel and truncate 100 times its score. Leave the release handler on its three separate channel inputs.

Use **Train V11.1 from snapshot** to generate the new targets from existing labels. Use **Rebuild & train V11.1** if the recording files changed. New results go to `lp_activity_v9/regression_runs_v111`. V11 and its history remain available separately. The [protocol](PROTOCOL.md#v111-four-zones) explains the local evidence required to adjust an automatic label.

The bundled model used [400 Optuna trials](v111_reference/trials.json) and [file-only RFE](v111_reference/rfe_report.json). [Trial 305](v111_reference/selection.json) retained 64 of 105 inputs including all five PSD Lite features. After scaling, the development medians were 45 for soft, 70 for mid and 75 for strong. The linked Cortex-M4F test used 18,425 bytes of flash and 3,540 bytes of static RAM. Compiled integer outputs matched replay across 390,019 test frames.

#### Historical comparison

The [report](v111_reference/report.json) compares the same 680 historical files, including 16 quiet files. The table uses the strongest channel at each sample. Each file counts equally. Hold interiors exclude the first and last 300 ms. The effort labels describe instructions and are only approximate. These recordings were inspected during development.

| Cue and target | V11 median | V11.1 median | V11 time in zone | V11.1 time in zone |
| --- | ---: | ---: | ---: | ---: |
| Relaxed 0–24 | 0 | 0 | 90.2% | 89.4% |
| Soft 25–49 | 23 | 35 | 8.0% | 29.0% |
| Mid 50–74 | 73 | 47 | 32.4% | 33.0% |
| Strong 75–100 | 81 | 82 | 67.7% | 78.3% |

At 150 Hz the fraction of hold time at or above 25 increased from 48.4% to 56.7% for soft, from 91.5% to 91.6% for mid and from 99.5% to 99.8% for strong. Mid still reads low on the two test files with 15 eligible holds. The simulated release rule ended 6 of those 15 early in both versions. It ended 0 of 14 strong holds early with V11.1 versus 2 with V11. Strong releases within ±300 ms of the marker rose from 2 to 9. Mid releases in that window fell from 7 to 6. Swipe releases rose from 174 to 177 out of 500. Pointer markers only approximate contact.

Quiet time at zero fell from 86.7% to 85.4%. Time at or above 50 fell from 6.4% to 1.1%. In three separate mostly relaxed pose checks, any channel reached 25 for 55.2% of horizontal, 0.0% of vertical and 9.9% of reverse time. Those checks may include slight contractions. Test horizontal rest, mid holds and moving releases on fresh recordings before switching firmware.

### V11 regression

Open [V11 Regression](http://127.0.0.1:8765/muscle-activity/v11). Select the bundled run to download the [tested header](v11_reference/LP_ACTIVITY.h) immediately. Its [test report](v11_reference/report.json), [feature selection](v11_reference/rfe_report.json), [selected settings](v11_reference/selection.json) and [trial history](v11_reference/trials.json) are included.

For a new model, keep **400 Optuna trials** and select **Train V11 from snapshot**. Use **Rebuild & train V11** for a new dataset. Keep the original PSD files with their pointer markers available in the repository. The trainer uses the shared activity review journal and saves each V11 model separately under `lp_activity_v9/regression_runs_v11`. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F flash check.

Choose **Download V11 LP_ACTIVITY.h**. Replace the previous activity header, use one translation unit and check for `LP_ACTIVITY_RUNTIME_VERSION 11` and `LP_ACTIVITY_REGRESSION_REVISION 1`. No changes to `core_type_def.h` are required. Call `lp_activity_reset()` at startup, after refitting the band or reconnecting and after gaps longer than 150 ms. Relax the hand during the first 32 fresh spectra.

```c
float activity[3];
lp_activity_predict_probabilities(&m_feat_core, activity);
```

This call returns the final V11 scores directly. If a hardware counter is available, use `lp_activity_v11_update(&m_feat_core, fresh, activity)` instead. Set `fresh` once per confirmed new spectrum. Its return value has one validity bit per channel. Invalid spectra and warmup produce zero and should be excluded when measuring quiet time. Compile with `-ffp-contract=off` and without fast math for replay parity.

High coverage can coexist with an early release when a single electrode stays active. Compare the gap counts with the two-channel firmware replay. The 150 Hz, 50 Hz and 46 Hz options change the replay rate only. The model uses fresh PSD updates. Measure performance on the band before changing the release rule. See the [selection protocol](PROTOCOL.md#v11-regression) for label assumptions and limitations.

#### Bundled V11 replay

The bundled run used 400 trials and selected trial 322. RFE retained 40 inputs including all five PSD Lite features. The linked Cortex-M4F test build used 17,383 bytes of flash and 3,540 bytes of static RAM. Its compiled score stream matched validation on 390,019 frames from 680 historical test files. The same historical set was inspected during development, including before revising the return to rest. Calibration parameters were fitted on out-of-fold development predictions. Treat this as a comparison on known recordings.

| Measure at 150 Hz | V9.5 | V10.2 | V11 |
| --- | ---: | ---: | ---: |
| All scores zero in 16 quiet files | 3.4% | 0.0% | 86.7% |
| Any score ≥25 in quiet files | 57.2% | 62.0% | 9.8% |
| Any score ≥25 in labeled rest in 11 hold files | 16.8% | 19.3% | 34.2% |
| Mid coverage | 86.0% | 90.0% | 91.5% |
| Strong coverage | 94.3% | 95.3% | 99.5% |
| Soft coverage | 72.3% | 78.2% | 48.4% |
| Early releases on mid and strong holds | 21/29 | 9/29 | 8/29 |
| Swipes released within ±300 ms | 305/500 | 236/500 | 174/500 |

V11 favors quiet recordings and mid and strong holds. Soft coverage and swipe timing suffer. In three separate mostly relaxed recordings, any channel reached 25 for 52.5% of horizontal time, 0.0% of vertical time and 1.2% of reverse time. The recordings can include slight contractions. Test fresh horizontal rest and release during movement on the band before using this model to control clicks.

### V10.2 and V10.1 binary

Open [V10.2 Binary · PSD Lite](http://127.0.0.1:8765/muscle-activity/v10.2). Choose **Train V10.2 from snapshot** with existing labels, or **Rebuild & train V10.2** after changing files. The default is 400 Optuna trials. This page stores new runs in `lp_activity_v9/binary_runs_v102`. Earlier training histories remain independent. See the [bundled header](lite_reference/LP_ACTIVITY.h), [report](lite_reference/report.json), [RFE selections](lite_reference/rfe_report.json) and [all trials](lite_reference/trials.json).

Check for `LP_ACTIVITY_RUNTIME_VERSION 10` and `LP_ACTIVITY_BINARY_REVISION 3` in a V10.2 export. The existing `lp_activity_predict_probabilities`, `lp_activity_reset` and `lp_activity_v10_update` API remains unchanged. The activity header owns its PSD history. No extra call or change to `core_type_def.h` is required.

Open [V10.1 Binary · Hold & release](http://127.0.0.1:8765/muscle-activity/v10.1). Choose **Train V10.1 from snapshot** to reuse existing labels. Choose **Rebuild & train V10.1** if recordings changed. The original compressed recordings must still be available for timing. Saved runs use `lp_activity_v9/binary_runs_v101`. The [bundled header](timed_reference/LP_ACTIVITY.h), [report](timed_reference/report.json) and [selected features](timed_reference/model.json) work without a local training run.

Check the run ID and trial count before exporting. For V10.1, look for `LP_ACTIVITY_RUNTIME_VERSION 10` and `LP_ACTIVITY_BINARY_REVISION 2`. Use the V10 API described below. The feature extractor and `core_type_def.h` are unchanged.

### Experimental zero baseline

1. Open [Experimental · Zero baseline](http://127.0.0.1:8765/muscle-activity/experimental). Keep **Filter trials** at **400** to repeat the bench study.
2. Choose **Train experimental from snapshot** if your recordings are unchanged. Use **Rebuild & train experimental** for the first run without a snapshot or after changing files. Both options use the shared activity review journal. You can skip training V10.2 separately.
3. Compare quiet time, time at or above 25/100, hold coverage and early releases on the same files. Choose **Download paired LP_ACTIVITY.h** for side-by-side logging. Experimental runs have their own history under `lp_activity_v9/experimental_runs_v102`.

Use the full checkout with original PSD recordings, pointer markers and a host C compiler. A probability log alone cannot reproduce the inputs. The Cortex-M4F flash check needs clang, lld and binutils. Check for a verified size within 20,480 bytes before testing on hardware.

The worker repeats RFE from 105 PSD features and refits V10.2 using the bundled trial 246 settings. It trains a second, 19-input logistic classifier on existing features and uses its score to open or close each channel's filter. The Optuna trials tune the filter. File folds 1–4 supply out-of-fold predictions, with separate feature selection for each training split. The filter rewards quiet outputs, mid and strong hold coverage, hold survival and timely release, with less weight on soft holds. The objective also tests synthetic feature changes. Higher utility wins and values can exceed one.

After selection, fold 0 is replayed with both outputs from the compiled header. The three orientation recordings are additional checks. The quiet labels from `NOTHING` and `CONNECTED` recordings are provisional and may include light contractions or contact problems. Use the release counts alongside coverage. A single early drop can break a hold even with high coverage.

Look for `LP_ACTIVITY_ZERO_CANDIDATE 1`. Keep the usual update and read the second output in the same translation unit, once per update.

```c
float activity[3], candidate[3];
lp_activity_predict_probabilities(&m_feat_core, activity);
uint8_t valid = lp_activity_get_zero_candidate(candidate);
```

If you already call `lp_activity_v10_update`, read the candidate after that call instead. Bit `c` of `valid` identifies valid channel `c` (0–2). Keep the existing reset and warmup handling. The original score remains in `activity`. Log the candidate separately and keep it out of the release handler. In the original 400-trial replay it released early on 7 of 14 strong holds and 11 of 15 mid holds. These are simulated releases relative to pointer markers.

### Other training options

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity). Set **Optuna trials** (default 400), then choose **Train V9.5 from snapshot** if you have a V9 label cache. Otherwise choose **Rebuild & train V9.5**. Install a host C compiler for training and clang, lld and binutils for the Cortex-M4F size check. Leave several GB of memory available. The reference feature matrix alone is about 2.1 GiB.

Use [V10 Binary](http://127.0.0.1:8765/muscle-activity/v10) to train just the classifier. For a matched experiment open [V9.5 vs V10](http://127.0.0.1:8765/muscle-activity/compare). Choose **Train both from snapshot** for existing labels, or **Rebuild & train both** after adding files. The worker runs V9.5 first, then V10 with the same labels and reviews. The default is **400 trials each**. You may close the browser while the server runs. A completed pair has the same run ID in both lists.

The worker extracts 100 causal PSD features (105 for V10.2) including differences and ratios. Recursive feature elimination (RFE) runs separately inside each training fold. Each model has its own Optuna search on validation files. The winner goes through final RFE on development files and a full refit before export. The [protocol](PROTOCOL.md) describes how scoring and selection work.

The split uses **recording files only**. All three electrodes and every frame in a file stay together. Different recordings from one person can land in any fold. This evaluates other files and cannot establish performance on new people.

Expand **Optuna trial results** to see the best ten trials and download [all trials](reference/trials.json). Under **Selected features and training files** you can download the [RFE choices](reference/rfe_report.json), [feature map](reference/feature_schema.json) and [LightGBM model](reference/model.txt). The model uses the selected columns in the order recorded in [model.json](reference/model.json).

**Train V9.5 from snapshot** reuses V9.1 through V9.4 raw snapshots and saved reviews. File folds are recalculated on load. The original journal stays keyed to its source queue. Priority clips come first, with stable IDs. Rebuilding can change the source queue when recordings change. The V9.5 selector lists `lp_activity_v9/regression_runs_v95` and the bundled run. Previous runs stay on disk, including V9.4 in `regression_runs_v94`. See [V9.4](https://github.com/alex00Pirotskyi/ML/tree/bd8da198fbea2209eb9943ecece2cb133ad8002b/event_workstation/activity_v9), [V9.3](https://github.com/alex00Pirotskyi/ML/tree/eda76615add9f614c6e80278cf1e1fe1b520779c/event_workstation/activity_v9), [V9.2](https://github.com/alex00Pirotskyi/ML/tree/c09395b77023fc79f25cfe611e177e0424dd5086/event_workstation/activity_v9) and [V9.1](https://github.com/alex00Pirotskyi/ML/tree/e0235f13f0861fa14fd3451e90146dbfda109109/event_workstation/activity_v9) for previous headers and code.

## V10.2 vs V10.1

The **PSD Lite** panel shows the five new candidates, the number of folds that kept each at the selected width and the final selection. Expand the feature comparison to see how V10.1 performed, what happened when the feature pool alone changed and what tuning achieved on identical validation intervals. The [protocol](PROTOCOL.md) defines each calculation.

**Hold and release** compares the exported V10.2 model with the latest matching local V10.1 at training time or the bundled V10.1. For a new dataset, run V10.1 first and V10.2 second from the same snapshot and review history. Without a match, the test page shows V10.2 alone. The 60-second replay repeats short held-out PSD intervals to check for adaptation. It cannot establish performance during actual minute-long holds.

### V10.2 reference results

Both searches completed 400 trials on the same file folds. On 2,296 validation intervals, the weighted hold and release score was 48.44% for V10.1. Using the same settings with 105 candidates gave 45.62% in the first V10.2 trial. Tuning brought it to 47.33% in trial 246. This composite score accounts for both early releases and holds that never release.

The winning configuration kept 64 inputs and 68 trees. At that width RFE retained all five PSD Lite inputs in each validation fold and in the final fit. They account for 352 of 1,088 splits. Split counts indicate use, and the matched replay below measures performance.

| Input | Tree splits |
| --- | ---: |
| `rise10` | 30 |
| `fall10` | 49 |
| `range10` | 17 |
| `dev3` | 176 |
| `xm` | 80 |

**Keep V10.1 for release-sensitive testing.** V10.2 reduced premature releases on strong holds from 3 to 1, but late releases increased from 4 to 8. One strong release in each model remained unobserved after 500 ms. V10.2 lost 21 on-time swipes and 3 on-time drags. Its orientation score on the reserved files rose from 86.91% to 87.31%, while the combined hold and release score fell from 50.22% to 48.33%. V10.1 also led on this combined score in the 46 and 50 Hz replays.

Both exported C models saw the same 655 eligible intervals at a simulated 150 Hz handler rate. The table counts first releases within 300 ms on either side of pointer-up for holds and drags. Swipes allow 0–300 ms after pointer-up. A release requires at least two channels at or below 10/100 for four consecutive handler calls.

| Protocol | Files | V10.1 on time | V10.2 on time | Files improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| Strong | 4 | 6/14 | 4/14 | 0 / 2 / 2 |
| Mid | 2 | 7/15 | 7/15 | 1 / 0 / 1 |
| Soft | 4 | 6/31 | 6/31 | 0 / 4 / 0 |
| Drag | 12 | 57/90 | 54/90 | 2 / 5 / 5 |
| Swipe | 114 | 257/500 | 236/500 | 1 / 94 / 19 |
| Other | 1 | 0/5 | 0/5 | 0 / 1 / 0 |

The workstation percentages weight each file equally. Strong hold coverage at 25/100 increased from 92.38% to 95.26%. Mid coverage went from 91.29% to 89.97% and soft coverage from 78.11% to 78.18%. Two-channel quiet time 200–400 ms after strong holds fell from 45.56% to 42.64%. These are historical pointer-based estimates. There were only two mid and four strong files. The simulated 60-second repeats also showed lower final coverage for V10.2 across all three efforts. Real long holds and physical release times require separate device tests.

The Cortex-M4F probe linked at **18,196 / 20,480 bytes** including 13,600 bytes of trees. Static RAM was 3,480 bytes and the compiler stack bound was 904 bytes. The compiled C and float32 reference agreed on all 390,019 held-out frames. Timing on the band remains unmeasured.

## V10.1 hold and release

Choose **Test · exported C** for the frozen model. If available, the worker compares with the most recent matching local V10 at the time of training. It loads the saved LightGBM weights and uses the firmware float32 arithmetic. Every original test cutoff curve must match the prior C report. Otherwise the worker tries the bundled V10 header. Each comparison requires the same recordings, file assignments, features, reviews, scoring labels, training sample selection and held-out frames. If neither matches, only the new results appear.

Choose **Validation · Optuna** to see the first trial with the bundled V10 parameters and the selected V10.1 trial on the development files. Validation always uses 150 Hz. The 46 and 50 Hz test replays show sensitivity to the assumed handler rate. Changing the rate in the page never modifies the header.

Look at **Survived** and **On time** together. A high survival rate can include presses that never released. **Quiet 200–400 ms** counts time with two low channels. **Coverage ≥25** measures activity during the central hold. The details show actual event counts and how many files improved. These are pointer-based simulations. The wearable can still see muscle activity as a hand rotates. Independent contact timestamps are required to establish physical latency.

### V10.1 reference results

All 400 trials completed. Trial 385 kept 24 features and 40 trees. The [trial log](timed_reference/trials.json) records the full search. With fixed file folds, the development hold and release score rose from 46.74% to 48.44%. This score weights multiple outcomes and cannot be interpreted as accuracy.

The table uses the 150 Hz replay on 655 eligible intervals from the reserved files. A hold counts as on time if its first release falls within 300 ms either side of pointer-up. Swipes use 0–300 ms after pointer-up. Both C headers received the same spectra. The baseline is the bundled 40-trial V10. Differences include the effect of the larger search.

| Protocol | Files | V10 on time | V10.1 on time | Files improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| Mid | 2 | 4/15 | 7/15 | 1 / 1 / 0 |
| Strong | 4 | 6/14 | 6/14 | 1 / 2 / 1 |
| Soft | 4 | 7/31 | 6/31 | 0 / 3 / 1 |
| Drag | 12 | 54/90 | 57/90 | 3 / 8 / 1 |
| Swipe | 114 | 270/500 | 257/500 | 2 / 99 / 13 |
| Unspecified hold | 1 | 0/5 | 0/5 | 0 / 1 / 0 |

The page gives every recording equal weight in percentages. For strong holds, the on-time percentage rose from 25.00% to 45.83% while the raw count stayed at 6/14. Two quiet channels 200–400 ms after strong holds rose from 39.17% to 45.56% of sampled time. Strong central coverage at 25/100 fell from 96.61% to 92.38%. Soft coverage fell from 79.31% to 78.11%. The 46 and 50 Hz replays showed little change in the combined score. Keep V10 available for comparison. These historical results do not establish a general release improvement or performance on minute-long holds.

The Cortex-M4F probe linked at 17,916 bytes including 13,760 bytes of trees. Static RAM was 3,180 bytes with a 720-byte compiler stack bound. The firmware float32 reference and compiled C agreed on all 390,019 test frames. Board timing remains unmeasured.

## V9.5 vs V10 coverage and recovery

Select a coverage target in **V9.5 vs V10**. The preview opens at 85% when available. For each model, the workstation picks the highest integer cutoff meeting the target separately for both mid and strong holds on validation files. It then displays the exported C scores on test files. Neither cutoff is embedded. The saved run selectors reject mismatched files, folds, reviews, sampled rows and test frames. Older local regression runs still open on the V9.5 page.

The [V9.5 report](reference/report.json) and [V10 report](binary_reference/report.json) below are **40-trial reference runs**. They share 3,206 recording files, with 680 ordinary test files and 390,019 test frames. The regression model is unchanged. Its validation cutoffs were reconstructed from its saved out-of-fold predictions and its header was replayed on the same test files.

| At the 85% validation target | V9.5 regression | V10 binary |
| --- | ---: | ---: |
| Cutoff out of 100 | 26 | 42 |
| Mid hold coverage | 91.65% | 93.09% |
| Strong hold coverage | 83.85% | 81.70% |
| Soft hold coverage | 71.75% | 73.25% |
| P90 longest gap in a mid or strong interval | 304.9 ms | 322.0 ms |
| High during early rest in motion | 7.76% | 7.13% |
| High during presumed quiet | 31.68% | 33.45% |
| Linked Cortex-M4F flash | 16,785 B | 18,606 B |

The automatic labels yielded 278 eligible mid and strong electrode intervals and 39,728 early rest samples during motion. Only two mid and four strong test files contribute hold time. Horizontal mid has no eligible hold file. The comparison cannot establish physical release latency, false presses or performance across all positions. The three mostly relaxed recordings also show elevated scores in horizontal posture at the matched cutoffs. A high score on those recordings may include slight contraction. Keep the tap requirement for starting a press.

### V10 embedded integration

Download [LP_ACTIVITY.h](binary_reference/LP_ACTIVITY.h) for the bundled classifier or choose the desired run in **V10 Binary**. Look for `LP_ACTIVITY_RUNTIME_VERSION 10` and `LP_ACTIVITY_BINARY_REVISION 1`. Replace the existing activity header and compile with `-ffp-contract=off` and no fast-math. The reset and three-score API are unchanged. Use `lp_activity_v10_update(&core, counted, scores)` for validity bits. Apply the same startup, PSD input and reset rules described for V9.5 below.

V10 trial 38 kept 24 features and 42 trees. The firmware converts the raw margin to a continuous score using a portable logistic approximation. The reference includes 14,448 bytes of tree data, 3,180 bytes of static RAM and a 720-byte stack bound. Host C and float32 replay agreed on all test scores. Measure runtime on the target board before deployment.

## V9.5 changes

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

## V9.5 firmware and common integration steps

Download [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) from the selected run. Check for `LP_ACTIVITY_RUNTIME_VERSION 9` and `LP_ACTIVITY_REGRESSION_REVISION 5`.

1. Call `lp_activity_reset()` at startup, on reconnect or band repositioning, and after gaps over 150 ms. Keep the hand relaxed for 32 fresh spectra per electrode. Starting active can mask a hold. A sudden gain change can raise scores at rest.
2. Call `lp_activity_predict_probabilities(&core, scores)` on raw `emg_psd[0][3][5]` before mean subtraction. Use a float array of length three. The function reuses cached scores on identical spectra.
3. For validity bits use `lp_activity_v9_update(&core, 0, scores)` instead. Pass 1 only once per counter-confirmed fresh triplet. During warmup or invalid input the score is zero and the corresponding bit is clear.
4. Keep reset and prediction in the same translation unit. Compile with `-ffp-contract=off` and without fast-math. Check the final link map and timing on your board.

The reference Cortex-M4F probe linked at **16,785 / 20,480 flash bytes**, including 12,768 bytes of tree data. Static RAM was 3,180 bytes and the compiler stack bound was 720 bytes. Host C matched the float32 reference and integer scores on all 390,019 test frames. Board timing remains unmeasured.
