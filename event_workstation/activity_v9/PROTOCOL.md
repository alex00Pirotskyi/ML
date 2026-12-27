# V9.5 through V12 activity protocol

## Split and evaluation labels

Scan original PSD files, exclude the known faulty band and reject duplicate content, repeated copies of a recording session and overlapping spectra. For each retained file, compute SHA-256 over its decompressed bytes. Interpret the first 16 hexadecimal digits as an integer and take the remainder modulo five. Fold 0 is reserved for historical testing. Folds 1–4 rotate through validation. The split uses no person metadata. The same rule applies to cached raw snapshots. Diagnostic protocols are reported separately from ordinary test files.

The offline V9.2 proposals use local quiet windows and robust spread within each recording. Keep them fixed for comparison. Apply the frozen review journal before constructing training examples. Review one electrode at a time, mark uncertain edges and flag faint ACTIVE intervals when appropriate. Mark verified interference as ARTIFACT with a reason. Conflicts, low confidence and uncertain boundaries remain masked. The priority queue draws from development files without using predictions. It samples weak activity, borderline elevations and returns to rest in soft recordings plus returns to rest during movement. Existing clips retain their original IDs.

## Training-only evidence

The original ACTIVE target is `p = 1 - exp(-max(z, 0) / 2)`, where z is the local standardized elevation. A confirmed ACTIVE sample has target 1. REST and verified ARTIFACT have target 0. Unavailable predictions, warmup, INVALID and unresolved UNCERTAIN rows stay excluded. The following refinements apply to automatic development labels only. They leave the scoring ledger untouched.

1. Use at least 20 REST samples on the electrode, preferring reviewed rest when sufficient. Estimate the median and robust spread separately for bands 1–4, with a 0.8 dB minimum scale. Require at least two bands above their median by half a scale.
2. Check seven fresh, contiguous ACTIVE or UNCERTAIN observations spanning 60–240 ms. Require six with multi-band support and z above 0.60, a center sample with support and z above 0.65, and a window average of at least 0.90 after clipping z to [0, 1.8]. For supported centers use `p + 0.15 (1 - p) clip((0.85 - p) / 0.35, 0, 1)`. The contribution tapers to zero for strong evidence.
3. Allow one or two UNCERTAIN samples between two ACTIVE observations on each side when the inner flanks are at most 75 ms apart. Require multi-band support and z of at least 0.45 for each dip sample. Use p when the sustained rule did not already apply.
4. Neither rule can cross a gap, manual decision, invalid observation, REST or artifact. Exclude diagnostic and presumed quiet protocols from automatic refinement. With no spectrum counter, a neighboring electrode changing alone cannot establish fresh local evidence.

The offline windows can see later samples in the same file. The exported C encoder uses only current and past samples. Later versions smooth the regression output, which can add response delay. Its 100 features include local rise, normalized PSD, band contrasts, differences and normalized changes at lags 1, 2, 4 and 8, and statistics over 3, 5 and 9 fresh spectra.

## Selection and fit

Reserve up to 384 automatic electrode rows per soft file, 96 per other long-press file and 48 elsewhere. Keep every eligible reviewed training row outside these caps. Within each cap sample up to one third weak positives, one sixth early REST and one sixth additional zero targets. Fill remaining slots without replacement. Weak training examples have positive targets with z below 1.85 or a reviewed faint flag. Early REST requires a REST label within 160 ms of local activity. No protocol name sets a target.

Normalize by rows per file. RFE gives soft files weight 8, other long-press files 2 and others 1. Optuna tunes soft file weight from 3 to 10 and weak positive weight from 1 to 5. Early REST has weight 1.5. Balance positive and zero target mass after weighting. For each validation fold rank by LightGBM gain on the other three folds. Refit at each elimination step, retaining 64, 40, 24 and 12 inputs. Optuna TPE selects width, leaf count, tree capacity, learning rate, minimum child count, L2 penalty, column fraction and the two sample weights.

Compute out-of-fold RMSE on the unchanged V9.2 sample of up to 48 automatic electrode rows per development file plus reviewed rows, balanced by file and class. Replay every weak and effort-protocol event, presumed quiet period and eligible movement recovery sample. Use reviewed events and rest when each development fold has at least four reviewed active intervals and one electrode-second of consecutive reviewed rest. Otherwise mark the results provisional.

Truncate the clipped float32 score times 100. For each development quiet-time budget (1%, 3%, 5%), use the lowest integer cutoff meeting the budget. The validation score at each cutoff averages the following terms, renormalizing when a protocol is missing.

| Weight | Measurement |
| ---: | --- |
| 40% | Mean per-file hit fraction for events with median z at or below the development lower quartile or reviewed as faint |
| 25% | Pooled electrode-event hit fraction in soft long-press files |
| 25% | Mean of soft, mid and strong time coverage for events lasting at least 500 ms |
| 10% | Fraction of early REST samples below cutoff in ARM, WRIST, SWIPE and DRAG_AND_DROP recordings |

Weight the three budget points 1, 2 and 2 to obtain the pooled utility U.

## Orientation and loss

Use only out-of-fold predictions from development files. Identify horizontal, vertical and reverse from recording metadata. The model receives only the electrode’s PSD history. Missing orientations still contribute to the pooled evaluations. Neither the folds nor the firmware use wearer or pose.

At each common cutoff of 25, 40 and 60 out of 100, compute the following rates within each file. Give each eligible file equal weight within its orientation. Unavailable scores earn no credit for either a high or a low prediction.

| Measure | Weight | Success |
| --- | ---: | --- |
| Soft holds | 10% | Time at or above cutoff in labeled events lasting at least 500 ms |
| Mid holds | 25% | Same coverage for mid files |
| Strong holds | 25% | Same coverage for strong files |
| Rest between holds | 15% | Time below cutoff during labeled REST in long-press protocols |
| Rest after activity during movement | 25% | Fraction below cutoff on early REST samples in the four movement protocols |

For each measure and cutoff, compute the mean, the lowest rate and the gap (highest minus lowest) across orientations. Combine them as `0.50 × mean + 0.50 × lowest − 0.15 × gap`. Average across cutoffs, then combine with the weights above to obtain R. The gap penalty is smaller than 0.50 / 3, so reducing the best performance alone cannot improve R. Uniformly poor results still score poorly. The display expresses the weighted gap in percentage points.

A measure needs two or more eligible files in every position to enter R. Other measures retain their relative weights. Report individual rates and counts even for sparse groups. With no eligible measure, show an unavailable orientation score and use U alone.

For V9.5 and V10, Optuna minimizes `RMSE + 0.65 × (1 − (0.30 × U + 0.70 × R))`. The first trial replays the V9.4 configuration under this objective. Trial two enables full orientation balancing with the same tree parameters. Trials three and four start from configurations found during a preliminary development study. Previous V9.4 losses used another objective.

## Fitting and checks

For each trial Optuna selects a balance exponent from zero to one. Count distinct eligible training files by protocol and position inside that fold. When all positions are present, scale their row weights by the ratio of mean position count to actual count, clipped to 0.5–2, raised to this exponent. Unrecognized positions and incomplete protocols retain a factor of one. Restore equal class mass, then multiply zero targets by 1.12 and early rest by a further 1.25 as in V9.4. Normalize to mean one. Apply this recipe consistently during the trial, validation replay and final fit.

Freeze the winner, recompute the validation cutoffs and repeat RFE on development files. Fit the selected features on all eligible development rows. Only then replay the exported header on fold 0. Expose V9.4 comparison metrics only for matching recordings, scoring labels, weakness cutoff and test frame index with no saved reviews.

The three [orientation checks](orientation_checks) keep only elapsed milliseconds and 15 raw PSD columns. Replay each file from a fresh reset after selection. Truncate scores to integer percent and count time high across valid channels at 25, 40 and 60. Ignore intervals over 60 ms, warmup and invalid channels. The recordings are mostly relaxed with possible light contractions. They are independent diagnostics and never contribute to training, RFE, threshold selection or Optuna.

## Paired binary experiment

One job reads one review journal, creates one PSD feature matrix and constructs one V9.5 training plan. V10 maps every positive target to 1 and keeps zero and masked values unchanged. The original proposal labels remain the evaluation reference. Training-only weak recovery examples cannot redefine evaluation events. The two fits use identical row IDs, weights for a given configuration, file folds, selection formula and parameter ranges. V10 uses the binary objective for RFE, trial fits, validation replay and the final fit. The RMSE term for V10 is the square root of the weighted Brier score. Optuna losses across these two tasks cannot identify the better export.

For each model, replay the chosen configuration on the full validation folds. Freeze the largest threshold from 1 through 100 that satisfies each of the 75%, 80%, 85%, 90% and 95% coverage floors for **both** mid and strong active time in intervals lasting at least 500 ms. Omit unattainable floors. Score the two headers on the same reserved test frames only after freezing each model's thresholds. A paired comparison requires identical manifests, reviews, proposal labels, sample IDs, feature version and test indices.

For each eligible mid or strong electrode interval, compute the longest contiguous time below cutoff, including invalid predictions. Use zero when the whole interval is above cutoff. Report the 90th percentile across intervals. The movement metric counts the fraction of labeled REST samples at or above the cutoff within 160 ms of same-electrode activity in ARM, WRIST, SWIPE or DRAG_AND_DROP files. This measures residual activation. Report coverage by position using the observed time and show eligible file counts. The Optuna orientation score continues to weight files equally.

## V10.1 binary selection

Reuse the V10 training rows and labels, fold-local RFE, shared tree budget and 100 causal PSD features. Trial 1 uses the bundled V10 settings on the current snapshot. For the remaining trials allow three additional log-scaled factors. After class balancing, multiply zero-target weights by 0.45–2 and already-labeled early REST by a further 1–6. Scale LightGBM split gain by 0.04–1 for slow envelope features, lag-8 differences and nine-sample windows. The three factors start at 1. The same settings apply to each fold, the validation replay and the final refit.

### Replay cohort

Read timestamps and PointerState separately from the original recordings and check the decompressed checksum. Use development markers for model selection. Load test markers only after selecting the winner. Neither pointer state nor timing enters firmware, training targets or input features.

1. Pair each observed down transition with the first subsequent up. Merge interruptions shorter than 80 ms and ignore open intervals. Require holds and drags to last at least 700 ms. Swipes need 80 ms and contribute only a release measurement. Exclude the event when another press begins within 500 ms of release.
2. Require two consecutive valid ACTIVE proposals on one electrode from 300 ms before down to the earlier of 500 ms after down and up. Keep fades during contact and ongoing activity after up. Require valid spectra on every channel throughout replay, with no counter gap, artifact, backward timestamp or interval over 60 ms. Report exclusions. Training needs at least one eligible hold or drag.
3. Simulate a press already active at down + 300 ms, or at up for swipes. Carry forward the last available channel scores through up + 500 ms. At 150 Hz check for two or more channels at or below 10/100 on four consecutive calls. Count only the first release. Reset the vote counter between intervals. Additional 46 and 50 Hz replays use identical test events.
4. An early release precedes up by more than 300 ms. On-time releases fall between −300 and +300 ms. Late releases arrive after +300 ms through +500 ms. Count missing releases separately. The median and P90 include only finite, non-early first releases. A swipe can only receive credit after its end.

### Loss

Average gestures within each file, then files within each protocol. Survival means no early release. Coverage uses the fraction of calls in the middle of the hold with at least one channel at 25/100 or higher. Speed falls linearly from 1 at pointer-up to 0 at +500 ms. A release up to 300 ms before the marker earns full speed credit. Early and missing releases earn zero. Recovery uses the fraction of calls with two quiet channels from +200 ms inclusive to +400 ms exclusive, with zero credit for early releases. The page also reports the raw quiet fraction without this penalty.

| Measure | Holds and drags | Swipes |
| --- | ---: | ---: |
| On time | 35% | 55% |
| Survival | 25% | — |
| Speed | 15% | 30% |
| Coverage | 15% | — |
| Recovery | 10% | 15% |

Combine these scores into H using relative weights 30 strong, 25 mid, 15 soft, 15 drag, 15 swipe and 5 unspecified long press. Renormalize over available protocols. For strong, mid and soft separately, measure drops from trial 1 in survival beyond 2 percentage points and coverage beyond 1 point. Let D be the largest excess as a fraction, floored at zero.

Minimize `0.55 × (1 − H) + 0.20 × (1 − R) + 0.08 × (1 − U) + 0.17 × RMSE + 0.30 × D`. Use U in place of R if orientation coverage is insufficient. The penalty discourages losses of sensitivity without guaranteeing a floor on test files. A loss is a ranking value within this experiment. It does not estimate accuracy.

### Extra input check

With V10 parameters fixed, compare the original feature set with two additional candidates on four validation folds. The candidates were the smallest four-band drop over eight spectra and the three-frame mean dB minus the nine-frame mean dB. RFE retained only the mean difference in each fold. Across 2,296 eligible intervals the hold and release score H fell from 46.74% to 46.25%. The orientation score rose from 82.30% to 82.51%. Keep the existing inputs and firmware layout.

## V10.2 PSD Lite experiment

V10.2 offers all five PSD analogues of `cload_lite` to RFE alongside the original 100 inputs. Existing raw PSD codes feed the local dB conversion. The new scalar level is the weighted average of bands 1–4 with weights 1, 2, 2, 1 divided by 6. Band 0 is excluded from this average. Each channel has its own state. No WL, fit signal, IMU, tap, press state or neighboring channel enters this calculation.

Update on each fresh, usable spectrum including the 32-spectrum warmup. A duplicate without a counter advance reuses the cached value. An invalid spectrum clears that electrode’s history before the next usable observation. The usual gap and explicit reset rules apply. The current block and up to nine completed blocks determine the floor and peak. A block contains 46 fresh observations, so the window spans roughly 9–10 seconds at 46 Hz. The duration changes with the spectrum rate. The handler replay rate is independent.

| Candidate | Definition |
| --- | --- |
| `psd_lite_rise10` | Current level minus floor |
| `psd_lite_fall10` | Peak minus current level |
| `psd_lite_range10` | Peak minus floor |
| `psd_lite_dev3` | Eight times the exponentially smoothed absolute value of xm |
| `psd_lite_xm` | Current level minus the updated exponential mean |

Both exponential updates use a coefficient of 1/128. Seed the mean with the first valid level and deviation with zero. The encoder uses float32 dB arithmetic for both offline and embedded inference. The third feature is the sum of the first two, so RFE can drop it while retaining information about the range.

Keep V10.1 targets, eligible rows, fold assignment, RFE widths, tree budget, file weighting and whole-hold scoring. Before the new search, recompute the bundled V10.1 configuration using the original 100 inputs and fold-local RFE on the current development snapshot. Its out-of-fold metrics serve as the reference for penalty D. Trial 1 uses the same parameters with RFE on 105 candidates. The remaining trials tune as usual. Losses use different reference settings across versions, so compare the component metrics and frozen test results. Never force new inputs into the final model.

On test files replay V10.2 alongside the latest matching V10.1 weights or the V10.1 reference. The comparison permits the 100-to-105 input change. It requires identical recording hashes, file assignments, reviews, proposal labels, sampled training rows, test frames and evidence status. Verify the original C cutoff curves when using local weights. The held-out data is historical and was used to evaluate earlier versions.

### Simulated long holds

A separate test checks whether an initially high score fades as history adapts. It uses only eligible held-out soft, mid and strong intervals after the winner is frozen. Remove 300 ms at each end and require at least 500 ms of contiguous usable interior data. Restore each recording's actual history from its last reset, then repeat the interior in the original order. Compare coverage on the first pass and on the first full repeat that starts at least 60 seconds later. Verify the initial integer scores against each original test replay. Coverage uses the strongest channel at 25/100 and observed time within each interval, then equal weight per file. Repetition creates artificial seams and excludes changes in real effort and contact. Report it separately from observed performance. It never enters RFE, Optuna or the firmware.

## Export and limitations

Tree data may use up to 15,360 bytes, reserving 5,120 for streaming code and constants. The final link check rejects a measured image over 20,480 bytes. Missing ARM tools produce an unverified size. Export with `export_plus` and compare the C stream with LightGBM leaf traversal accumulated in float32. Check resets, duplicates, channel permutations and isolation.

Provisional quiet exposure uses CONNECTED and NOTHING recordings after the first second. The historical files may have appeared in earlier experiments. The file bootstrap resamples eligible files 1,000 times and cannot account for label errors or repeated wearers. Recovery at the proposed interval boundary is a proxy. Unavailable scores cannot count as hits. True release latency requires independent timing. No press state machine or cutoff is included in the header.

## V11 regression

### Inputs and targets

V11 reuses the 105 PSD and difference features from V10.2, including all five PSD-based `cload_lite` candidates. A shared LightGBM regressor predicts continuous V9.5 evidence independently for each electrode. Tap, pointer state, orientation, contact scores, wearer identity and the other electrodes stay out of the model. File hashing and the test split are unchanged.

The previous automatic labels leave `CONNECTED` and `NOTHING` files uncertain. V11 uses a training-only copy of those labels. An unreviewed uncertain cell can become a provisional zero target after the first second if it is valid, away from a gap and near the local reference. Require absolute z below 2.4, absolute rise below 4 dB and a change in rise below 2.5 dB between observations. These checks do not establish physical electrode contact. Keep human corrections and exclude diagnostic protocols. No automatic quiet targets from test files enter training.

Sample within each file by content hash. Keep all eligible manual rows. Reserve space for early rest, positive evidence and zeros, then fill the remaining slots without replacement. Caps and initial file weights are defined by `CAPS` and `MASS` in [regression.py](regression.py). Long holds and quiet files receive more training examples per file than isolated gestures. RFE refits on each training subset at 64, 40, 24 and 12 features. Use the same balanced sample for search and final fitting. Report its row indices and targets by digest.

### Selection and calibration

Each trial trains four regressors, each leaving out a complete development fold. Optuna jointly searches the tree parameters, rest and recovery weights, soft and faint weights, pose balance, and causal response. Replay full files in time order with fresh-spectrum handling identical to the header. For runtime, selection uses at most 72 distinct swipe files chosen by a fixed seed. Final evaluation includes every eligible test swipe.

The [loss](regression.py) rewards zero time and penalizes readings at or above 25/100 across relaxed files, including the weakest quarter of files. It scores rest in hold recordings separately. Each strong and mid group receives weight 0.21 versus 0.052 for soft. Additional penalties apply below the coverage and survival targets. The worst mid/strong orientation score, orientation gap, drag and swipe releases and per-electrode absolute error also contribute. The loss is specific to V11. It is neither a probability nor comparable to V9.5 loss.

A separate envelope per electrode smooths the regression score and uses a higher threshold to enter activity than to leave it. A rapid fall in PSD with low evidence can shorten the decay. The selected trial receives a bounded calibration check on its out-of-fold predictions. Compare the original thresholds against small changes to entry, exit and decay. Accept only a smaller loss with at least the original relaxed zero fraction and no increase in relaxed high time. Protect mid and strong survival and coverage within 0.5 percentage points, soft and drag within 2 points and each on-time fraction within 1.5 points. If the development data include between-hold rest labels, also test a faster readout. It tracks recent evidence and the local PSD change, then smoothly limits the score when activity is falling. This can only lower the envelope output. The readout must reduce high readings between holds and improve the same loss, while keeping the relaxed and survival constraints above. For this trade allow up to 3 points less time above 25 during mid, strong and drag intervals, and 8 points less for soft. A final grid checks whether requiring a sustained rise above each channel’s local PSD reference allows a lower entry threshold. This condition only applies when starting from zero. The same eligibility and loss checks apply to the complete calibration against the original trial. The original trial and final calibration are both saved. Freeze selection before reading test markers.

### Test interpretation

Replay V11 and the bundled V9.5 and V10.2 headers on identical test inputs. Check the V11 output against independently accumulated model leaves and the validation envelope, including reset, duplicates and electrode isolation. Compare linked code and constants with 20,480 bytes. Missing toolchains leave the flash check unverified.

Each quiet file has equal weight. Use observed time after the first second with all channels valid, ignoring gaps and intervals over 60 ms. Report the fraction of time all three truncated scores are zero, and the fraction with at least one score at or above 25. Rest in hold files uses simultaneous rest labels on all channels. The three separate orientation recordings may contain light contractions.

Use the existing whole-hold replay and report counts alongside equal-file coverage. A gap is 100 ms or more with all channels below 25 during the hold interior. Simulated release uses two channels at or below 10 for four calls. Thus one strong channel can preserve coverage while a simulated press ends. Repeating a central interval for a minute tests adaptation on a looped signal. The test cannot establish physical release latency or performance on unseen wearers. Fold 0 is a historical comparison set reused across model versions.

## V11.1 four zones

The four zones use truncated 0–100 firmware scores. The higher zone starts at 25, 50 or 75. For each sample take the maximum of the three valid electrodes. In a hold exclude the first and last 300 ms, give each remaining handler call equal weight within the hold, then average holds within each file and files within each cue. A score below 25 counts toward the relaxed column even during a hold. Quiet files use the V11 observed-time rules. The median is the first integer whose cumulative weight reaches half. Cue names describe the instructed effort. The recordings lack measured force and precise physical contact times.

### Training labels

Use the V11 snapshot and file split. Only the development copies of the targets, weak flags and recovery flags change. Within confirmed, uninterrupted soft, mid and strong hold interiors, blend each electrode's positive automatic evidence toward 0.375, 0.625 or 0.875. The blend weight is 0.55 times the smaller of 1 and the local target divided by 0.4. Keep manual decisions, quiet files, nonpositive rest targets, invalid samples and hold edges unchanged.

A soft interior can recover an additional uncertain center when all five observations on the same electrode are valid, unreviewed, ACTIVE or UNCERTAIN, have z above 0.55 and rise above 0.5 dB, and cover 40–180 ms. Require two ACTIVE observations. With the changed-PSD clock, require local PSD changes. Initialize a recovered target with the original positive evidence formula before blending. The report counts adjusted cells before row sampling. This supervision never reads another electrode to assign its strength.

### Selection and firmware

Use the V11 file-only RFE and regression workflow. The first trial starts from the bundled V11 parameters. The [selection loss](effort.py) adds within-zone time and absolute error from the target center to V11's quiet, hold, orientation and release metrics. It also penalizes excessive high readings during quiet and between holds, loss of zero time, and shortfalls in coverage or survival. Losses across versions use different scales.

On the winner's out-of-fold development predictions, run the V11 operating-point checks and then test one fixed scale per model. Use the existing smoothed local PSD rise and regression score in the [firmware mapping](effort.h.in). Evaluate low anchors of 2–8 dB, high anchors of 12–20 dB and seven blend weights from 0.50 to 0.90. Keep the original readout unless a candidate lowers loss. Prefer fewer cue medians outside their requested zones, then minimize loss plus 0.1 times the miss rate in the least accurate active zone. Reject any change to the activation, quiet or release metrics during this scale step. The model and thresholds learned in earlier steps can still differ from V11.

Export revision 2 of the V11 runtime with the chosen constants. No new state, orientation input or gesture input is needed. Compare with the bundled V11 and V10.2 on the same historical files. The historical set was inspected during development. Measure performance on fresh recordings before treating the zones as reliable for a specific wearer.

## V12 hold stability

Use V11.1 as an explicit control. Build two training recipes on folds 1–4. Keep the V11.1 labels for the control. For the alternative, use the following rules.

1. Within confirmed soft, mid and strong holds, exclude the first and last 300 ms. Keep automatic local rest at zero but remove the extra sampling quota and weight for a supposed release on that channel. Preserve manual decisions, invalid samples and gaps.
2. Only change an automatic positive target with positive local rise and a five-observation run of supported targets on that electrode. For recordings without a counter each spectrum must have changed. Require the run to span 40–180 ms. Move the central label halfway towards the five-point median by at most 0.075. The symmetric window is for offline labels only.
3. For additional quiet targets, require at least 20 valid observations with nonzero rise on that channel and retain only the interiors of contiguous eligible runs. This screening cannot verify electrode contact.

Fit recursive feature elimination separately for each recipe on the training files in each split. Trial 1 refits the published V11.1 settings. Trial 2 swaps only the label recipe. The next six trials test active smoothing, stricter gate entry and an alternative response on each recipe. The remaining Optuna trials search both recipes. Each trial evaluates the deployed strength mapping including the zone coefficients. The prior V11.1 search set its zone scale after choosing a trial.

The V12 [objective](stability.py) adds the following costs to the four-zone loss. For the strongest score, measure absolute point change over approximately 100 ms within each hold interior and the fraction of holds containing a continuous gap below 25 for at least 100 ms. Average within holds, then files. Weight mid and strong by 0.4 each and soft by 0.2. Also charge for quiet excursions to 50 or higher and typical effort outside each intended zone. Score coverage and survival alongside fluctuations so a flat zero signal gets penalized. Compare each candidate with trial 1 on identical validation files and penalize regressions in quiet, timing, orientation and holds beyond the tolerances in `penalty`. These are soft penalties. Loss values across different versions have different meanings.

After selection, calibrate only the strength mapping and smoothing of the winning validation predictions. Require a lower loss and improved scale rank, with identical exposure and hold decisions. When both previous and current levels reach 0.25, use weight `steady / (1 + 12 × delta²)` on the last reported level. Otherwise pass the current reading straight through. No lookahead or extra state is required. A change in effort inside the active range can take longer to settle. The release gate does not wait for this filter.

Freeze selection before evaluating the historical test fold. Compare compiled V11, V11.1 and V12 scores. Count changed zero, ≤10, ≥25, ≥50 and ≥75 decisions over valid electrode observations on fold 0. The 46, 50 and 150 Hz replays use the latest available recorded sample. They cannot reconstruct intermediate spectra or establish physical release latency. See the [evaluation](V12_RESEARCH.md) for transfer limits.
