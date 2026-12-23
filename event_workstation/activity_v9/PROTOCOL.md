# V9.5 regression and V10 binary protocol

## Split and evaluation labels

Scan original PSD files, exclude the known faulty band and reject duplicate content, repeated copies of a recording session and overlapping spectra. For each retained file, compute SHA-256 over its decompressed bytes. Interpret the first 16 hexadecimal digits as an integer and take the remainder modulo five. Fold 0 is reserved for historical testing. Folds 1–4 rotate through validation. The split uses no person metadata. The same rule applies to cached raw snapshots. Diagnostic protocols are reported separately from ordinary test files.

The offline V9.2 proposals use local quiet windows and robust spread within each recording. Keep them fixed for comparison. Apply the frozen review journal before constructing training examples. Review one electrode at a time, mark uncertain edges and flag faint ACTIVE intervals when appropriate. Mark verified interference as ARTIFACT with a reason. Conflicts, low confidence and uncertain boundaries remain masked. The priority queue draws from development files without using predictions. It samples weak activity, borderline elevations and returns to rest in soft recordings plus returns to rest during movement. Existing clips retain their original IDs.

## Training-only evidence

The original ACTIVE target is `p = 1 - exp(-max(z, 0) / 2)`, where z is the local standardized elevation. A confirmed ACTIVE sample has target 1. REST and verified ARTIFACT have target 0. Unavailable predictions, warmup, INVALID and unresolved UNCERTAIN rows stay excluded. The following refinements apply to automatic development labels only. They leave the scoring ledger untouched.

1. Use at least 20 REST samples on the electrode, preferring reviewed rest when sufficient. Estimate the median and robust spread separately for bands 1–4, with a 0.8 dB minimum scale. Require at least two bands above their median by half a scale.
2. Check seven fresh, contiguous ACTIVE or UNCERTAIN observations spanning 60–240 ms. Require six with multi-band support and z above 0.60, a center sample with support and z above 0.65, and a window average of at least 0.90 after clipping z to [0, 1.8]. For supported centers use `p + 0.15 (1 - p) clip((0.85 - p) / 0.35, 0, 1)`. The contribution tapers to zero for strong evidence.
3. Allow one or two UNCERTAIN samples between two ACTIVE observations on each side when the inner flanks are at most 75 ms apart. Require multi-band support and z of at least 0.45 for each dip sample. Use p when the sustained rule did not already apply.
4. Neither rule can cross a gap, manual decision, invalid observation, REST or artifact. Exclude diagnostic and presumed quiet protocols from automatic refinement. With no spectrum counter, a neighboring electrode changing alone cannot establish fresh local evidence.

The offline windows can see later samples in the same file. The exported C encoder remains causal and adds no lookahead or smoothing delay. Its 100 features include local rise, normalized PSD, band contrasts, differences and normalized changes at lags 1, 2, 4 and 8, and statistics over 3, 5 and 9 fresh spectra.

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

Optuna minimizes `RMSE + 0.65 × (1 − (0.30 × U + 0.70 × R))`. The first trial replays the V9.4 configuration under this objective. Trial two enables full orientation balancing with the same tree parameters. Trials three and four start from configurations found during a preliminary development study. Previous V9.4 losses used another objective.

## Fitting and checks

For each trial Optuna selects a balance exponent from zero to one. Count distinct eligible training files by protocol and position inside that fold. When all positions are present, scale their row weights by the ratio of mean position count to actual count, clipped to 0.5–2, raised to this exponent. Unrecognized positions and incomplete protocols retain a factor of one. Restore equal class mass, then multiply zero targets by 1.12 and early rest by a further 1.25 as in V9.4. Normalize to mean one. Apply this recipe consistently during the trial, validation replay and final fit.

Freeze the winner, recompute the validation cutoffs and repeat RFE on development files. Fit the selected features on all eligible development rows. Only then replay the exported header on fold 0. Expose V9.4 comparison metrics only for matching recordings, scoring labels, weakness cutoff and test frame index with no saved reviews.

The three [orientation checks](orientation_checks) keep only elapsed milliseconds and 15 raw PSD columns. Replay each file from a fresh reset after selection. Truncate scores to integer percent and count time high across valid channels at 25, 40 and 60. Ignore intervals over 60 ms, warmup and invalid channels. The recordings are mostly relaxed with possible light contractions. They are independent diagnostics and never contribute to training, RFE, threshold selection or Optuna.

## Paired binary experiment

One job reads one review journal, creates one PSD feature matrix and constructs one V9.5 training plan. V10 maps every positive target to 1 and keeps zero and masked values unchanged. The original proposal labels remain the evaluation reference. Training-only weak recovery examples cannot redefine evaluation events. The two fits use identical row IDs, weights for a given configuration, file folds, selection formula and parameter ranges. V10 uses the binary objective for RFE, trial fits, validation replay and the final fit. The RMSE term for V10 is the square root of the weighted Brier score. Optuna losses across these two tasks cannot identify the better export.

For each model, replay the chosen configuration on the full validation folds. Freeze the largest threshold from 1 through 100 that satisfies each of the 75%, 80%, 85%, 90% and 95% coverage floors for **both** mid and strong active time in intervals lasting at least 500 ms. Omit unattainable floors. Score the two headers on the same reserved test frames only after freezing each model's thresholds. A paired comparison requires identical manifests, reviews, proposal labels, sample IDs, feature version and test indices.

For each eligible mid or strong electrode interval, compute the longest contiguous time below cutoff, including invalid predictions. Use zero when the whole interval is above cutoff. Report the 90th percentile across intervals. The movement metric counts the fraction of labeled REST samples at or above the cutoff within 160 ms of same-electrode activity in ARM, WRIST, SWIPE or DRAG_AND_DROP files. This measures residual activation. Report coverage by position using the observed time and show eligible file counts. The Optuna orientation score continues to weight files equally.

## Export and limitations

Tree data may use up to 15,360 bytes, reserving 5,120 for streaming code and constants. The final link check rejects a measured image over 20,480 bytes. Missing ARM tools produce an unverified size. Export with `export_plus` and compare the C stream with LightGBM leaf traversal accumulated in float32. Check resets, duplicates, channel permutations and isolation.

Provisional quiet exposure uses CONNECTED and NOTHING recordings after the first second. The historical files may have appeared in earlier experiments. The file bootstrap resamples eligible files 1,000 times and cannot account for label errors or repeated wearers. Recovery at the proposed interval boundary is a proxy. Unavailable scores cannot count as hits. True release latency requires independent timing. No press state machine or cutoff is included in the header.
