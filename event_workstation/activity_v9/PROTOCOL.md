# V9.4 regression protocol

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

Weight the three operating points 1, 2 and 2 respectively. Minimize RMSE plus 0.65 times one minus that weighted score. Freeze the winning configuration. The Optuna leaderboard always reports the original search objective before refitting.

## Sensitivity adjustment

Keep the feature ranking and search weights unchanged. For each fit of the winner, start from the class-balanced search weights. Multiply zero-target weights by 1.12. Apply another factor of 1.25 to labeled REST within 160 ms of activity on the same electrode. This gives those early rest samples 1.40 times their former weight relative to positives. Normalize the resulting weights to mean one. This step leaves the targets, positive-to-positive ratios and file split unchanged. It does not infer REST from high or low model scores.

Replay the four validation folds with this adjustment and recompute diagnostic cutoffs on their out-of-fold predictions. Repeat RFE on the development sample. Apply the same adjusted weighting to all eligible development rows for the final fit. The report distinguishes the original Optuna winner (`chosen`) from weighted validation (`refit`). Fold 0 contributes to none of these decisions.

For the fixed-cutoff comparison, replay both exported C headers with integer scores truncated after multiplication by 100. Report time above cutoff within long holds, event hits, movement recovery and presumed quiet time at each identical cutoff. Keep missing scores in the denominator. Show the largest individual recording contribution to presumed quiet time high. This identifies concentration without inferring disconnection or dropping any recordings. The archived V9.3 comparison is suppressed when the snapshot, target ledger, weakness cutoff or test frame set changes, or when there are saved review revisions.

## Export and limitations

Tree data may use up to 15,360 bytes, reserving 5,120 for streaming code and constants. The final link check rejects a measured image over 20,480 bytes. Missing ARM tools produce an unverified size. Export with `export_plus` and compare the C stream with LightGBM leaf traversal accumulated in float32. Check resets, duplicates, channel permutations and isolation.

Provisional quiet exposure uses CONNECTED and NOTHING recordings after the first second. The historical files may have appeared in earlier experiments. The file bootstrap resamples eligible files 1,000 times and cannot account for label errors or repeated wearers. Recovery at the proposed interval boundary is a proxy. Unavailable scores cannot count as hits. True release latency requires independent timing. No press state machine or cutoff is included in the header.
