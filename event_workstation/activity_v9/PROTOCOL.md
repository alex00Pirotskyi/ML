# V9.2 regression protocol

## Recording files

Scan original PSD files, exclude the known faulty band and reject duplicate content, repeated copies of a recording session and overlapping spectra. For each retained file, compute SHA-256 over its decompressed bytes. Interpret the first 16 hexadecimal digits as an integer and take the remainder modulo five. Fold 0 is reserved for historical testing. Folds 1–4 rotate through validation. The split uses no person metadata. The same rule applies to cached raw snapshots. Diagnostic protocols are reported separately from ordinary test files.

## Labels and features

The offline proposal step uses local quiet windows and robust spread within each recording. It can see future samples. Review one electrode at a time, mark uncertain edges and flag faint ACTIVE intervals when appropriate. Mark verified interference as ARTIFACT with a reason. Conflicts, low confidence and uncertain boundaries remain masked.

- A proposed ACTIVE target is `1 - exp(-max(z, 0) / 2)` for the local standardized elevation z. A confirmed ACTIVE sample has target 1.
- REST and verified ARTIFACT have target 0. INVALID, UNCERTAIN and encoder warmup are excluded. Unreviewed quality and presumed quiet protocols do not generate automatic training labels.
- The 100 firmware features use only the current and past spectra of one electrode. They include local rise, normalized PSD, band contrasts, differences and normalized changes at lags 1, 2, 4 and 8, and statistics over 3, 5 and 9 fresh spectra. The same C kernel runs in training and firmware.

## Search and final fit

Sample at most 48 automatic electrode rows per development file plus all eligible reviewed rows. Weight inversely by the count from each file, balance positive and zero target mass, then boost positive targets below 0.60 by a trial-specific factor.

In each validation split, rank by LightGBM gain on the other three folds. Refit the ranking model at each elimination step, retaining 64, 40, 24 and 12 inputs. Optuna TPE selects the width, leaf count, tree capacity, learning rate, minimum child count, L2 penalty, column fraction and weak-target boost. Tree data may use up to 15,360 bytes, reserving 5,120 for the streaming code and constants. The final link check rejects a measured image over 20,480 bytes. If the ARM tools are missing, the result is marked unverified.

For each trial, compute file- and class-balanced out-of-fold RMSE on the sampled rows. Also replay complete weak events and quiet exposure in validation files. Define weak as an event with median standardized elevation at or below the development lower quartile, or a reviewed faint event. Use reviewed evaluation when each development fold has at least four reviewed active intervals and one electrode-second of consecutive reviewed rest. Otherwise label the evidence provisional.

Truncate the clipped float32 score times 100. For each quiet-time budget (1%, 3%, 5%) take the lowest integer cutoff meeting the budget on development predictions. Compute the mean of per-file weak hit fractions. Minimize RMSE plus 0.5 times one minus the weighted average of the three sensitivities, with weights 1, 2 and 1. Size has no reward inside the budget.

Freeze the winning configuration, replay its complete validation files and freeze the diagnostic cutoffs. Repeat RFE on the development sample and fit the selected inputs on all eligible development rows. Fold 0 contributes to none of these decisions. Export with `export_plus` and compare the C stream with LightGBM leaf traversal accumulated in float32. Check resets, duplicates, channel permutations and isolation.

## Interpretation

Provisional quiet exposure uses CONNECTED and NOTHING recordings after the first second. The historical test files may have appeared in earlier experiments. The file bootstrap resamples eligible files 1,000 times and cannot account for label errors or repeated wearers. Onset and recovery times are relative to proposed local intervals. Recovery is censored at gaps, unavailable scores, new events and recording ends. The curves and cutoffs are diagnostics only. No press state machine or cutoff is included in the header.
