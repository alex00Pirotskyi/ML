# V10 performance comparison

The workstation's Model performance section uses a separate read-only
comparison endpoint. It can reconstruct diagnostics from existing saved
fold-4 probability arrays; no new self-learning round is necessary.

- Count maximal observed runs of raw probability >= 0.85. A curve with
  length at least N counts once, not once per overlapping N-sample window.
  Runs split on below-threshold scores, missing rows, invalid probabilities,
  nonpositive timestamp intervals, gaps greater than 1.5 nominal 225 Hz
  intervals, or recording boundaries. No simulated rearming, quantization,
  warm-up exclusion, per-minute rate, or interpolation of missing samples.
- The selector displays qualifying curves / all above-threshold curves,
  grouped by recording subtype, together with file count and V10 reference
  TAP curve count. On hard-negative groups the desired count is zero.
- Full-recording row F1 uses all scored rows against frozen V10 labels.
  Matched trainer-row F1 uses the original builder's row thinning and
  minimum file rows. Once a final model from the same self-learning run
  completes, the finite-feature mask from its saved schema is shared among
  all three models. Neither metric changes labeling or training.
- The final winner's true Optuna CV F1 (folds 1–3), native trainer holdout F1
  (fold 4), and training F1 come directly from the existing model report.
  The exported model is also evaluated using the standard feature matrix
  on the full fold-4 traces. The UI indicates whether the recomputed
  trainer-row confusion exactly matches the native trainer confusion;
  direct extraction can differ slightly from serialized CSV inputs.
- The fixed 64 KiB reference models still use the existing V10 model
  configuration, while the final winner uses RFE/Optuna and its saved
  preprocessing. Do not equate reference holdout scores to Optuna CV scores.
- Cached comparison JSON files live in the completed selflearn run folder
  and are keyed by reference run, schema version, and completed final run.
  Existing models, labels, sessions and firmware readiness checks are
  unchanged. Fold 0 is never opened by the comparison.
