# Long-press muscle activity: three-channel regression

Open **MUSCLE ACTIVITY** from the V10 workstation at /muscle-activity.

This is a per-channel muscle-activity estimator, not a long-press detector,
TAP detector, contact alarm, or calibrated force measurement.

## Outputs

The exported model returns three independent continuous scores:

- CH1_ACTIVITY: activity relative to CH1's observed resting floor.
- CH2_ACTIVITY: activity relative to CH2's observed resting floor.
- CH3_ACTIVITY: activity relative to CH3's observed resting floor.

The training target is ACTIVE / (ACTIVE + REST) for each channel.
Its sample weight is ACTIVE + REST. OFF and UNKNOWN reduce confidence;
they are masked, never converted to zero activity. Rows are retained for
per-channel holdout evaluation, but the shared native multi-output RF fits
only rows where all three channels have confident targets. This avoids
fabricating missing targets; it is intentionally conservative.

## Teacher and features

- V3 offline per-channel REST / ACTIVE / OFF / UNKNOWN teacher.
- Cross-fitted contact-quality teacher grouped by participant.
- All existing LP contexts: CONNECTED, DISCONNECTED, LOOSE, NOTHING, TABLE,
  soft/mid/strong/standard long press, drag/drop, TAP and SWIPE.
- Source content is deduplicated. Conflicting condition duplicates are
  excluded. Original recordings are read-only.
- Model features are causal p_core inputs: WL and half-window fields,
  EMG PSD, ACC / ACC-rate when present, standard diffs and ratios, and the
  15 firmware-relative cload_lite features. RFE chooses the final subset.
- No PointerState, class_id, folder label, future samples, or teacher target
  is included as a model input. Recording context is only used by the
  offline weak-label teacher.

The V3 teacher uses whole-recording context, so these are silver labels,
not independent physiological ground truth. The deployed student uses only
current / historical firmware features.

## Training and export

- Five folds grouped by normalized participant. All recordings from a
  participant stay in one fold. Fold 0 is reserved from RFE, Optuna and
  model fitting.
- Standard continuous multi-output RFE and RandomForestRegressor.
- Standard train_regression preprocessing, Optuna and export_plus.
- Three independent outputs in one shared forest.
- 4096-byte static model-data budget.
- 1300 Optuna trials by default; configurable in the page.
- LP_ACTIVITY.h exports lp_activity_predict_probabilities and the
  convenience alias lp_activity_predict_activity.
- For the existing Flutter FIT CHECK 9-value packet, place these three
  outputs in the HA slots (values 6..8 after the three SQ and three LA
  values). The existing FitCheckMap renders these as High Activity.
- Standard exporter validation, C array-interface parity and per-channel
  held-out MAE/RMSE are recorded.

The model's scores are relative activity indices, not calibrated force,
electrode impedance, or long-press state. Soft holds can have brief onset
activity without sustained activity. Keep the separate long-press event
logic independent of these three scores.
