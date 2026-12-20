# TAP continuous readiness — V10 foundation

Run `python -m event_workstation --selflearn-ui` to access TAP SCORE V2.
This workflow uses continuous regression end to end. Review
sessions and immutable score runs remain under the workstation state directory
in `tap_score_v2/`. Original recordings and prior model artifacts are not changed.

## Pipeline

1. Deterministic V10 impact localization, original `regression` confidence
   and `tap_id` identities. The active workflow does not consume `state`.
2. Cross-fitted LightGBM **regressors**, trained on original and placement-
   augmented views (weights 1.0 and 0.7) of continuous float profiles corrected
   by saved human annotations. Review one likely missed event and one suspect
   V10 event per recording; audits and manual exact-point anchors are available.
3. Freeze the reviewed continuous targets and associated sample weights.
4. Extract standard firmware-compatible ACC/EMG diff, ratio and relative
   `cload_lite` candidates, with measured placement augmentation.
5. Scalar regression RFE: screen continuous targets, remove near-identical
   candidates, evaluate weighted RMSE/MAE on development file folds 1–3, and
   enforce a hard maximum of 250 selected features at selection, training and
   export. Fractional targets never become binary classes.
6. Optuna trains XGBoost and LightGBM regressors on the continuous targets.
   Candidates compete on event recall, peak support, false activation caps,
   stress replay and static model bytes (14 KiB).
7. Use `export_plus` to validate and export the compact C model.
   Independently verify on hardware and the sealed final fold.

## Targets

V10's original Gaussian confidence curve is retained as the control
(`tight`). Compare a cadence-adapted flat top (`wide`) with short
fractional shoulders. The exact human-confirmed peak receives 1.0.
Neither profile asserts that a historical log contains consecutive device runs.

V10 background values remain zero, including near-event negative examples.
Do not discard an entire event just because the review regressor disagrees:
retain the original continuous evidence, with lower weight for weaker
support. A model-only high-score hypothesis away from a V10 event is masked
locally until reviewed, never automatically promoted. Explicit unknown
intervals are excluded from loss.

Human YES/NO/UNCERTAIN are event annotations. The automatic queue proposes
up to two high-information anchors per recording, and the operator can click
any post-warmup sample on either plot to add an exact manual anchor. YES
replaces a nearby matched V10 event or adds a missing event profile; NO
corrects the associated event or local motion-only hypothesis to zero;
UNCERTAIN masks the conflicting region. Preserve other events in the same
recording. Create a new uniquely named session to start with no prior V2
decisions; existing sessions retain their saved labels and undo history. TAP and SWIPE are real
tap sources; FINGER, WRIST, ARM, BAND and NOTHING remain zero-valued negative
recordings. No artificial sensor samples or inferred missing firmware runs.

Sampling retains supervised nonzero scores and reviewed/hard negatives.
Hard negative ranking uses the held-out regression score only within
immutable negative recordings; these targets remain zero. Training weights
are smooth functions of readiness, plus negative-gesture protection weights.
Preflight accounts for all saved YES decisions and requires at least 80%
usable anchors separately in TAP and SWIPE. The initial 1100 ms remains
excluded from fitting for feature history warmup.

## Migration

Old binary score runs can still be inspected and their reviews remain valid,
but cannot start the active continuous trainer. The earlier continuous teacher
score policy remains viewable but is stale for training after the matched
augmentation update. Regenerate cross-fitted TAP scores once before training;
saved human decisions remain valid and do not need to be repeated. A new
uniquely named session starts from an empty V2 review set. Subsequent training
requires a fresh score revision.
The separate legacy workflows are retained for historical reproducibility;
continuous score artifacts cannot enter their binary label writer.

## Evaluation

- Folds 1–3: score cross-fitting, feature selection and student fitting.
- Fold 4: validation/model selection only; never read during score generation
  or RFE.
- Fold 0: reserved independent final evaluation.
- Keep FIRE=17/20, SECOND=14/20, REARM=10/20 and the device's four-run rule.
  Historical BLE logs lack an inference counter; the 2–4 observed-row replay
  is a proxy, not verified firmware parity. Report strict four-row availability
  separately. No firmware behavior is modified.
- Report exact nominal and placement-stress false activations/minute,
  exposure, cap failures, per-subtype recall, near-one peak support,
  double-tap pair success and size.
- A model that misses development targets is experimental, not production
  ready. Independent physical-event truth and real-device testing remain
  necessary.

Useful logs: `TAP SCORE V2 COMPLETE`, `TARGET COVERAGE`,
`PREFLIGHT PASSED`, `[rfe] regression`, `RFE COMPLETE`, `OPTUNA`,
`PROTECTION`. Review provenance and labels are retained in the original
session. Reports record the continuous score, target and feature policies, the teacher
augmentation mix, and the selected feature count with its 250-feature hard
ceiling. RFE is a continuous-regression screening stage; Optuna's final
candidate ranking uses event recall, near-one peak support, the cadence-
adjusted observed replay proxy, double-tap pair success, false-activation caps
under nominal and placement stress, and model size.
