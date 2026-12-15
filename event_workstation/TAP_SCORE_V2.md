# TAP peak learning — temporal regression

TAP SCORE V2 is the review-priority and human-anchor interface for the final
TAP temporal-regression student. It is isolated from V10's source recordings,
labels, reviews and existing model artifacts. Review sessions and score runs
live under the workstation state directory in `tap_score_v2/`.

## The model is temporal regression, not a row-wise binary classifier

The final firmware model predicts a continuous TAP-readiness score for every
sample. The target is a temporal shape:

- Measured contact core: target **1.0** for several consecutive samples.
- Onset and release shoulders: tapered readiness targets between 0 and 1.
- Confirmed background: target 0.
- Ambiguous or conflicting boundaries: -1, excluded from regression loss.

The output is a readiness score, not a calibrated probability. Firmware clamps
and quantizes it to Q20, then runs the existing four-sample gesture rule.

## Category policy

- TAP and SWIPE are the only positive-source recording categories.
- SWIPE is mixed data: real TAP contacts can occur with motion artifacts.
- FINGER, WRIST, ARM, BAND and NOTHING are locked NOT TAP recordings.
- A clear NOT TAP interval inside TAP/SWIPE can be useful, but a manual NO is
  optional because the locked negative recordings provide negative training.
- Never turn an entire SWIPE recording into NOT TAP.
- Never infer labels for the whole recording from one positive anchor.

## Review workflow

1. Run the existing recording scan and teacher.
2. Open `/tap-score-v2`; create or resume a review session.
3. Generate cross-fitted review-priority scores. Each development fold is
   scored only by models trained on the other two development folds.
4. The queue shows at most two high-information anchors per recording per
   score run: a likely missed TAP and a suspect existing positive event.
5. The interface selects the score maximum. The operator only presses
   YES, NO or UNCERTAIN; no manual interval drawing is required.
6. After a review batch, regenerate scores so the next cross-fit round can
   use the human anchors. Train the temporal regression student when the
   score run matches the latest review revision.

The two-anchor cap is a workload control, not proof that every event in a
recording is correct. Random audits remain available. If the new regression
model or a later score round finds important disagreements, review another
batch rather than pretending the remaining rows are verified.

## How a human peak becomes a temporal target

For YES, the saved point is an event anchor, not the final training label.
During regression dataset construction:

1. Search a narrow +/-20 ms neighborhood for the strongest measured ACC
   excess peak. This corrects a score marker that sits on a peak's shoulder
   without accidentally jumping to a nearby fast second tap.
2. Use the measured ACC core around that maximum; do not fabricate a wider
   core when the physical signal is too narrow.
3. Require at least four consecutive observed samples spanning at least
   three nominal sample intervals, with no timestamp gap above 1.5 runs.
   If a conflict or missing-run gap destroys that core, the remaining positive
   shoulders are also excluded; they are never trained as a fragmentary tap.
4. Assign target 1.0 to the measured core.
5. Add tapered readiness shoulders (tight: 20 ms before / 30 ms after;
   wide: 35 ms / 55 ms as an Optuna A/B target-shape experiment).
6. Leave unresolved overlaps and disputed boundaries at -1.

A YES therefore teaches the model a short, strong temporal plateau, not one
isolated positive CSV row. NO creates a local negative event window around the
anchor. UNCERTAIN masks its event neighborhood. Human decisions take priority
over automatic seeds.

## Cross-fitted review scores

- One LightGBM review-priority model per development fold.
- Fold 1 is scored by a model trained on folds 2 and 3; similarly for folds 2
  and 3.
- Human anchors from the selected session are used only when fitting the
  other folds; a recording is never scored by a model trained on its fold.
- The score model is for finding candidate anchors. It is not the final
  firmware model and its score is not treated as ground truth.
- Fold 4 is not used to fit or score the review-priority models.
- Fold 0 is never opened during development.

The review-priority score model starts from V10 labels, so its agreement with
V10 is not independent physical truth. Human anchors, event morphology,
negative recordings, audits and firmware-level validation are all necessary.

## Final temporal-regression student

The final model is an XGBoost regressor trained on the continuous temporal
targets above. It uses the existing causal ACC/EMG firmware feature schema,
existing measured placement augmentation, tight-versus-wide target-shape
search, Optuna and the compact C exporter.

- Default search: 60 Optuna trials (configurable from 1 to 200).
- Static exported model-data budget: 14 KiB.
- Candidate ranking prioritizes false-activation caps, firmware-replayed TAP
  recall, four-sample Q20 peak support, near-one peak readiness, double-tap
  success and model size.
- Every candidate is replayed through the existing `tap_gestures` firmware
  twin, including Q20 quantization, four-sample mean, FIRE=17/20,
  SECOND=14/20, REARM=10/20 and the second-tap window.
- The final `TAP_EVENT.h` is a continuous readiness output. It is not a
  binary probability header and must not be installed without firmware ABI,
  flash, cycle and on-device parity checks.

The regression target core is 1.0. The model's predicted maximum is measured
separately (near-one means >=0.98); the output is not calibrated as a
probability. The actual firmware replay remains the decisive event-level
metric.

## Evaluation and safety

- Folds 1–3: development training.
- Fold 4: model selection / validation only; it is never human-reviewed or
  used to fit the teacher/student.
- Fold 0: final one-shot evaluation, kept sealed until explicit evaluation.
- Report per-subtype TAP recall, placement-stress recall, false activations
  per minute, latency, double-tap pair success, four-sample Q20 peak support,
  near-one peak fraction and model bytes.
- Keep FINGER, WRIST, ARM, BAND and NOTHING as locked negatives.
- Original CSVs and V10 labels remain unchanged.
- A regression model that misses the false-positive caps or readiness targets
  is retained only with an explicit failure status, not declared production
  ready.

The teacher, pointer/rhythm references and current model scores are silver or
proxy evidence, not independently measured physical ground truth. Final
acceptance still requires an independently verified event set and real
device tests.
