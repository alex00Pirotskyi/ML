# TAP peak learning — temporal regression

TAP SCORE V2 is the review-priority and human-anchor interface for the final
TAP temporal-regression student. It is isolated from V10's source recordings,
labels, reviews and existing model artifacts. Review sessions and score runs
live under the workstation state directory in `tap_score_v2/`.

## The model is temporal regression, not a row-wise binary classifier

The final firmware model predicts a continuous TAP-readiness score for every
sample. The target is a temporal shape:

- Designed readiness core: target **1.0** for several consecutive samples.
- Short causal release shoulders: tapered readiness targets between 0 and 1.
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

## How a human peak becomes a temporal target (V2 causal readiness)

A human YES identifies a real event, not its physical acceleration width.
The saved peak starts a designed causal readiness core with target **1.0**.
Historical CSV timestamps do not identify consecutive device inference runs.
Estimate each recording's cadence from 32-row spans, then use two to four
observed rows to approximate the intended four-run firmware duration. A
narrow or weak impact is not rejected solely because its ACC maximum is
narrow or low.

- Use the saved single-point anchor without relocating it. Older manually
  reviewed intervals use the strongest score inside the interval.
- Preserve ordered observations despite host/BLE delivery jitter. Truncate
  a core at a large timestamp gap, recording end, or explicit conflicting
  review. Retain a valid observed anchor even if the full proxy core is
  unavailable; partial and complete targets are counted separately.
  Never synthesize missing feature vectors.
- Two short release shapes (0.30, 0.10, 0.00 or 0.40, 0.20, 0.10) are
  compared. These are designed readiness targets, not physical labels.
- Deduplicate nearby silver hypotheses. Explicit review takes priority;
  truly conflicting or too-close distinct events remain unknown.
- Keep locked negative recording categories at zero. NO provides local
  negative evidence; UNCERTAIN is excluded. Other disputed rows stay unknown.
- Preserve complete positive cores and reviewed negative rows during sampling.

The trainer reads the frozen V2 score artifacts from the session's current
cross-fit run. V10 positive runs with strong OOF agreement (TAP >= .95,
SWIPE >= .98) provide silver targets, and accepted teacher hypotheses can
provide corroborated silver targets. Model-only peaks never become positives.
Quiet negative rows require baseline/OOF agreement and sensor evidence.
These rules are development hypotheses, not new physical ground truth.

Before Optuna starts, write `label_summary.json` and print
`TARGET COVERAGE` / `PREFLIGHT PASSED`. The preflight checks that all saved
YES decisions are accounted for and at least 80% of YES anchors in each of
TAP and SWIPE receive supervision (including partial observed anchors).
Full proxy cores, partial anchors, warmup and conflicting-label rejections
are counted separately. This provisional guard prevents a long search on a
broken training dataset. The summary includes cadence-window counts,
rejection reasons, gesture and provenance counts, sampled rows and weight mass. The base
core-weight adjustment is capped at 20x and targets 15% of negative weight
mass before Optuna's existing core-weight search. It is a tunable training
choice, not an accuracy guarantee.

## Cross-fitted review scores

- One LightGBM review-priority model per development fold.
- Fold 1 is scored by a model trained on folds 2 and 3; similarly for folds 2
  and 3.
- Human anchors from the selected session are used only when fitting the
  other folds; a recording is never scored by a model trained on its fold.
- The score model proposes anchors and corroborates existing silver evidence.
  It is not the final firmware model or physical ground truth.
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
- Candidate ranking prioritizes false-activation caps, cadence-adjusted
  replay recall, Q20 peak support, near-one peak readiness, double-tap
  success and model size.
- Legacy-log replay scales the observed-row moving mean (two to four rows)
  and the second-tap window to estimated logging cadence. FIRE=17/20,
  SECOND=14/20 and REARM=10/20 remain unchanged. Large gaps reset the
  observed proxy. Report strict four-row availability and success separately.
  Neither result verifies device inference continuity; the actual firmware
  rule remains four inference runs. No firmware behavior is modified.
- The final `TAP_EVENT.h` is a continuous readiness output. It is not a
  binary probability header and must not be installed without firmware ABI,
  flash, cycle and on-device parity checks.

The regression target core is 1.0. The model's predicted maximum is measured
separately (near-one means >=0.98); the output is not calibrated as a
probability. Cadence-adjusted replay is a development proxy, not device acceptance.
Sequence-numbered inference logs and real device tests remain necessary
to verify the actual four-run firmware behavior.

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
