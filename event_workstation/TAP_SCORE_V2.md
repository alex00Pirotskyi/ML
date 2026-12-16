# TAP continuous readiness — V10 foundation

The active TAP SCORE V2 workflow is continuous regression end to end. Review
sessions and immutable score runs remain under the workstation state directory
in `tap_score_v2/`. Original recordings and prior model artifacts are not changed.

## Pipeline

1. Deterministic V10 impact localization, original `regression` confidence
   and `tap_id` identities. The active workflow does not consume `state`.
2. Cross-fitted LightGBM **regressors**, trained on the original float profiles
   corrected by saved human annotations. Verify the labels on **LABEL CHECK**
   (`/tap-score-v2/check`): random pages of 12 events per label group instead of
   every recording (see below). The per-recording review stays available.
3. Freeze the reviewed continuous targets and associated sample weights.
4. Extract standard firmware-compatible ACC/EMG diff, ratio and relative
   `cload_lite` candidates, with measured placement augmentation.
5. Scalar regression RFE: screen continuous targets, remove near-identical
   candidates, evaluate weighted RMSE/MAE on development file folds 1–3.
   Fractional targets never become binary classes.
6. Optuna trains XGBoost and LightGBM regressors on the continuous targets.
   Candidates compete on event recall, peak support, false activation caps,
   stress replay and static model bytes (14 KiB).
7. Use `export_plus` to validate and export the compact C model.
   Independently verify on hardware and the sealed final fold.

## Label check (smart verification)

Nobody can look at every automatic label, so LABEL CHECK verifies them the way a
quality inspector checks a lot: with random samples per group, and it stops as
soon as every group is decided.

Every candidate event of the development TAP/SWIPE recordings falls in one group
per category (TAP, SWIPE):

| Group | What it is | In training until checked |
|---|---|---|
| Auto TAP, model agrees | V10 event, teacher support ≥ 0.85 | TAP |
| Auto TAP, model unsure | V10 event, support 0.50–0.85 | TAP |
| Auto TAP, model disagrees | V10 event, support < 0.50 | TAP (down-weighted) |
| Possible missed TAP, model sure / unsure | teacher peak ≥ 0.85 / 0.50–0.85, no V10 event | masked |

Each group is shuffled once with a fixed random key, so the answered events of a
group are always a simple random sample of it. A page shows the next 12 events of
one group as small ACC / EMG / pointer plots around the event, with model scores
and labels hidden. Keys: 1 TAP, 2 NOT TAP, 3 UNSURE, Enter saves the page, Z undo.
Every answer is an ordinary V2 review at the event anchor, so the teacher and the
trainer use it exactly like the per-recording review.

A V10 group is decided by its sample (NOT TAP and UNSURE count as wrong; 95%
Jeffreys bounds):

- **kept**: at most 5% of its automatic TAP labels are wrong. Unchecked events stay.
- **left out**: more than 5% are wrong. At training time its unchecked events become
  UNCERTAIN (no loss). Nothing is promoted to TAP without a human YES.
- after 8 pages (96 checks) the estimate decides, so the work is bounded:
  at most 6 groups × 8 pages, typically 25–30 pages (about 300 checks).

The next page comes from the undecided group with the most unchecked events times
the width of its uncertainty. The page reports the expected number of wrong TAP
labels left in training with a 95% upper bound, and the wrong share per subtype.
Possible-missed groups are optional: confirming them adds TAPs, the rest stays
masked. **Train temporal regression is blocked until every V10 group is decided.**

The groups of a session are fixed by the score run current at its first check
(regenerated scores move events between groups, and a sample only describes the
group it was drawn from). Answers are saved against the latest scores. Training
writes `smart_check.json` with the verdicts and the number of masked events.

On the current development folds (14,485 candidate events, 10,175 V10 events),
simulated checking took 24–30 pages on average (21–37 across runs), whether the
automatic labels were clean or 2% / 8% / 50% wrong in the agree / unsure /
disagree groups. The answers in that simulation were synthetic, not human.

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

Human YES/NO/UNCERTAIN are event annotations. YES replaces a nearby matched
V10 event or adds a missing event profile; NO corrects the associated event
or local motion-only hypothesis to zero; UNCERTAIN masks the conflicting
region. Preserve other events in the same recording. TAP and SWIPE are real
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
but cannot start the active continuous trainer. Resume the same session and
regenerate cross-fitted TAP scores once after upgrading. There is no need to
redo manual review. Subsequent training requires a fresh score revision.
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
session. Reports record the continuous score, target and feature policies.
