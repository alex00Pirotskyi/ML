# TAP SCORE V2 — Cross-fitted human review and binary training

TAP SCORE V2 is an isolated workflow alongside V10. It does not delete or
rewrite V10 recordings, labels, reviews, sessions, models or FIT CHECK data.
Its review database and score runs live under the existing workstation state
directory in tap_score_v2/.

## Important category rule: SWIPE is mixed data

SWIPE is NOT a hard-negative class. A SWIPE recording contains real TAP
contacts with motion artifacts. It is a TAP source, not a folder to reject.

- A human-confirmed contact interval in a SWIPE recording is TAP = 1.
- A clearly observed motion-only/no-contact interval, if one is present, is NOT TAP = 0.
- An ambiguous interval is UNCERTAIN = -1 and is excluded from fitting.
- We do not require a motion-only negative to exist inside every SWIPE recording; do not invent one.
- No label is inferred for samples outside the exact selected interval.
- The whole SWIPE recording is never automatically converted to NOT TAP.

The original category remains available as metadata. The final binary model
learns row-level TAP / NOT TAP labels, not a recording-folder shortcut.

## Start

1. Run the existing V10 scan first; TAP SCORE V2 refuses an unchecked inventory.
2. Open /tap-score-v2 and create or resume a named review session.
3. Generate cross-fitted scores.
4. Review only TAP and SWIPE development recordings. SWIPE files are shown first.
5. Each candidate is selected automatically as a short event window. Press YES, NO or UNCERTAIN; the decision is saved and the next candidate opens automatically.
6. Use Random low-score check only as an optional audit for possible missed taps.
7. Final training is blocked until the score run includes the latest review revision.

There is no manual interval dragging or reason selection. The surrounding waveform
is visual context only; only the automatically selected event window is labeled.

FINGER, WRIST, ARM, BAND and NOTHING are locked negative categories. They never
enter the review queue and cannot receive positive labels. TAP and SWIPE are the
only reviewable sources; SWIPE is a TAP source with motion artifacts, not a
folder to reject.

## Cross-fitted score

- One LightGBM score model is trained for each development fold.
- Fold 1 is scored by a model trained on folds 2 and 3.
- Fold 2 is scored by a model trained on folds 1 and 3.
- Fold 3 is scored by a model trained on folds 1 and 2.
- Each development sample receives one out-of-fold score.
- Human decisions from the selected session are included only when fitting
  the other folds; a recording is never scored by a model trained on its fold.
- The score uses the V10 WL-free feature subset plus relative firmware
  cload_lite inputs. Absolute/direct WL inputs are excluded.
- The score is for review prioritization, not a label or calibrated probability.
- Fold 4 is metadata-only during score generation. It is not opened, read,
  scored, used for fitting or used for feature selection. Fold 0 is never opened.

The scoring model is separate from the final firmware model. It never
automatically promotes or rejects its own predictions.

## Human review and persistence

- TAP labels only the exact selected contact interval positive.
- NOT TAP labels only the exact selected interval negative and records a reason.
- UNCERTAIN labels only the exact selected interval -1.
- Human decisions are saved immediately in a separate SQLite database.
- Intervals cannot overlap another active decision; undo before changing an
  earlier answer.
- Undo reverses the latest decision in the selected session.
- Sessions are independent and can be resumed from their last recording and
  sample cursor.
- Random audit windows allow inspection of low-scoring regions that candidate
  selection may not surface.

The final-training gate requires:
- at least one human-confirmed TAP;
- at least one human-confirmed NOT TAP; and
- at least one confirmed TAP interval in a SWIPE recording.

A MOTION_ONLY/no-contact negative inside a SWIPE recording is useful when a
real example exists, but it is optional. The system must not pressure the
reviewer to invent a negative interval in a recording that contains only real
taps plus motion artifacts.

This is a technical smoke-test gate, not a claim that a tiny reviewed dataset
is enough for a reliable model. Review examples across participants and
recording types before relying on model performance.

## Final binary training

The final dataset is built from:
- Original V10 binary seed labels for unreviewed samples.
- Exact human TAP overrides (1).
- Exact human NOT TAP overrides (0).
- Exact uncertain intervals (-1), excluded from fitting.
- Human-reviewed binary intervals protected from standard TAP row thinning
  and given the existing human-review sample weight.
- Existing hard-negative folders (Finger, Wrist, Arm, Band, Nothing) remain
  locked negatives.
- SWIPE remains mixed: both human TAP and human motion-only negative intervals
  are trainable. The entire folder is never locked negative.

TapOnMotion retains its canonical source path but is routed through the strict
SWIPE training/weighting policy.

The final model uses the existing standard binary pipeline:
full feature candidate pool, no absolute/direct WL, relative cload_lite,
differences, ratios, RFE, Optuna, binary F1, and export_plus. The existing
100 KiB firmware model budget and native TAP_EVENT.h interface are retained.

## Validation and safety

- Fold 4 is read only by the standard final binary trainer as its unchanged
  validation set. Human review cannot edit it.
- Fold 0 is never opened.
- Compare V10 and V2 on the same fold-4 recordings.
- Keep per-class confusion matrices and consecutive probability-curve counts.
- Original CSVs are read-only.
- Score generation, review and final training share the workstation job lock.
- V10 remains available as a fallback.

Unreviewed samples retain V10 labels. TAP SCORE predictions are never silently
used as ground truth. The first V2 model is a controlled, human-corrected
baseline, not a claim that all labels have been independently verified.
