# Tap Event Workstation — V10 self-learning temporal regression

This is the release path for the existing V10 self-learning tap pipeline.

It preserves the original V10 teacher, cross-fitting, event identification,
self-learning corrections, and review history. It adds a downstream temporal
regression student to improve tap timing around uncertain boundaries.

**This is not a replacement labeler.** The regression trainer consumes the
latest completed V10 self-learning round. It does not launch a new teacher,
replace the self-learning architecture, or blindly relabel rise-up events.
The existing V1 database, source recordings, production make recipe, and
deployed firmware headers remain untouched.

TAP and SWIPE are both positive events. SWIPE keeps the stricter V10
self-learning acceptance policy.

## Start

From the repository root on Ubuntu, in your existing Python virtual
environment:

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation

The browser UI and API listen on `127.0.0.1:8765`. On localhost there is no
token or login. On a shared server, start with `--token` to require the printed
access token (stored in `event_workstation/state/access-token`, mode 600).

On a Mac or Windows client, forward the port through your existing SSH host:

    ssh -N -L 8765:127.0.0.1:8765 root@YOUR_SERVER

Then open http://127.0.0.1:8765 in Chrome.

For direct access on a trusted network, you can use `--host 0.0.0.0`, but do
not use `--no-auth` on a shared or public network. Anyone who can reach the
port can read recordings, alter labels, and start training. Bare HTTP is not
encrypted; use a managed HTTPS proxy if remote access is required.

If port 8765 is occupied, stop the old process or use `--port 8767` and forward
that port instead. Use `--state` for a separate experiment. The default state
is distinct from the V1 state.

## Main workflow

1. **Complete the original V10 self-learning round.** The regression trainer
   requires a completed round with the development recordings and their saved
   label archives. Keep using the existing V10 self-learning workflow; do not
   substitute the standalone V10 CHECK or TAP SCORE V2 trainers.

2. **Review the V10 results.** The main review surface provides recording
   overview/detail waveforms, sample-window zoom, individual-channel view,
   event-dot navigation, teacher/self-learning scores, and shared-session
   locking. Manual decisions are **TAP / NOT TAP / UNSURE** (keyboard shortcuts
   1 / 2 / 3). UNSURE remains state -1 and is excluded from regression training.
   Use Next uncertain dot to move through unresolved regions. Auto-labeling is
   conservative: both TAP scores must exceed 95% for TAP or 98% for SWIPE;
   NOT TAP auto-labeling requires both scores strictly below 50%.

3. **Train embedded regression.** Use **Train embedded regression** in the
   main workstation. Defaults are 60 Optuna trials and a 100 KiB model budget;
   the UI also offers 64, 32, and 14 KiB. The trainer uses the existing
   firmware feature pipeline, feature selection/RFE, and XGBoost/LightGBM
   regression candidates. It does not retrain or replace the V10 teacher.

4. **Inspect the candidate.** The result panel reports fold-4 recall,
   placement-stress recall, per-subtype TAP/SWIPE recall, false activations per
   minute for available negative gesture categories, model size, masked
   uncertain samples, and the readiness result. A candidate marked
   **READINESS NOT PASSED** is not release-ready.

5. **Freeze labels, then evaluate the final holdout.** Development folds 1–3
   train the model; fold 4 is the model-selection proxy. Fold 0 remains sealed
   until readiness passes. **Run final holdout (one-shot)** consumes fold 0
   exactly once. Afterward, the workstation freezes review and training in
   that state. Do not use fold 0 for tuning.

6. **Download and validate firmware artifacts.** Download the model bundle and
   generated `TAP_EVENT.h`. Verify Python/C feature parity, the actual device
   flash/code/cycle budget, streaming latency, tap/soft-tap/double-tap/SWIPE
   behavior, and false activations on real hardware. Firmware parity is
   explicitly reported as unverified until those checks are performed.

## Regression target semantics

The regression student starts from V10's original continuous temporal tap
profiles. Final V10 self-learning tri-state labels and human corrections
control which samples are trainable:

- **1 — positive:** retain the V10 event profile or a bounded self-learning
  recovered positive event.
- **0 — known background:** target remains zero with full negative weight.
  A V10 profile shoulder must never turn a known background sample positive.
- **-1 — uncertain:** target is -1 with training weight 0. Uncertain samples
  are not silently converted into NOT TAP.

If an entire V10 event is uncertain, its full temporal profile support is
masked. A human YES can override known background only inside the explicitly
reviewed interval; human NO rejects the event profile; human UNSURE masks it.
Direct self-learning human corrections take priority over older optional
annotations.

SWIPE uses the stricter self-learning policy and remains a positive event.
The regression target is a temporal event-readiness profile, not a separate
magnitude estimate. STRONG, MID, SOFT, DOUBLE, FAST240, SLOWPINCH, NORMAL, and
their `TAP_*` folder variants are normalized as TAP recordings and retained as
separate evaluation strata. Their target heights are not scaled by magnitude:
a smaller MID target could suppress a valid mid-strength tap under the same
firmware threshold.

Preflight requires trainable TAP and SWIPE events, each available SOFT/MID/
STRONG/DOUBLE/FAST240/SLOWPINCH TAP stratum, and negative rows from every
negative gesture category present in the development inventory (for example
FINGER, WRIST, ARM, and BAND). Missing positive probability arrays in a
previously completed round stop training rather than silently treating a
newly recognized STRONG/MID folder as negative; in that case, run one new
original V10 self-learning round.

## Optional V10 CHECK annotations

The existing V10 CHECK page remains available for reviewing and saving
annotations. The main V10 self-learning regression trainer can reuse those
saved annotations when present, but V10 CHECK is optional and is not a required
parallel labeling or training workflow. Do not use its separate standalone
trainer as a replacement for the main V10 self-learning path.

The TAP SCORE V2 page is also not part of this release path.

Any subsequent V10 self-learning round, self-learning review edit, or V10 CHECK
answer change marks a trained candidate stale and blocks model download and
final-holdout evaluation until it is retrained.

## Release limitations

Fold-4 and fold-0 metrics are weak-reference replay metrics, not physical
ground truth. The model output is continuous temporal readiness, not a
calibrated probability. The four-sample firmware rule and Q20 replay are
reported for comparison, but real-device run-level logs are still required to
confirm deployment parity. No candidate is production-certified solely by
these offline metrics.

## State and backups

`event_workstation/state` is gitignored. It contains the local database,
access token, logs, teacher rounds, self-learning rounds, review history,
immutable student snapshots, models, and C exports. Back up SQLite
consistently and preserve the source manifest and fold roadmap. A changed
source manifest or roadmap requires a new state; never silently remap saved
decisions. Job failures are shown in the browser. Jobs are serialized; do not
run two server instances against the same state.

A server restart does not automatically retrain a successfully initialized
state. The regression student trains from the latest completed V10
self-learning round and its saved reviews; it does not create a new labeling
round itself.
