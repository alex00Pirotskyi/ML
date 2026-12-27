# Gesture workstation

Install dependencies once from the repository root in your Linux Python environment.

    python -m pip install -r event_workstation/requirements.txt

Run `make` to pull updates and restart the combined workstation in the background. It replaces web servers launched by this user from this checkout, including the separate TAP server. It leaves detached trainers alone. Use `make stop-workstation` to stop the servers, or `tail -f logs/workstation.log` to watch startup. For a foreground launch with custom options, run `python -m event_workstation` directly.

Open [the workstation](http://127.0.0.1:8765/) on the server. From another computer,
open the **Network address** printed in the terminal for the shared network.
The server listens on all IPv4 interfaces by default. There is no login.
Anyone who can reach the port can read recordings, change labels, start training
and download models. The workstation leaves firewall and router settings unchanged.

The default launch ignores previously saved access tokens. Existing commands with
`--no-auth` still work. For local access only, add `--host 127.0.0.1`. To require
a token explicitly, add `--auth`.


Switch trainers with the top bar. The page finishes saving a submitted TAP decision
and releases the recording before leaving. Choose **Resume** when you return.
Training starts only when requested.
Each trainer has its own labels, results and firmware download.

| Page | Start here | Export | Default model data budget |
| --- | --- | --- | --- |
| [TAP](http://127.0.0.1:8765/) | Resume a session or start V10 binary contact review. Uncertain edges stay out of fitting. | `TAP_EVENT.h` in `models.zip` | 14 KiB, adjustable |
| [Muscle activity](http://127.0.0.1:8765/muscle-activity) | Open [V12 Hold stability](http://127.0.0.1:8765/muscle-activity/v12) to compare effort zones, fluctuations, gaps and releases against V11.1 and V11. | `LP_ACTIVITY.h` | 20 KiB |
| [Fit check](http://127.0.0.1:8765/fit-check) | Choose **Auto-label**, then **Train model** for three-channel electrode contact regression. | `FIT_3CH.h` | 4 KiB |

### Muscle activity versions

[V12 Hold stability](http://127.0.0.1:8765/muscle-activity/v12) includes the [tested header](activity_v9/v12_reference/LP_ACTIVITY.h), a separate run history and [research report](activity_v9/V12_RESEARCH.md). The bundled model is ready to download. **Train V12 from snapshot** reuses the current files and reviews with 400 Optuna trials by default. **Rebuild & train V12** scans for changed files. Look for `LP_ACTIVITY_RUNTIME_VERSION 12` in the download.

[V11.1 Four zones](http://127.0.0.1:8765/muscle-activity/v11.1) offers a [bundled header](activity_v9/v111_reference/LP_ACTIVITY.h) and an independent training history. Choose **Train V11.1 from snapshot** to reuse the current files and reviews. The new effort labels are generated during training. Check for `LP_ACTIVITY_REGRESSION_REVISION 2` and see the [comparison](activity_v9/README.md#v111-four-zones).

Open [V11 Regression](http://127.0.0.1:8765/muscle-activity/v11). **Download V11 LP_ACTIVITY.h** gets the selected run, including the bundled 400-trial reference. To retrain, use **Train V11 from snapshot** with existing labels or **Rebuild & train V11** after changing files. The standard firmware prediction call returns all three V11 activity levels. Check for `LP_ACTIVITY_RUNTIME_VERSION 11`. Read the [V11 training and firmware guide](activity_v9/README.md#v11-regression).

Open [V10.2 Binary · PSD Lite](http://127.0.0.1:8765/muscle-activity/v10.2) for the five PSD-based `cload_lite` features. Use **Train V10.2 from snapshot** or **Rebuild & train V10.2**. RFE starts from 105 candidates, with 400 Optuna trials and the same file-only folds and 20 KiB budget. The new panel shows which features survived selection and compares against V10.1. Choose **Download V10.2 LP_ACTIVITY.h** and verify `LP_ACTIVITY_BINARY_REVISION 3`. The firmware API and `core_type_def.h` are unchanged. See [training details and results](activity_v9/README.md).

For a side-by-side test of the quiet filter, open [Experimental · Zero baseline](http://127.0.0.1:8765/muscle-activity/experimental). Click **Train experimental from snapshot** with existing data, or **Rebuild & train experimental** for new recordings. This single job fits the V10.2 base and runs 400 filter trials by default. Read the [paired header instructions](activity_v9/README.md#experimental-zero-baseline) before logging the second output.

Open [V10.1 Binary · Hold & release](http://127.0.0.1:8765/muscle-activity/v10.1). Choose **Train V10.1 from snapshot** with the existing labels or **Rebuild & train V10.1** after adding recordings. Keep the original PSD files with their pointer markers. This job runs 400 Optuna trials by default. Under **Hold and release**, compare the selected run with the latest matching saved V10 or the bundled V10. See the [evaluation protocol](activity_v9/PROTOCOL.md) for the timing assumptions and exclusions.

Choose **Download V10.1 LP_ACTIVITY.h** and verify `LP_ACTIVITY_RUNTIME_VERSION 10` and `LP_ACTIVITY_BINARY_REVISION 2`. This uses the existing three-channel API and raw PSD inputs. Release timing only influences model selection. The tap and release logic stays in firmware.

[Muscle activity](http://127.0.0.1:8765/muscle-activity) opens V9.5. The [V9 bookmark](http://127.0.0.1:8765/muscle-activity/v9) opens the same training, review and export page.

Open [V9.5 vs V10](http://127.0.0.1:8765/muscle-activity/compare) and choose **Train both from snapshot** to reuse your existing activity labels and reviews. Choose **Rebuild & train both** to include new recordings. Each model gets **400 Optuna trials** by default, for 800 total. The paired job stores independent reports and headers under the same run ID. Check the trial count and run ID before downloading. The two bundled references ran 40 trials each.

Open [V10 Binary](http://127.0.0.1:8765/muscle-activity/v10) to train or inspect only the classifier. Its header defines `LP_ACTIVITY_RUNTIME_VERSION 10` and `LP_ACTIVITY_BINARY_REVISION 1`. Use one activity header at a time. Each model scores the three electrodes separately, sharing one set of trees within the 20 KiB budget.

Set **Optuna trials** (default 400). V9.5 extracts 100 PSD features including differences, runs RFE inside each file fold and fits a LightGBM regressor. Each recording stays intact. Separate files from one person can enter different folds. Use **Train V9.5 from snapshot** to reuse existing V9 labels and reviews. V9.5 includes the weakest wrist orientation in Optuna selection and reports file counts by position. Compare V9.4 and V9.5 on three mostly relaxed recordings under **Orientation consistency**.

Choose **Download V9.5 LP_ACTIVITY.h** for the selected run. Check for
`#define LP_ACTIVITY_RUNTIME_VERSION 9` and `#define LP_ACTIVITY_REGRESSION_REVISION 5` before testing. The [V9 header](activity_v9/reference/LP_ACTIVITY.h)
uses a different score scale from earlier versions. Use it for logging only.
See the [V9 guide and evaluation](activity_v9/README.md) for startup and timing.

Expand **Older versions** to open the previous workstations and header links.

- [V8 activity and TAP hold](http://127.0.0.1:8765/muscle-activity/v8) retains the [V8 experiment](activity_v8/README.md) and [TAP hold testing](tap_hold/README.md) with a separate `TAP_HOLD.h`.
- [V7 intensity](http://127.0.0.1:8765/muscle-activity/v7) retains [Optuna training and hold replay](LP_ACTIVITY.md), saved V7 runs and the V5 and V6 rollback headers.

The current APIs use `/api/muscle-activity/v9/`, `/api/muscle-activity/v10/`, `/api/muscle-activity/v10.1/`, `/api/muscle-activity/v10.2/`, `/api/muscle-activity/v11/`, `/api/muscle-activity/v11.1/`, `/api/muscle-activity/v12/`, `/api/muscle-activity/experimental/` and `/api/muscle-activity/compare`. The unversioned activity API remains available to existing V7 clients.
Muscle activity and [fit check](FIT_CHECK.md) share a worker lock. Finish one job before starting the other.

## Resume existing runs

Stop other workstation processes using the same directories. In the original
checkout the combined server uses these existing paths automatically.

- `event_workstation/tap_v10_state/` holds TAP sessions, corrections and models.
- `event_workstation/state/` holds the separate
  `lp_activity_v9/`, `lp_activity_v8/`, `lp_activity/` (V7) and `fit_check/` directories. The previous row review database stays separate.

When switching checkouts, point the server at the original directories. Paths
are printed at startup. Check them before starting a new round.

    python -m event_workstation --port 8768 \
        --tap-state /path/to/old-tap/event_workstation/tap_v10_state \
        --state /path/to/old-models/event_workstation/state

With only a custom `--state DIR`, the combined server keeps binary reviews in
`DIR/tap_v10_state/`. With `--tap-only`, `--state DIR` still names the TAP directory itself.
If direct access is unavailable, you can forward the selected port over SSH as shown below.
Use `--port 8768` to keep an existing TAP tunnel.

## Binary TAP review

The default workstation and the standalone TAP mode use the same contact review,
model selection and exports. To run **only** TAP on port 8768, use

    python -m event_workstation --tap-only

Open http://127.0.0.1:8768 locally or use a printed network address.
Keep one server per state directory. This mode has its own `event_workstation/tap_v10_state/`
and serves only the TAP workflow. Use `--state <fresh-directory>` to start a
separate label set. A named session tracks one reviewer and a resume position.
Reviewers share corrections and reserve different recordings.

For SSH-only access to a remote Ubuntu server, start the workstation with
`--host 127.0.0.1`. In VS Code Remote SSH, forward port 8768 in the Ports panel.
Alternatively, run this in Windows PowerShell and enter the same SSH destination
you normally use. Keep the PowerShell window open.

    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8768:127.0.0.1:8768 (Read-Host 'Your usual SSH user@host or alias')

Use your usual SSH port or jump host options if required. Open
http://127.0.0.1:8768/ in Windows once forwarding is active. The wildcard
address 0.0.0.0 tells the server which interfaces to listen on. If access fails,
check the live process in another terminal on Ubuntu with
`curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8768/`.
HTTP 200 confirms the home page responds locally.

1. Click **Start review**. The first round screens DATA_TAP recordings, builds
   binary V10 seeds, and fits three rounds of out-of-fold models. Folds 1–3
   supply development data. Fold 4 retains the original V10 validation labels.
   Fold 0 stays reserved. TAP and SWIPE can both contain real taps. TapOnMotion
   follows the stricter motion rules. Finger, fist and other fixed negatives
   stay locked.
2. Review the highlighted **contact**. The ACC and EMG panels show measured
   samples. The purple bar shows the recorded pointer state for context. Clicking
   a peak moves the proposed center. Drag within one contact to set an exact
   center of up to nine samples, or drag over unmarked background to add a
   missed tap. Review time is saved by asking once about the impact.
3. **Next learning round** carries your answers into the next fit. You can also
   go directly to **Extract features → RFE → Train** after any amount of
   review. Every unresolved sample is excluded. Explicit binary answers
   survive downsampling and receive a minimum weight of 3.
4. RFE uses only folds 1–3 and keeps at most 250 inputs. The feature builder
   includes relative Lean-lite, difference and ratio candidates and excludes
   absolute WL inputs. Both binary Optuna studies score row F1, payload size,
   event recall and false clicks. Defaults are 60 trials per family and 14 KiB of static
   model data. The search and validated export use the same size limit.
   Download `models.zip` for the selected `TAP_EVENT.h`, ranked alternatives,
   feature schema, studies and reports. The label summary lists effective
   contact decisions and split positions by recording hash.

| Key | Effect |
| --- | --- |
| 1 | TAP keeps the green center at 1. Ambiguous shoulders stay excluded. |
| 2 | NOT TAP sets the selected contact to 0. |
| 3 | Unsure excludes this contact and moves it to Revisit unsure. |
| 4 | Same tap excludes a shoulder next to one labeled TAP. The existing center stays positive. If that center disappears the shoulder returns under Unsure. |
| S | Click the valley between two peaks, then press S. The valley stays excluded and each side gets its own question. |
| ← / → | Move the peak by one measured sample. |
| Enter | Skip without changing labels. |
| Z | Undo this browser tab's last edit, including a split. Undo later answers before undoing their split. |
| F | Toggle full screen. |

### What happens near a TAP

The initial and cleaned scores come from models trained outside the recording's
fold. They are correlated model outputs. They cannot establish ground truth.
The review planner joins nearby disagreements on one impact, including an
isolated score dropout supported by acceleration. It looks for a valley and a
renewed rise in either model or in the acceleration trace, and protects separate
V10 seeds. A gap of 60 ms or more or a timestamp reversal breaks the region.
The plot uses sample order. No missing firmware samples are synthesized.

A supported seed keeps at most nine connected positive samples inside the
original V10 center. Even two confident model votes cannot widen that center.
Disputed edges remain `-1` and stay outside RFE, training and row F1.
A detached model-only impact is a review question. A reviewer can confirm a
new contact or explicitly move the center. Human answers take precedence.
Use **Browse recordings** to inspect confident decisions and **Hide scores**
to judge signals without seeing model votes.

Existing binary sessions use these rules on read. The saved files and edits
stay intact. Counts may change as old automatic extensions become excluded
and detached predictions enter the queue. Resume your session and choose
**Extract features → RFE → Train**. No new learning cycle is required.
Previously exported models keep their historical scores and ranking.

### How binary TAP training chooses rank 1

The LightGBM and XGBoost studies share a frozen label snapshot. Each starts
with a budget-limited tree configuration at positive class weight 10. With
four or more trials per family, the next trial repeats it at weight 4. These
starting points count toward the requested trial count. Every trial
that completes replays its three validation folds in both nominal and placement
conditions with each fold's fitted preprocessor, selected columns and model.
RFE is shared across development folds, so these scores guide model selection.
Fold 4 remains a separate validation set. Fold 0 stays reserved.

Replay uses the measured stream before thinning, with uncertain rows as
timing context only. It starts after the 1.1 s warm-up and resets on a gap or
duplicate timestamp. The firmware simulator quantizes scores to Q20, checks
a four-sample mean at 0.85 and applies rearming and the second-tap rule.
Resolved positive runs supply reference centers, with reviewer peaks taking
precedence. The matching window runs from 100 ms before to 250 ms after a
center. Development recall counts only references with a possible four-row
click endpoint. A click can match only once. A human NOT TAP interval vetoes
a click there. Unmatched clicks elsewhere in a mixed recording have unknown
truth and do not become negative labels.

The search rewards mean recall across represented gestures, including both
taps in observable double pairs. It takes the lower recall and higher false
click count across conditions for each group. The comparison trial has the
best row F1 among trials that detect contacts in both conditions.

- Eligible candidates stay within 1.5 percentage points of its F1 and within
  2 points of its overall, normal, soft, motion and double-pair recall in
  each condition, where measured.
- They cannot increase total locked-negative clicks or clicks on reviewed
  rejections in either condition, or the worst count for any of finger, fist,
  hand and band.
- Among eligible models, prefer fewer clicks in those four groups, then
  fewer overall, stronger event recall, higher F1 and smaller payload.
  Diagnostic alternatives marked ineligible cannot become rank 1.

The order is frozen before any finalist is scored on fold 4. Only validated
C exports inside the actual static size limit are retained. These relative
selection limits do not replace the absolute readiness checks.

Check fold 4 F1, normal and soft recall, double contacts, false activations and
the placement stress checks before any hardware trial. Row F1 measures agreement
with V10. Sparse logs can miss consecutive predictions required by device replay.
An export that passes the numerical checks can still fail the gesture checks.

### Audit a completed binary run

Open the same TAP workstation and scroll to **Binary model**. The saved
report supplies the replay metrics for every export, including the number
of false triggers and the observed time for each negative group on rank 1.
Use **Replay** to switch both tables between nominal and placement stress.
New runs show the development comparison under **Why rank 1 won**. Older
runs show their CV row F1 order. The readiness checks run separately and
do not promote an alternative model.

The four-sample check looks for a complete window between 45 ms before a
reference tap and 80 ms after it. The conditional rate includes only taps
with an available window. The readiness check includes every reference tap.
Click matching uses a wider interval from 100 ms before to 250 ms after the
reference. A click can match only once. Negative rates count replayed clicks
per observed minute, with gaps excluded. Low recording coverage limits the
conclusions you can draw about device performance.

Choose **Compare on the same rows** to score the saved baseline, cleaned
model and rank 1 against unchanged V10 labels on fold 4. All three use the
same finite rows. The second F1 column uses the trainer's subset, including
its TAP and SWIPE thinning. Check the message above the table for agreement
with the original rank 1 confusion counts. The remaining columns count all
scored rows and separate extra positives into tap edges, detached runs
within 40 ms, more distant runs and locked negatives. The contact grouping
uses a 60 ms gap. Replay uses a stricter maximum interval of 6.67 ms.

The first comparison reads the fold 4 recordings and caches aggregate
counts for the matching cycle and export. It never trains, edits reviews or
reads fold 0. **Save audit JSON** includes all ranked replay results and
the comparison if loaded. You can also save the replay results alone
after starting a different learning cycle. The file omits recording names,
reviewer details, raw signals and model weights.

### Check the latest completed learning cycle

    python -m event_workstation.tap_report

Run this in a second terminal from the same checkout. Use `--state` if the
server uses a custom state directory. This reads saved predictions and a
snapshot of the current review database. It does not refit, modify labels,
or open fold 0. Check the reported cycle, especially if a newer job is active.

The three passes within each fold compare a threshold of 0.85 with the original
V10 samples. Their uncertainty count starts with carried exclusions and
accumulates disagreements before the contact planner runs. Use
`current_review.pending_contacts` for the remaining workload.

The four `extra_samples` counts partition all development samples predicted TAP
that V10 labeled 0. An overhang belongs to a predicted run which also touches
a V10 positive. Detached runs are near if any sample is within 40 ms of a V10
positive in the same uninterrupted segment. `--near-ms` changes only this
reporting distance. The last group covers locked negative recordings.
These are sample counts. They do not establish how many gestures fired.

The review counts show how often a score crossed threshold in a human TAP
center or a rejected interval. These selected contacts are a diagnostic
sample. Compare the stored fold 4 event recall and negative replay counts
with the parent cycle before drawing conclusions about generalization.

## Previous workstation modes

Use `python -m event_workstation --selflearn-ui` to reopen the row-based
V10 dashboard and [TAP Score V2](TAP_SCORE_V2.md). The following instructions
cover the older `--legacy-ui` event teacher and its experiments.

A self-hosted experimental labeling + teacher + regression-student workflow
on top of tap-final-recipe-14kb. The existing production make train recipe,
existing V1 database, data and deployed headers remain untouched.

## Start the legacy event teacher

From the repo root on Ubuntu, in your existing Python venv:

    python -m pip install -r event_workstation/requirements.txt
    python -m event_workstation --legacy-ui

The legacy mode uses the same open access settings on port 8765. On first
startup it launches a background inventory, contact screening, candidate
generation and an initial teacher job. Open the local or network link printed
in the terminal. Use `--host 127.0.0.1` if you connect through an SSH tunnel.

If port 8765 is occupied by the old V1 process, Ctrl+C that old process first,
or use --port 8767 and forward 8767 instead. Use --state to create separate
experiments; the default is distinct from the V1 state.

## Workflow

1. Scan exact DATA_TAP files in existing DATA/fold_roadmap_files.json.
   SHA of decompressed content and original fold membership are checked.
   Missing/mismatched files stop initialization; errors and suspected two-
   electrode disconnections are quarantined. No DATA_LONG_PRESS data read.
2. Ultra-tight silver seed: strict jolt/contact with EMG support and reliable
   pointer. Every row in trusted negative folders is zero. Off-beat and
   release candidates inside TAP/SWIPE are unresolved, not automatic negatives. The original tap_signal machinery
   supplies repaired pointer roles, and independent weak ACC, EMG and
   missing-pointer/beat proposals complement it.
3. Development folds 1-3 only: offline full-context per-axis/zone teacher,
   leave-one-file-fold-out. The older pretrained teacher is deliberately not
   used because its training may include the reserved folds. Human feedback
   has priority. Random audit decisions are withheld from teacher fitting.
4. Review only TAP/SWIPE candidates: 1/2/3 TAP/NOT TAP/UNSURE. Negative folders
   are immutable and never reviewed. NOT TAP identifies non-event candidates,
   not other intended gestures. Evidence hidden by default. Click near peak
   to adjust anchor; an anchorless event can remain an event without a
   trainable temporal core. User decisions are recorded append-only in SQLite.
5. Retrain teacher after a batch of reviews (default auto every 10, selectable
   25/50/100 or manual-only directly on the review page). A review or undo
   increments the review revision; the counter shows changes since the last
   successful teacher fit. The browser triggers the full out-of-fold refresh,
   not incremental training. Refresh may temporarily pause review. A failed
   teacher refresh requires a manual retry.
   Auto proposals only on independently supported evidence + extreme score
   and sufficient blind audits (at least 75, Wilson lower bound >=95%).
   Only positive auto-promotions are allowed inside TAP/SWIPE.
   They do NOT recursively train their own teacher, avoiding cross-fold
   feedback leakage. Teacher/human disagreements remain high-priority.
   This is a conservative iterative supervised teacher, not a free-running
   pseudo-label self-training loop. Uncertain events can remain unresolved.
6. For the final peak-anchor workflow, open /tap-score-v2. Generate cross-fitted
   review scores, confirm a small number of peak anchors with YES / NO /
   UNCERTAIN, then regenerate after a review batch. Train temporal regression
   from the latest session. A YES anchor is shifted to the nearby measured ACC
   maximum; the measured core receives target 1.0 and its onset/offset receive
   tapered readiness targets. A narrow core is not artificially widened.
   Fold 4 is used for model selection, not training. The default per-kind
   negative cap is 1 false/min, user-adjustable. Selection prioritizes meeting
   caps under placement stress; if none passes, the best candidate is retained
   with an explicit failure status.
7. Download TAP_EVENT.h from the browser. It is a continuous temporal
   readiness output, not a calibrated probability or a binary classifier.
   Clamp to [0,1], quantize round(score*20), and pass it to the existing
   firmware gesture rule. No automatic firmware replacement. Validate the
   C ABI, flash/code/cycles and Python/C/device parity.
8. Optionally freeze and evaluate final fold 0 exactly once; thereafter the
   server blocks further edits/training in this state. Use an independent new
   reference dataset for further tuning.

Fold 4 is development validation only (never reviewed/trained by teacher or
student), fold 0 stays reserved until explicit evaluation. Physical truth is
NOT established by traces, pointer, rhythm or model predictions. All replay
results are weak-reference metrics. The trainer quantizes each regression output to
Q20 and replays the exact four-sample moving-mean firmware rule (FIRE=17/20,
SECOND=14/20, REARM=10/20). Real device run-level logs are still needed to
confirm deployment parity. The measured 1.0 core and tapered shoulders are
proposed temporal targets; compare models before adoption. Known false
positives and hard-negative categories are reported separately. No result is
production-ready without independent physical events and real device testing.

## State

The ignored `event_workstation/state` directory contains the database, logs,
teacher rounds, immutable student event snapshots, model and C exports.
Back up SQLite consistently and preserve manifest/roadmap. A changed source
manifest or roadmap requires a new state (never silently remap decisions).
Job failures are shown in the browser. Retry initialize on errors; training
jobs are serialized. Do not run two server instances against the same state.
A server restart does not automatically retrain a successfully initialized
state. If a worker is still running it is detected by the job lock.

## Standalone experimental trainer

    python -m event_workstation.jobs --state event_workstation/state regression

This uses the same serialization lock as the browser. Use the browser to
freeze decisions and control jobs, rather than running the standalone
entry point concurrently.

## Verification

    python -m pytest -q event_workstation/tests

These are small synthetic tests, not the full corpus or firmware bench.

### Fixed recording protocol update
The first startup after this update migrates the existing database in place and
refreshes the teacher. Existing TAP/SWIPE decisions and candidate IDs survive.
Previous negative-folder reviews are preserved as history but ignored. Old
off-beat negative seeds become unknown; previous automatic labels are cleared.
Old student artifacts are retained but require retraining under the new policy.
If an older worker is active, migration is scheduled by the status request once
it releases its job lock. No rescan is needed for a completed inventory.

### Recording overview and label inspection
The review screen shows the original filename, category, event timestamp, file
length, and per-recording counts. The full-record overview uses peak-preserving
ACC/EMG decimation. All candidate markers use the current effective label and
its provenance (human, seed, teacher, unresolved), not final regression targets.
Click any candidate in the full-record or ±3s overview to inspect it; already
reviewed candidates are read-only. Back to smart queue resumes active learning.
The detailed plot retains its original sampled data. Labels default to hidden
for random audits, and manually selected candidates or revealing labels marks
the review as evidence-exposed. Validation and final recordings stay inaccessible.

### Save and resume
Each review/undo commits to SQLite before the server acknowledges it. A shared
operator session checkpoint in the same database stores the current candidate,
inspection mode, peak adjustment, zoom, queue mode, label/evidence visibility,
prior evidence exposure, and teacher refresh interval. It autosaves on view
changes; Save progress forces a save and displays the server acknowledgement.
On reconnect, the browser restores the last acknowledged checkpoint and skips a
queue candidate already reviewed before shutdown. Session writes do not modify
labels. Unfinished teacher/student jobs are not resumable mid-fit; a completed
fit and all committed reviews remain on disk. Use the same --state directory
and keep it backed up. Multiple browsers share a single operator checkpoint.

### Live learning history
The review page tracks the last 10 measured teacher rounds: accepted-label
coverage, unresolved and promoted candidates, extreme-score unresolved
candidates and the ambiguous score band. A fixed common cohort of active,
binary, evidence-hidden audit decisions is rescored using stored out-of-fold
predictions for each displayed round. Report balanced agreement, per-class
recall and Brier score; small samples are explicitly preliminary. Audit
labels are not fitted, but also inform the promotion gate, so this is a
development diagnostic, not final accuracy. Pre-answer teacher scores are
logged with future reviews and their agreement is reported separately
(active questions are selected, not representative). Known negative
candidate scores >=0.85 are a diagnostic, not firmware FP/min. Old rounds
without saved scores cannot be reconstructed; the currently deployed round
is captured as a baseline on first access or next teacher fit. The smart
queue prioritizes model uncertainty and seed conflict, with a soft penalty
for the three most recently reviewed recordings to increase diversity.
No score-only negative labels or final-fold reads are introduced.

### Tap discovery workflow
Smart mode attempts eight new likely-tap confirmations (unresolved,
non-audit candidates with teacher score >=0.5), one challenge and one blind
audit per ten active review decisions. Discovery prefers the highest scored
unresolved hypotheses and lightly diversifies recordings. If none remain,
fall back to challenge questions. Low scores only deprioritize a candidate;
no negative label is inferred. Explicit audit/unknown/hard modes remain.
The dashboard separately shows TAP confirmations among the last ten discovery
questions and per-round confirmations, counting UNSURE in the denominator.
Previously answered questions cannot be assigned a discovery category
retrospectively. Confirmation rate measures reviewer effort, not recall or
overall accuracy; blind audits and negative checks remain.

### Two-view active learning (experimental)
The new teacher trains a full waveform LightGBM and a temporally pooled
morphology LightGBM on the same development file folds, without consuming
previous automatic labels. It caches unsupervised MiniBatchKMeans pattern
clusters. Smart mode uses four representative questions, two committee
challenges, two rare-event questions, one verification and one monitoring
audit per ten decisions when available. Pattern membership never grants a
label. Both teachers must score >=.98 for positive proposals or <=.02 for
negative proposals, plus temporal constraints. Automatic negative proposals
are limited to release/inpress candidates away from potential taps; they use
narrow, down-weighted row targets. Verification requires at least 75 distinct
recordings per class and Wilson lower agreement >=.95; only new blind
verification reviews count. This is an empirical conservative gate, not a
formal guarantee of risk under repeated adaptive testing. A separate random
monitoring partition remains excluded from fitting and promotion checks.
The review controls display the mean out-of-fold teacher score and both view
scores by default, except on blind audits. Revealed audits cannot count as
blind. Teacher score is not a calibrated probability. Prior reviews and
models remain in place; new policy publishes only after a complete fit.
This implementation does not yet include a temporal CNN, learned sequence
model, whole-sequence annotation editing or validated cluster-level transfer.

### Named review sessions
The browser asks you to start a named session or resume a saved session on
 every entry. New sessions start with zero personal answers and default view
settings; the shared labels, teacher, folds, and training results are not reset.
Each session stores its own cursor, peak adjustment, visibility, queue and
refresh interval, and counts its own active review decisions. Save & switch
session waits for the current checkpoint to be acknowledged before returning
to the chooser. Undo affects only reviews belonging to the active session.
Existing single-session checkpoints and review history are imported once as
"Recovered session", without deleting or rescanning recordings. A cursor
already answered in another session is skipped on resume. Exposure persists
across sessions so an exposed audit does not become blind. The session name
is a display label, not a separate dataset, user account, or access boundary.
For independent ML experiments use separate --state directories instead.

### Gold V3 file-first backend
A ten-recording review block belongs to a named session. Each file has a
high-value first pass, followed by ambiguous or unscored ordinary points.
The pointer-independent impact expansion proposes low-amplitude local
peaks on each ACC axis relative to a sensor-only quiet baseline, across the
entire recording. It appends candidates to existing checked development
recordings without replacing IDs or source CSVs. Thresholds are experimental;
candidate recall is not established until independent full-file review.
New impacts and contradictory contact evidence require review at any score.
Only obvious release/inpress candidates below 0.25 and supported contact
seeds above 0.85 receive automatic UI suggestions. Human decisions take
priority and receive eight times seed weight in the teacher (experimental).
Peak shifts recenter reviewed TAP training features. The binary F1 adapter
uses only human corrections and independently gated teacher promotions,
never raw UI confidence suggestions. The previous pressed baseline and
nine-row cap remain as the experimental control, not a proven replacement
for V10. No automatic promotion from the expanded candidate set is assumed. The standard pressed top block uses the 0.4-decade cutoff
and the original timing limits, with a hard maximum of nine inclusive
raw samples (39.6 ms at 4.4 ms/sample). Shorter contacts remain valid;
the original three-row minimum applies when available. Baseline, teacher
and human contact blocks all obey the cap. If overlapping blocks produce
a longer positive run, weak boundary rows are masked as unknown rather than
forcing a negative. The Gold waveform preview uses the same nine-sample cap.
A recording can finish when all mandatory questions have answers
(including UNSURE, which remains unknown).
Existing partial plans resume with their remaining points; old partial files
can be selected again in a subsequent block. Blind-audit markers remain in
their separate queue. Queue grouping never changes labels. A
bounded prepared-signal cache verifies the source hash on cache misses; label
metadata and waveform transport are separate. Atomic batches require explicit
answers for visible events in the active recording. A manually added contact
must lie inside the recording and not duplicate a nearby existing hypothesis.
No blind audit may be batch approved, and assisted-file exposure disqualifies
future blind checks on that recording. A deterministic subset of untouched file
hashes is reserved from assisted review. This is not a fully independent new
physical-ground-truth audit dataset. Existing gate thresholds remain unchanged.

The Gold mode is the default in the browser. It shows progress for a bounded
10-recording block and the scheduled tasks in the current file, not a global
unresolved-candidate completion percentage. The browser caches three complete
waveforms, uses local navigation and prefetches the next eligible waveform.
Teacher scores and event decisions are refreshed as metadata. Batch selection
is explicit and must be submitted; unsubmitted selections are temporary.
Click empty timeline space to inspect a missed contact, use Add missing TAP,
and confirm the location. Undo in Gold mode is scoped to the active file and
named session. Advanced queues and the blind audit mode remain available.

### Non-blocking teacher refresh
Training revision counts actual supervised fit changes, including seed
corrections/undo, not blind audit or unresolved UNSURE answers. A teacher job
reads a consistent SQLite snapshot, fits outside the write transaction and
publishes scores atomically. The server permits review during a normal teacher
or gate-only update once the current policies are initialized. Publication
recalculates acceptance against the latest human decisions and temporal guards;
new events absent from the snapshot remain unscored until the next fit.
A separate verification job recomputes gates without fitting models. Student
training and final evaluation still lock editing to preserve their snapshot.
The browser does not auto-fit in blind audit mode. Initial baseline student
training no longer requires a prior human review if usable seeds exist.

### Student-driven supervision and readiness
Train a baseline/checkpoint using the existing Training & results tab. After
training, replay the selected causal student on checked DEVELOPMENT recordings
only. In trusted negative folders, false activation locations become weighted
hard-negative training examples, never review questions. In positive files,
unmatched student activations and poorly detected proposed contacts become
high-priority questions if the event was not already human-reviewed or reserved.
This is hard-example mining on training data, not an accuracy estimate.
The readiness panel reports proposed per-gesture recall/four-sample targets,
false-activation caps, and memory budget. Missing validation groups fail the
relevant criterion; a low-FP model with poor recall is not ready. Compare actual
checkpoint metrics and independently verify the device before deployment.
The gold contact core can survive an unresolved neighboring hypothesis only
when the contact itself was explicitly human-confirmed; conflicting known
negatives and overlapping positive regions stay masked. No artificial widening.

### Frozen verification checkpoint
Training & results offers a dedicated fixed audit. Freeze an up-to-date
teacher and acceptance revision, preselect withheld eligible proposals
from distinct never-reviewed, never-assisted recordings, and mix classes
in a randomized order. Default 299 checks per class: a nominal one-sided
95% exact binomial lower bound of 99% requires all 299 correct. UNSURE is
not counted as success. Insufficient samples may be reviewed as a diagnostic
but cannot certify that class. No repeated early acceptance. Verification
answers are stored separately and never fitted. Ordinary edits/jobs are
paused for the snapshot; abort retains its sample history. A passing class
can enable the existing temporally guarded automatic acceptance for that
exact round and review revision; subsequent model/review changes invalidate
the certificate. Older empirical gate approvals remain provisional silver,
not certified gold. The bound describes file-weighted trace judgments under
nominal sampling assumptions, not absolute physical truth. Independently
reviewed full sequences and synchronized contact/video still matter for
missed-event recall and deployment assurance.

Pointer and rhythm evidence is visible by default during ordinary review.
The Evidence button (E) hides/shows it, and the preference persists per named
session. Legacy blind audits start hidden and explicit exposure invalidates
blind status as before. Frozen verification can show raw pointer/rhythm by
default because predicted labels, teacher scores and derived roles are
removed server-side. Existing checkpoints without the new preference default
to visible in ordinary review.

Review keyboard shortcuts: 1 TAP, 2 NOT TAP, 3 UNSURE, Z undo, E evidence,
L labels, Enter Next recording (Gold review only). The Next recording button
is alongside the other review actions. Enter works even when a review button
retains focus after a click; text inputs and unrelated controls keep their
normal behavior. Enter / Next recording is enabled only after all mandatory questions
are answered. Answers 1/2/3 automatically advance to the next required
point using the cached waveform; automatic labels remain editable. The server also
rejects attempts to defer or close an incomplete recording, including older
clients. Unsubmitted batches cannot be silently discarded. The ten-recording block
still ends at its normal checkpoint.

### Simplified Training & results
The main training tab contains only the current teacher-quality dashboard
and one Start training button, plus concise training status/result text.
Agreement uses the published out-of-fold score against active binary human
answers (0.5 teacher boundary); selected assisted answers are diagnostic.
Blind monitoring agreement is shown separately, with counts and a missing-class
warning. Committee disagreement uses the two teachers' class predictions on
unreviewed development candidates; uncertainty is a score band, not ground
truth. One-click student training keeps server defaults and excludes unresolved
events. Existing detailed statistics, verification, manual teacher refresh,
export and final evaluation controls are available in Advanced tools on the
review tab. No training policy or label changes are required for this UI update.

Training report serialization normalizes NumPy scalar values to native JSON
numbers and booleans, while still rejecting NaN/Infinity and unsupported
objects. The model-ranking cap flag is explicitly a Python bool. A synthetic
end-to-end training smoke test exercises the actual seven-trial training loop,
validation metrics, progress JSON, C export and final report. This is a
software regression test, not evidence of real-data model quality.

### Optuna embedded regression training
Start training now runs 40 sequential Optuna TPE multi-objective trials using
both existing tight and wide regression target variants, with the fixed
0.85 firmware threshold, 14 KiB static-data limit and original false-activation
caps. Each trial uses the same frozen labels and fold 4 development proxy;
core weighting and tree parameters vary. Two target matrices are prepared
once and temporary NumPy files are removed when the run ends. Rank by the
existing caps-first event-performance key; export up to ten distinct feasible
trials with validated C headers, original fitted joblib models, JSON reports
and schemas. If fewer than ten can be exported, report the actual count rather
than relaxing the budget or fabricating models. Root-level artifacts still
represent rank 1 for the existing export/mining/final-evaluation workflow.
Each run includes an Optuna SQLite study, trial JSON, live status JSON and
models.zip. Fold 0 remains unopened. These are candidate models, not final
production acceptance. The synthetic smoke test exercises ten trials and
all ten exports, without reading real or final evaluation data.

The simplified Training & results page now also contains a live training
panel and run browser. Follow current stage/trial/export counts, inspect the
worker log and compare ranked model metrics. Select an earlier run, copy its
server path, copy a C header, open a JSON report, download individual artifacts
or download models.zip. File access is read-only and limited to known run IDs
and allowed artifact names; temporary training matrices and symbolic links
are excluded. The same server access settings apply.

### Investigating poor device recall
Run `python -m event_workstation.diagnose > tap_diagnosis.json` from the
repository root to measure current target attrition by gesture, event role
and provenance, and summarize saved ranked/trial metrics. It reuses the
actual tight target builder, reports geometric exclusions, overlap masks,
partial/zero cores and observed four-sample coverage after warmup. It uses
a read-only SQLite snapshot and checked development TAP/SWIPE recordings
only. The current label revision is reported alongside any existing run
revision. No training, label changes or final-fold access occur.

### Production-direction binary F1 trainer
Start training now invokes the actual repository train_tap_f1.py
optimize_tree_simple() with original F1-at-0.85 / size search, file folds,
preprocessing, feature selection and final fit. The dataset adapter uses
existing tap_signal pressed labels with tight top settings (0.3 decades,
40 ms after peak, original minimum rows), preserves soft/second contacts,
and applies explicit human and gated teacher corrections. No regression
shoulders or minimum four-run target exclusion. This intentionally uses
pressed+top rather than the old pretrained teacher's tight confidence
filter: the current workstation teacher and reviewer provide corrections,
without importing a potentially leaked historical teacher. Unresolved
proposals are not all erased from the original signal baseline; genuine
uncertainty and explicit unsure/conflicts are excluded. Original RFE,
within-channel EMG, no WL, Lean-lite, placement augmentation, row thinning
and sample weights are reused. Only checked files; folds 1–3 train/CV,
4 development validation, 0 completely reserved. By default 2600 total trials
(1300 per family), 100 KiB maximum static payload, 6 KiB size-objective floor,
native Pareto export up to five per family. The
server saves and displays native binary TAP headers, CV F1 and event replay
metrics. F1 ranks candidates; FP caps are diagnostic and readiness checks,
not a filter that ranks non-responsive models first. Old regression runs
remain available; old regression-driven review hints are cleared after a
successful binary run. Full actual-corpus quality must be tested on device.

Binary adapter regression tests run the original F1 trainer on a synthetic
canonical four-fold development subset (reserved fold 0 rejected), check
its actual F1 objective and C export, preserve weak positive blocks and
human overrides, and compare in-memory Lean-lite frame counts with the
existing generator. The original LightGBM/XGBoost studies are copied to
readable SQLite files in each completed browser run.


### Live 64 KiB reference monitor
The shared review/training dashboard automatically fits one fixed LightGBM recipe
per development recording fold after a teacher round, using the 95 historical
firmware inputs, the binary adapter labels, human corrections and locked negatives.
Teacher pseudo-labels and audit answers are excluded from fitting to prevent
indirect held-out fold leakage. The reference uses the original row mix and
weights; its exact estimated compact static payload must fit 64 KiB. It is not
an Optuna search or an exported/validated C header. The dashboard shows row-level
confusion at 0.85 and separate reviewed-event confusion from firmware replay,
plus soft recall and negative-folder false clicks/min. Human candidate reviews
are selected, not unbiased physical ground truth. Neither fold 4 nor final fold
0 is read. Data and label caches live in state/reference64/cache; the initial
fit may take longer and require additional disk space. New rounds preserve the
last complete matrix during fitting, with revision, progress and stale status.
Review remains available during the reference job. A manual refresh is available.

### Activation-zone review (64 KiB model as review teacher)
The default tab uses frozen out-of-fold sample probabilities from the latest
64 KiB reference fit. Every consecutive probability run >0.50 is a review
zone; independent impact hypotheses with no nearby activation are also queued.
Priority is probability excess area and disagreement with provisional labels,
not proof of event identity. All tasks for a recording must be answered before
moving on. Click the overview to inspect an arbitrary location or add a missed
area; drag the actual TAP window (1–9 raw samples), add more windows for doubles,
or mark the entire region NOT TAP / UNSURE. A TAP answer explicitly labels the
rest of its reviewed region NOT TAP. Existing point reviews remain intact in
the database; exact zone decisions supersede them only inside the reviewed area.
Undo is available while the recording is open. All answers are immediately saved.
The reference model refits after ten zone changes, independently of the old
event teacher. Both reference and production binary label assembly consume the
same explicit ranges. The previous complete reference results and the active
recording's frozen probability curve stay unchanged during fitting. Snapshot
prediction arrays are stored under state/reference64/round-*/zone_predictions;
keep snapshots referenced by unfinished zone plans. Fold 4 and final fold 0 are
never used by zone review. The old point-review workflow remains available.
The row confusion matrix for explicitly reviewed zones is reported separately;
the reviewed-event metrics now include zone TAP windows and rejected activation
intervals without counting an old point twice in the same reviewed area.

Very short activation runs receive up to nine rows of editable context without
overlapping another zone. Explicit reviewed rows bypass the legacy half-row
sampling and receive a minimum weight of 3 in both the reference and production
training (an experimental choice, not yet a demonstrated optimum). The raw
binary label assembly protects manually selected contact windows when an old
positive tail adjoins them. Adjacent distinct TAP windows require a separating
non-TAP row.

### Bounded activation-zone active learning
A recording now requires at most ten selected priority questions by default
(four activation disagreements, four potential missed impacts, two representative
spot checks; empty categories are filled from other candidates). Questions are
ranked using probability excess, provisional label disagreements, contact evidence
and within-recording diversity. This is an acquisition heuristic, not an automatic
labeling rule. Optional regions remain selectable via the overview or Show all
zones; closing the priority batch does not create answers for them. Existing
unfinished all-zone plans are upgraded in place, counting saved decisions toward
the budget and preserving all candidates. Explicitly added manual regions are
also priority questions. Finished recordings are not sampled again within the
same reference snapshot. The next fit and current human interval labels are
unchanged.

### V10 automatic self-learning (no manual questions)
Open Training & results and click Run self-learning (default 3 rounds). The
original repository V10 labeler is used unchanged, including its 3–13 row
contact block. A development fold is never used to fit its own teachers:
within the other two folds, cross-score and withhold disagreements, then fit
on the remaining original labels. State 0 with p > .50 or state 1 with
p <= .05 becomes uncertain. New corrections are assigned only at the end
using two consecutive model rounds: stable >= .90 TAP, stable <= .05 NOT
TAP. New TAP blocks must have 3–9 consecutive samples; broad activations
remain unknown. Entire original TAP blocks may be removed only if all rows
score <= .05 in both rounds. Hard-negative folders are never relabeled.
Unresolved rows are -1. Certainty is the minimum support for the assigned
class over the last two rounds, not calibrated ground truth; unknown rows
have certainty 0 and hard negatives have certainty 1 by folder contract.

Outputs: state/selflearn/<run>/labels/<source_sha>.npz and .csv.gz (row index,
source timestamp, original/final state, previous/current probability, certainty
and uncertainty); manifest.json maps each SHA to the source path/fold.
The raw recordings and existing human reviews are untouched. Existing manual
or event-teacher labels are intentionally not used in this clean experiment.
The initial and final 64 KiB single models are evaluated on untouched fold 4
using identical V10 proxy labels and negative-folder replay false clicks/min.
Fold 0 is never read. The three outer folds use separate inner cleaning, so
there is no indirect target-fold feedback during label generation. Final F1
training is explicitly selected with Train final F1 from cleaned labels;
its validation labels remain V10 and the existing original F1 trainer is used.
The ordinary legacy training button retains its original behavior.

Saved human reviews are also measured against the outer-fold teacher replay
before and after disagreement cleaning, strictly for evaluation. The reviewed
sample is selected, so this is a diagnostic rather than unbiased real-world
accuracy. Exported timestamps are original raw timestamps (not replay-relative
milliseconds); the NPZ includes both.

### Previous row-based V10 server

The `--selflearn-ui` option opens a single Start dashboard, with no review tabs,
review sessions, event teacher refresh, or automatic 64 KiB reference job.
Start runs the existing three-round V10 self-learning process. During label
export, atomically published partial manifests make completed development
recordings inspectable. The canvas shows original and cleaned labels, initial
and final model probabilities, certainty, disagreements, ACC, EMG and pointer
state, with a full-file overview, zoom, filtering and row-level hover values.
The completed dashboard compares fixed validation metrics and confusion
matrices. No validation/final recordings are available in the plot picker.
Previous code and saved reviews are retained for recovery only; the old UI
is not routed by the default server. The 14 KiB trainer remains available
in the repository but is deliberately absent from this single-purpose UI.

### Human corrections on the minimal page
Start / Resume opens a named session (existing names are available), launches
one self-learning worker only if no completed run exists, and resumes a saved
recording and row. The session cursor and corrections are persistent SQLite
records. Existing legacy event and zone reviews are preserved separately.
The plot automatically selects unresolved automatic regions; 1 confirms the
suggested 1–9 sample contact, 2 rejects the selected interval, 3 excludes it.
Click/drag the detail plot to choose another region, Enter skips, Z undoes the
last session correction. There is no mandatory full-file sweep. Corrections
immediately overlay the displayed and final-training labels, and are included
in the next explicitly requested Update model run, without held-out-fold
leakage. The original V10 validation baseline remains unchanged. The server
shows a worker acknowledgement, log, and startup errors. The model update
uses a snapshot of human corrections at its start; edits made later remain
saved and can be included in a subsequent update.

### Iterative labeling cycles
Start / Resume launches the first cycle only. Original V10 labels are kept
unchanged. Next learning round is available after the first completed
cycle whenever no model job is active, even with unresolved dots.
The previous effective labels (including human corrections and optional
automatic batches) are the new teacher inputs. State=-1 is carried forward,
excluded from all fitting pools, and reconsidered with out-of-fold
predictions. The same stable-score resolution thresholds apply: both of
the last two self-learning scores at least 0.90 for TAP, or both at most
0.05 for NOT TAP. Otherwise the unknown stays unknown. Explicit human
answers are preserved. The report records input and output uncertainty.
Strict final F1 training requires every development label to be binary.
Alternatively, Train resolved labels explicitly excludes remaining -1 rows
from feature selection and fitting while preserving them for future review.
Validation fold 4
remains original V10 and fold 0 is never opened. Review is locked during
jobs; the next completed generation automatically opens. Old sessions and
recordings are preserved. Agreement is not independent physical truth,
and uncertainty need not decrease monotonically. A new round still
requires enough known samples of both classes for every fitting fold.

### Simple dot review
The default UI displays a full-file ACC overview and a local ACC, EMG and
PointerState view with colored dots. No probability curves, area ranking,
contact-window selection or fixed nine-sample rule. Each yellow dot maps to
one contiguous unresolved run; pressing TAP or NOT TAP assigns its entire
actual run, without expanding or clipping it. Green/red dots show effective
human decisions and may be corrected. Model score and previous label appear
as text. The review advances automatically, and the dataset-wide zero-unknown
gate remains unchanged. The original V10 labeler stays intact; in future
self-learning rounds stable high-confidence positive rows are no longer
restricted by a sample-count cap. This can permit wider positive runs and
must be checked against held-out gesture protection. Existing artifacts and
reviews are not regenerated or erased.

### Review display controls
All effective positive runs (including automatic V10 and self-learning
labels) are visible as green dots, with human-confirmed/mixed labels outlined.
The thin green sample ticks show the exact effective positive rows. Yellow
dots remain the only unresolved review targets. The teacher TAP probability
(first score of the current cycle) and final self-learning TAP probability
are displayed separately at the marker row. Older artifacts without an
initial score show no teacher value. The visible sample count can be set to
32–2048 or the full file; it is a display preference, not a label constraint.
Individual ACC/EMG channels can be shown on demand. Zoom and channel settings
persist in the browser. Selecting a finished recording no longer skips it.
The underlying label-generation rules and zero-uncertainty gate are unchanged.

Visible sample count and channel-display preferences are stored independently
of the current recording, both in browser storage and in the named session.
Selecting a dot, changing a recording, opening the next round, or restarting
the server does not reset the preference. A short recording displays all its
available samples without changing the requested window for the next file.


### Fullscreen and parallel review
Full screen expands only the review panel; zoom, signals, score and answer
controls remain available. Escape exits fullscreen (or the CSS fallback).
Multiple browsers can resume the same named session. A persistent browser
client ID keeps its cursor, view settings and undo history separate, including
after closing and reopening the browser. Use one review tab per browser
profile (separate devices/profiles have distinct client IDs). Recording
reservations are atomic in SQLite and global across sessions for the current
round; a client can reserve one file. Claims automatically choose an
available unresolved recording; explicit file selection cannot steal a
reservation. Heartbeats renew reservations for 120 seconds. A disconnected
client's reservation expires, while already saved corrections remain.
The server checks reservations before checkpointing or saving an answer.
Undo applies only to the current client's decisions, rejects overlapping
later edits and cannot steal another client's active recording. Legacy
pre-device corrections are retained. The uncertainty count and training
gate are shared by every reviewer; model jobs still run one at a time.
Use the same server URL and named session on both devices; do not expose
an unauthenticated server to the public internet.


### Optional Auto-label TAPs
The file-local button displays how many unresolved dots have **both** the
first teacher score and final self-learning score strictly greater than 0.95
at their displayed marker sample. It resolves their actual unknown runs as
TAP in one atomic batch, never auto-rejects a TAP, never overrides explicit
human corrections, and leaves other files untouched. Missing initial scores
and human-deferred/mixed dots are not eligible. The file stays open for
inspection; automatically accepted green dots have a dashed outline and can
be corrected. Undo reverses the batch if it is the last action on this device.
Auto accepts are ordinary labels, not protected human decisions: they enter
the next teacher's inputs but can become uncertain again. The global gate
counts their effective labels, and the final F1 trainer consumes them.
Scores are not calibrated guarantees of physical correctness, and a score
at the marker does not prove that every row of a long uncertain run is TAP.
No fixed width, AUC criterion, or threshold change to the self-learning
algorithm is introduced.

Left/right arrow keys (and the adjacent Dot buttons) navigate every marker in
chronological order within the current recording, including green/red labels.
They preserve zoom, do not change labels, and stop at the file boundaries.
Next uncertain dot remains a separate action. Shortcuts are ignored while
editing a text field or selecting a dropdown value.

Auto-label NOT TAPs is a separate file-local batch action: it resolves only
unresolved automatic dots whose teacher and final self-learning TAP scores
are both strictly below 0.50. The accepted negative dots remain visible in
red with a dashed outline and can be manually corrected. As with positive
auto-labels, Undo reverses the latest batch and the labels are not protected
human decisions. Both scores are measured at the displayed marker sample;
they are not calibrated probabilities of correctness.

### Final F1 configuration
The final binary trainer reads gesture_constants.py: MAX_MODEL_SIZE_BYTES
102400 (100 KiB), MIN_REALISTIC_SIZE 6144 (6 KiB), N_TRIALS 1300 per
family by default (2600 total for LightGBM and XGBoost). The minimum is a
size-objective floor, not a hard lower export limit. Actual exports and
readiness use the same maximum. The optional LEGACY_N_TRIALS environment
variable still permits smoke tests. The teacher/self-learning budget remains
64 KiB; the historical regression trainer retains its own 14 KiB limit.
The default dashboard shows the active final job's feature/RFE, Optuna trial
and export progress rather than stale learning-round progress. Firmware
integration must verify the new flash budget before deployment.

### Train resolved labels (early-stop shortcut)
After a completed learning round, the same training button can run the
original binary F1 pipeline without requiring every ambiguous dot to be
reviewed. The user explicitly selects this mode by pressing Train resolved
labels. The strict API default still rejects unresolved labels. State -1
is preserved in the snapshot and dropped by the existing RFE sampler and
legacy CSV loader; it never becomes a negative target. Explicit binary
human corrections also use the legacy reviewed-zone mask to avoid row
thinning and receive the existing reviewed-zone weights. The snapshot
report records per-fold known/unknown counts and review revision, before
legacy thinning, plus the dataset builder's usable-row and skipped-file
counts. Validation fold 4 stays binary V10; fold 0 remains reserved.
No new labels are inferred, no review data is overwritten, and the normal
configured Optuna search, export checks and validation remain unchanged.
A model can be trained and device-tested now, then improved after further
review. Incomplete or biased labels may still miss weak taps; coverage
does not establish real-world performance. Both classes must remain
available for every fitting/validation split.

### Score-driven TAP boundary refinement
An established green TAP seeds automatic refinement if human-confirmed,
if both model scores reach 0.50 somewhere in its positive block, or if
either reaches 0.85. The two model peaks need not occur at the same row.
Follow each score lobe through small fluctuations until either model
rebounds by 0.15 from its running trough or both rebound by 0.10. Rewind
to the triggering trough so the rising part of a possible second TAP
remains in the manual queue. Stop at the joint low-score background
(0.05). These are score-domain heuristic thresholds, not time limits.
There is no sample-count or time window. Only contiguous unknown rows
with both scores strictly above 0.95 become TAP. Other associated unknown
rows stay -1 and are gray, excluded from the ordinary review queue and
from training. No existing binary label is changed; human corrections
(including explicit unsure) stop refinement and are never overwritten.
Gray dots remain clickable for optional correction. Automatic buttons
skip gray dots. Counts distinguish total unknown from manual event
uncertainty; training on resolved labels remains available. The same
derived labels are used in the plot, review queue, next learning round
and final training snapshot. Old rounds work immediately with their saved
teacher/final scores; missing evidence disables refinement. No recording
or review history is rewritten. The method is a conservative score-shape
heuristic, not proof of physical event identity; two contacts without a
separate rise in either score may still be ambiguous. Measure the actual
workload reduction and device behavior before claiming an improvement.
