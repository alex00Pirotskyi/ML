# TAP regression and human review

## Run alongside the existing workstation

From the original ML checkout on Linux, use a separate worktree and virtual
environment. Run the worktree command once. Existing branches, virtual
environments and review databases can stay in place.

```bash
git fetch origin tap-regression-review-lab
git worktree add -b tap-regression-review-lab ../ML-tap-review origin/tap-regression-review-lab
cd ../ML-tap-review
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation --tap-only
```

Open <http://127.0.0.1:8768/>. For a remote machine, forward the port
from your laptop with `ssh -N -L 8768:127.0.0.1:8768 user@SERVER` and
open the same address. Paste the access token from the workstation log.
For direct LAN access use `--host 0.0.0.0` on a restricted network.
The `--no-auth` option allows anyone who can reach the port to read data,
change reviews and launch training.

The default TAP-only state is `event_workstation/tap_state/`. Restart with
the same command and use **Resume** to continue. Use a unique session name
to start from scratch. Each session has its own review log. One state has
one current score run and training job. After switching to a different
session, regenerate its scores if prompted. For simultaneous experiments
use different `--state` directories and ports. The full workstation still
offers this page at `/tap-score-v2` using its own state.

## Review a batch

1. Create a session and press **Generate TAP scores**. The first run checks
   DATA_TAP hashes and electrode quality and builds a reusable feature cache.
   No previous scan, V10 training run or manual labels are required.
2. In **Priority review**, inspect the white cursor in the ACC and EMG traces.
   Check the neighboring peaks for a second contact. A swipe can contain
   several real taps. Confirm each press separately. Reject a movement
   artifact only when the selected peak is clearly unrelated to a contact.
3. Try a batch of 25 decisions across TAP and SWIPE, then **Learn from
   reviews**. The next round fits fresh regressors with your corrections
   and reranks the remaining events. The batch size is a suggestion.
   **Blind audit** hides predictions while you check high agreements and
   sampled low-score windows. These answers enter subsequent training.
4. Use **Revisit unsure** to resolve ambiguous peaks later. **Browse files**
   lets you search recordings and add a missing peak anywhere after warmup.
5. **Extract features → RFE → Train** refreshes stale scores first. The
   minimum for a smoke run is one confirmed contact in each source and
   locked negative data. For an actual model, check multiple recordings per
   gesture, including soft, double, fast and motion taps. Watch the counts
   of rejected V10 events and contacts outside the seed labels. Keep
   reviewing while blind checks find missed taps or motion artifacts.

| Action | Result |
| --- | --- |
| 1 · TAP | Confirm the marked sample. Give it a target of 1.0 and a short continuous profile. |
| 2 · NOT TAP | Reject the corresponding seed or local hypothesis. Keep nearby contacts intact. |
| 3 · Unsure | Exclude the disputed event from the loss until resolved. |
| Enter · Skip | Leave supervision unchanged and advance. |
| Z · Undo | Reverse the last saved choice, including a second review. |
| Click or ← / → | Place the exact anchor or move it one sample. |
| F | Toggle full-screen review. |

The detailed chart overlays V10, the causal regressor, the offline context
regressor and the corrected tight target. A gap in the target marks excluded
rows. Each signal lane rescales to the visible window. Use the sample count
to zoom. The first 1,100 ms supply feature history and cannot be labeled.

## What learns from the decisions

- V10 supplies event identities and floating-point Gaussian confidence.
  TAP, SWIPE and TapOnMotion can contain contacts. FINGER (including fist),
  WRIST (including tap-on-hand), ARM, BAND and NOTHING remain fixed negatives.
  A positive file with no seeds supplies only explicitly resolved regions.
- Each development file receives scores from two LightGBM regressors fitted
  on the other two development folds. One uses the firmware feature family
  with placement augmentation. The second uses relative ACC/EMG morphology
  before and after a sample. Future rows are confined to offline labeling.
  Neither regressor uses a binary state column as a training target.
- The queue rotates recordings, gestures and TAP/SWIPE sources. It includes
  weak seeds, disagreement between the two regressors, unseeded peaks,
  measured impacts near unmatched pointer presses and salient impacts
  independent of pointer timing. A pointer edge alone cannot create a target.
  Unsupported hypotheses are masked locally. A high score alone never creates
  a new positive label.
- The review log records the sample, source score run, decision, mode and
  both model scores at review time. Undo and resolution preserve history.
  Older reviews remain usable. Generate scores once after upgrading.
- Training compares the original tight profile, a cadence-adjusted plateau
  and an aligned variant. The latter can move an automatic center up to two
  observed rows within the same seed when both views support the change.
  It adds one plateau row for tolerance to sampling jitter. All generated
  profiles use at most nine rows, stop at gaps and preserve human centers.
- RFE screens ACC, relative EMG differences and ratios, and cload_lite
  candidates. It retains explicit supervised anchor rows in the sample,
  evaluates weighted regression RMSE/MAE on development folds 1–3 and caps
  selection, fitting and C export at 250 inputs. The final models use
  causal inputs only. The RFE errors guide selection within development data.
- Optuna tunes XGBoost and LightGBM regressors within 14 KiB of static model
  data. The trial count is total across families. Training rejects models
  with no matched taps in either nominal or placement-stress replay.
  Models passing all negative-gesture caps rank first. Within each group,
  selection maximizes the worse of the two cost-weighted event F1 scores.
  An activation on a locked negative counts as ten extra clicks in this
  selection score. The displayed event F1 and precision count each extra
  click once. This cost is a selection preference, independent of the
  firmware trigger and the false-activation limits.

## Interpret the result

Fold 4 is opened for validation and model selection after feature selection.
Fold 0 stays reserved. The fixed file split keeps recordings and their
augmented copies together. Metrics use one-to-one matching against weak
pointer, rhythm and impact references. They do not establish physical
ground truth. Blind review is also development feedback.

The replay proxy uses two to four observed rows depending on BLE cadence.
The firmware rule remains four inference runs with FIRE 17/20, SECOND 14/20
and REARM 10/20. Reports separate strict four-row availability from success
and show subtype recall, both presses of double taps, placement results and
false activations per observed minute. The default cap is one per minute
per protected subtype. Missing critical subtypes or less than 80% observed
coverage can fail the check even with zero false clicks. Inspect
`winner.protection` in `report.json` to distinguish these cases.

The model bundle in `students/<run>/models.zip` contains the selected models,
review snapshot, feature schema, RFE history, target counts, trial reports
and validated `TAP_EVENT.h`. Failed development checks remain visible on
experimental exports. A Python/C parity check does not verify run timing,
memory or behavior on the band. Use independent physical taps and device
replay before deployment. The workstation never installs firmware.
