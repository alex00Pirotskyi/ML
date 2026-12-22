# Local muscle activity detection · V8

**Legacy V8 workstation. Hold deployment.** V8 answers whether a local electrode shows recruitment. It has its own experimental [header](reference/LP_ACTIVITY.h), state and API. The selected detector fits easily on the M4F. At its frozen threshold it missed nearly all faint proposals and it still fired three times in historical CONNECTED data. There is no demonstrated minimum detectable contraction, no independently verified false alarm rate and no evidence to switch the button handler to these scores.

## Use the workstation

From the repository root on Linux with a C compiler, Python 3.12 and the original DATA directories available, run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation --host 0.0.0.0 --no-auth
```

Open [Muscle activity → V8](http://127.0.0.1:8765/muscle-activity/v8) on the server, or use its network address. The open server permits changes by anyone with access to that port. Use a private network. For the linked build check install Clang, LLD and binutils. Missing cross tools leave the build unverified.

1. The bundled run is available immediately. **Rebuild labels** inventories both source trees and prepares the review queue. **Rebuild & train V8** also runs the full comparison. A clean build needs several GB of free space. No V7 artifacts are changed.
2. Enter a reviewer ID and choose **Resume my queue**. Use the five bands, the white relative-power trace and neighboring time. Hover for raw codes and dB relative to the visible median. Keep the same ID for an event across electrodes. Mark a separate interval for each electrode. Use **Save & stay** to add more intervals. Change the event ID to add an interval or reuse it to revise your vote. Times are milliseconds from recording start. The four time fields specify earliest possible onset, definite start, definite end and latest possible offset.
3. Choose ACTIVE even for a faint response confined to one channel. Use REST only for credible quiet, ARTIFACT with a cause for non-muscular disturbance, INVALID for unusable data and UNCERTAIN for unresolved evidence. Keep physiological activity during movement positive. Review all three channels throughout quiet periods for whole-band exposure. Each reviewer sees peer votes after submitting a first decision. Low-confidence votes, disagreements and edge ranges are excluded from supervision.
4. **Train V8 from snapshot** freezes a revision. Use the run selector, threshold preview, full report and traces. Pink lines are exported C scores on the audit view. Keep the first review blind by completing the evaluation queue before inspecting model failures. The audit view cannot submit labels.
5. The fallback is [V7](../reference/LP_ACTIVITY.h) at commit `7092847ed6af3b9a20b01f8c3a13bf597e32445c`. Use the [V7 workstation](http://127.0.0.1:8765/muscle-activity/v7) and V7 API to roll back. Never substitute V8 for the intensity function.

## Evidence and decision

All results below use provisional proposals. There were **zero independently reviewed electrode intervals**. Finger contact, instructions, pointer state and cue boundaries do not supply that evidence. The human-only control and reviewed calibration were therefore unavailable. The [plan](PROTOCOL.md) fixes event matching, selection margins and the one focused follow-up.

### Frozen operating point

Each detector uses the lowest feasible integer threshold with at most 0.1 episodes per minute and 1% occupancy during continuous presumed rest on grouped development predictions. All eight had zero alarms at the selected point over only 3.958 minutes. The one-sided Poisson 95% upper limit is 0.757/min even if all those frames were verified quiet. Fold 4 has no CONNECTED exposure.

| Development detector | Threshold | Weak recall, wearer mean | Events hit / 50,429 | Weak recall at 50 | Alarms/min at 50 |
|---|---:|---:|---:|---:|---:|
| Local robust logistic | 88 | 0.68% | 11,438 | 27.56% | 107.13 |
| LightGBM, V7 targets | 86 | 0% | 0 | 9.63% | 11.37 |
| LightGBM, local targets | 85 | 0% | 0 | 35.22% | 105.11 |
| Current local features | 84 | 0% | 0 | 29.36% | 106.87 |
| Add short histories | 85 | 0% | 0 | 31.32% | 121.02 |
| History plus quality masking | 85 | 0% | 0 | 31.41% | 121.02 |
| History plus causal filtering | 85 | 0% | 0 | 32.12% | 115.72 |
| Focused adaptive logistic | 95 | 0.14% | 7,437 | 39.51% | 136.69 |

Tree scores saturated during some presumed-rest excursions. The thresholds that met the budget effectively disabled those trees. The focused round added adaptive level and history inputs to the logistic control. It lost weak and medium recall. No shared correction was added. All four outer splits chose the local logistic model, with inner thresholds 87, 90, 89, 89. The final pooled development operating point gave 88/12,608 weak hits. The wearer mean bootstrap 95% interval was 0.32–1.08%. See [all 101 thresholds per model](reference/curves.json) and [nested results](reference/selection.json). The threshold-50 column is diagnostic only.

### Historical fold 0

This fold had already been inspected in earlier research. It is a benchmark with 12 wearer groups, without a fresh test cohort. The threshold of 88 and weak cutoff of 2.234 local noise units were fixed on development.

| Measure | Observed |
|---|---|
| Weak events | 7/2,518. Wearer mean 0.52%, bootstrap 95% interval 0–1.52%. Eight of ten groups with weak events had zero hits. Only groups 23 and 26 had hits. |
| Peak local rise below 3.5 / 6.25 dB | 0/2,168 and 2/3,909. 97,931 additional ambiguous low-rise electrode frames were withheld. |
| All / one-channel / motion protocols | 1,383/10,061, 34/3,014 and 637/6,533. Motion can include real muscle activity. No independent motion artifact labels. |
| Per-electrode event hits | CH1 1,089/9,237, CH2 938/8,973, CH3 844/9,366 |
| Single frame / under 60 ms / 60–499 ms / longer | 0/350, 4/1,717, 453/6,231, 926/2,113. Single frames are included in the under-60-ms group when applicable. |
| Soft / mid / strong protocol events | 39/468, 51/350 and 30/266. Clean sustained intervals were 7/65, 15/88 and 5/61. These counts refer to proposed bursts within files, not scheduled holds. |
| Presumed rest | 3 episodes / 1.757 min, 1.71/min, 95% upper bound 4.41/min. Active 0.147% of the time, longest 70 ms. |
| Timing relative to proposed edges | Onset P50/P90 112/443 ms among hits. Signed first offset −239/−8.6 ms. 1,168 early clearances, 90 censored, 8,678 missed. Early clearance is a failure. Acquisition window and physical timing are unknown. |
| Stress set | 317/19,378 disconnected frames and 665/19,309 loose frames reached 88. Electrical detachment remains a risk. |

The [report](reference/report.json) includes precision on scored starts only, exposure, censored outcomes, channel breakdowns, participant counts, stress, and the model and data fingerprints. Long runs can fragment into many proposed bursts. A score already above threshold when a new burst begins earns no new match.

### Why the old signals were misleading

* For 408,583 development electrode frames proposed active below 3.5 dB, V7 gave 170,761 zeros and left 30,199 unusable. Below 6.25 dB, 686,916 of 960,476 were valid and below 0.15 on V7. The two teachers estimate different floors. These are disagreements. Independent review is required to count genuine discarded positives.
* In identical medium-protocol raw streams after the first second, 679/76,662 band medians were 39–40 at the V7 base, 751 after filtering, 592 after shared adjustment, 10,527 after applying pair support, and 10,522 after decline. Disabling support yielded 593 final. Soft dropped from 6,062/60,365 to 404. This isolates the processing effect in the pinned header. The field file lacks a header hash and spectra, so the flashed build remains unknown.
* [Pinned V5/V6/V7 diagnostics](reference/legacy.json) show historical final weak wearer recalls of 2.18%, 2.42% and 2.65% with 0, 3 and 3 presumed-rest episodes, respectively. Their development scores come from pretrained intensity headers with differing training histories. They cannot establish an unbiased detection win. The [stage summary](reference/stages.json) uses every eligible frame of the protocol, including time outside holds.
* The fixed 150 Hz V6 simulation on V8 percentages gave 42 early, 26 in-window, 3 late and 31 unobserved releases among 102 mid/strong pointer trials. Drag gave 57, 23, 12 and 51 among 143. It assumes a start and cannot measure missing TAP triggers. V8 confidence scores and V6 intensity thresholds are incompatible for deployment. No replay outcome influenced selection.
* Replaying the original V6 C handler on the separate score-only ZIPs gave 7 early, 9 in-window, 1 late, 1 missed start and 0 unobserved in the stationary set. Motion gave 0 early, 15 in-window, 9 late, 3 missed starts and 0 unobserved. Early means before −300 ms and late means after +400 ms relative to the cue. The wearer confirmed contact for C02, C07, C12 and C15. Release occurred 0.79, 0.34, 7.73 and 0.47 s from their press cues. C02 is timing sensitive. C15 channel 2 median was 83 during the hold and 89 at +400–750 ms. M05 and M14 released +847 and +610 ms after the cue. Score logs cannot separate recruitment, slip, interference or processing history. The stationary mid and soft trial-mean plateau shares were 45.94% and 63.88%.

## Embedded interface

The [export](reference/LP_ACTIVITY.h) uses only the five original unsigned log power codes per channel in `core.emg_psd[0]`. It provides bounded, uncalibrated evidence. Zero on an invalid channel is a placeholder. Check the validity mask. Use the same translation unit for reset and prediction.

```c
#include "LP_ACTIVITY.h"
static lp_activity_v8_state activity;

void reset_activity(void) { lp_activity_v8_clear(&activity); }

uint8_t fresh_spectrum(const t_core *core, float scores[3]) {
    return lp_activity_v8_update(&activity, core, 1, scores);
}
```

Call once per confirmed fresh spectrum before subtracting the mean. Bit 0 is CH1. Clear on refit, reconnect, a skipped counter, a backward timestamp or a gap over 60 ms. Stay relaxed for 46 valid fresh spectra. Clipping or insufficient power resets that electrode. Without counters use the single-stream wrappers `lp_activity_v8_reset()` and `lp_activity_v8_predict(core, scores)`. Duplicate triplets return cached data. Do not count them twice for decisions. Convert valid values with `(int)(100.f * score)`. Use C99, float32 and `-ffp-contract=off` without fast math.

The full linked standalone activity path used **1,908 bytes flash**, 2,412 bytes static RAM and a 288-byte compiler stack bound under Clang 19.1.7, Thumb Cortex-M4F hard float, `-Os`, no unresolved symbols. This includes preprocessing, startup, state updates, reset and scoring, with the repository core layout and firmware stand-ins. Existing spectrum acquisition and downstream gesture logic are outside this path. No production firmware link, physical stack watermark or device execution time was available. Host timings in the report include the harness. Independent NumPy baseline, causal feature replay and standalone C matched exactly on 304,090 historical spectra, including integer truncation and events. Repeating rows threefold in counter-free mode preserved scores. Equal fresh spectra without a counter are indistinguishable from repeats.

## Reproduce and inspect

The run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, LightGBM 4.7.0, seed 8041. The worker uses one OpenMP and BLAS thread per fit. Fixed model capacities and feature lists are in [models.py](models.py). Use a fresh state directory for an unreviewed reproduction.

```bash
python -m pytest -q event_workstation/tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
state=$(mktemp -d)
python -m event_workstation.activity_v8.pipeline "$state" run
snapshot=$(find "$state/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)
sha256sum "$state"/runs/*/LP_ACTIVITY.h
git show 06ef46f184642b2d2c71957448d0e4c7abd48e09:event_workstation/reference/LP_ACTIVITY.h > "$state/v5.h"
git show e54a7ce01df238c78e8f597f80a1c6110bdfc19c:event_workstation/reference/LP_ACTIVITY.h > "$state/v6.h"
python -m event_workstation.activity_v8.legacy "$snapshot" "$state/stages" "$state/v5.h" "$state/v6.h" event_workstation/reference/LP_ACTIVITY.h
```

The V8 header SHA-256 is `d33d816159cbb614f2055ef7d2822d4638e3d90e840054bab092c913e88d6e4a`. Stage arrays are indexed by manifest offsets, then channel and stage in the order defined by `legacy.STAGES`. The two optional private score logs and the original C release handler stay outside the repository. With those inputs in the current directory, reproduce the downstream field comparison using the pinned harness.

```bash
git fetch origin lp-v6-field-replay
bench=$(mktemp -d)
mkdir "$bench/lp_bench"
git show 0b04f964d1c94f8a3630698a96c0f7a87a07acd4:event_workstation/lp_bench/events.py > "$bench/lp_bench/events.py"
git show 0b04f964d1c94f8a3630698a96c0f7a87a07acd4:event_workstation/lp_bench/replay.c > "$bench/lp_bench/replay.c"
PYTHONPATH="$bench" python -m event_workstation.activity_v8.field pressure_release_v6.h ModelTest_longPress_al_4_hpbaha2esl.zip Mudra_longPress_hpajvmkwe1.zip
```

### Data and labeling

* Snapshot `3a10f496a1594d1f9cf4e2ab9ec82cb892b462dfb1f124cc9648380bfc114e8a` contains 3,193 unique recordings from 5,491 files, 2,298 exact copies removed. Segment screening compares 12 varying spectra after dropping two low bits at sampled anchors. It can miss shorter or shifted near-duplicates. The local manifest lists all exclusions, aliases, hands, sessions, folds, gaps, channel minutes and source hashes. The published report includes per-fold hashes and counts, feature order, proposal and review digests. The raw files and reviewer identities stay local.
* Participant groups use the existing contact-study alias rule. All hands for each alias remain together. Identity collisions or aliases outside that rule cannot be resolved from the recordings. No additional untouched participants were established. The known faulty band address is blocked where visible. Device IDs were absent in these recordings, so source hardware cannot be verified. BAND, TABLE, LOOSE and DISCONNECTED stay separate, with 76,122 frames across 135 files.
* The native clock contains 6,811,345 rows and 1,880,840 inferred fresh spectra, about 46.05/s, with 12,717 discontinuities and about 664.69 usable minutes. No actual spectrum counters were present. The estimator compares the full 3 × 5 code array. Reported timings use logged timestamps with a typical one-frame resolution near 22 ms and unknown additional acquisition and transport delay.
* The automatic teacher uses stable low-power windows in the same recording, replaced by reviewed quiet for an electrode when available. It compares band medians, scaled median absolute deviation with a 0.8 dB floor, cross-band coherence and three-frame persistence against quiet excursions. It can confuse sustained activity with rest or electrical noise with recruitment. The V7 fixed mapping is an ablation only. No candidate predictions become targets.
* The 512 preselected clips include all 117 CONNECTED channel traces and random, weak, borderline, isolated, fading, clear, moving, quality, invalid and disagreement cases. The worker stores the original proposals, append-only revisions and per-run review copy. The reviewed-only control needs both classes across at least two development wearers. Selection switches to reviewed events once every development fold has active examples and whole-band rest. Review coverage can still be inadequate. The experiment does not auto-promote a model.
* Development fits sample up to three observations per local target run and 96 per recording, reweight wearers and classes within each training split, and evaluate on full-resolution streams. Fold 0 and stress data never participate in fitting. Two fresh consecutive confirmations within 60 ms mark either edge at the second frame. Invalid scores or gaps censor active episodes. The band uses the maximum valid score. Only a new confirmed onset inside a proposed event or its reviewed uncertainty range earns a hit. Overlapping active intervals form one band event. Missed valid events remain in the denominator. Rest-only replay also counts sustained carry-in. A threshold of 101 means disabled.

### Smallest useful next comparison

First, have two reviewers independently label the existing weak and single-electrode clips and verify the three CONNECTED alarm traces. This can establish whether those particular excursions are recruitment, artifact or unresolved. Keep disputed intervals uncertain. For a new comparison freeze the model before opening any new sessions.

Collect at least 30 uninterrupted minutes of independently verified relaxed exposure in aggregate across new wearers, both hands, refits and known working bands. Zero alarms over 30 minutes only just bounds the Poisson rate at 0.1/min with 95% one-sided confidence. More exposure is needed with any alarms or clustered errors. In each session interleave faint local recruitment and verified quiet, medium and strong sustained activity, post-release relaxation, isolated electrode recruitment, active wrist motion, passive band displacement and a controlled disconnect. Include short bursts and long holds up to 60 s. Repeat each motion with contact held, contact released during continued movement, and fingers apart.

Record synchronized raw EMG, original spectra, spectrum counter and acquisition window, monotonic timestamps, independent electrode-local activity reference, motion, contact, fit/session/device IDs, header hash and scores. Record TAP, actual button transitions and handler reasons for downstream replay only. Blind two reviewers to predictions and record onset/offset ranges. Measure on-device cycles and stack high-water mark in the release build. Until that comparison, no physiological sensitivity, false alarm, latency or hold guarantee is supported.
