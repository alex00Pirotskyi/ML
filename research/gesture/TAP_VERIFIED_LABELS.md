# TAP labels and back test for the device (2026-12-01, tightened 12-02)

**Question.** The golden model (11-30) clicked on fists on the device: they scored 1.00, like taps. What is the best
possible way to label and train? Ideas on the table: teach the real taps the labels still miss, a bit wider tap
windows, verify the labels (rhythm, a teacher, self-learning), pick models by a score that does not depend on a
threshold, and let the back test find how to use the model. Then (12-02): "a little bit more tight - we should be
more confident about the taps we are labeling".

**Answer.**

- **Why golden failed.** It took away the model's examples of "looks like a tap but is not". It left out the
  jolts with the tap signature under no press, and the rows right around each tap. Without them the model learned to
  hold 1.00 on anything tap-shaped. On held-out recordings, 20.6% of the tap-like movement (below) gets a score held at
  1.00, against 2.1% with the 11-29 labels: the fists on the device. The back test could not see it. Its no-tap
  recordings are scripted movements at 60 bpm, which never look like a tap, so golden won there (+2.4 points of taps
  at 1 false click per minute).
- **Few taps are missing from the labels.** The rhythm step already recovers 929 taps the pointer missed in the TAP
  recordings. A tap-like jolt under no press on an empty beat is rare (38 in all 1,339 TAP recordings); most of them
  (399) are off the beat, and 72% of those come before the recording's first press. The real gap is the 1,434
  pressed taps whose jolt fails the contact gate (weak presses): the 11-29 labels teach them as "not a tap".
- **Verification by two votes, not by a teacher alone.** The tap teacher calls 98% of the pressed taps taps, but
  also 61% of the off-beat tap-like jolts: it learned "tap-shaped = tap" from the same data, the blind spot that
  failed on the device. Self-learning would teach those as taps, golden's mistake made stronger. A jolt counts as a
  tap the pointer missed only when the beat and the teacher agree (`verify`). That adds 25 taps to ~13,600: too few
  to change a model (+0.0 points of taps at 1 false click/min, fold 0).
- **The labels now: `tight`** (12-02, make train's default). Only taps two votes back: the pointer or the beat says
  when, the tap teacher says it looks like a tap. A press or rhythm tap the teacher does not back is left out, neither
  "tap" nor "not a tap": ~6% of the taps `pressed` teaches (4 in 10 weak presses, 1 in 6 second taps inside one
  press, 3 in 100 presses with a crisp contact). And a shorter taught block (0.3 decades, 40 ms after the peak, not
  0.4 / 50). On the 5 held-out folds: as many taps as the 11-29 labels at the same false-tap rate (+0.1), +1.3 points
  where 10% of the tap-like movement clicks (25 / 11 settings), and no more of it held at 1.00 (2.0% vs 2.1%). The
  section below has the census.
- **`confident`** is `tight` with the usual taught block: +0.6 points of taps, +1.6 where 10% of the tap-like
  movement clicks, but 4.2% of it held at 1.00. **`pressed`** (12-01) teaches every press the signal backs, with no
  teacher: +0.4, +0.9, 3.9%.
- **A wider tap window (`pressed_wide`) is opt-in.** +1.6 points of taps at 1 false click per minute, the same as the
  11-29 labels where tap-like clicks match; but 6.0% of the tap-like movement is held at 1.00, three times the 11-29
  labels: a small dose of golden's failure.
- **The back test counts what failed on the device** (`backtest_tap_f1.py`):
  - **Tap-like movement** is scored: jolts with the tap signature under no press, off the beat, in the TAP
    recordings that follow their metronome. The share of them that gets a click is added to the false rate in U
    (`LIKEW=2`). With it, golden no longer looks better: even at FIRE 1.00 it still clicks on 21% of the tap-like
    movement (the 11-29 labels: 2%), and 30 of its 40 settings cannot get under 10% at any FIRE.
  - **The hold lasts as long as on the device** (`HOLD=device`). A recording lost ~20% of its rows over BLE (median
    174 of ~215-225 rows a second; the EMG frames survive, 46.4 a second either way), so 4 recorded rows lasted
    longer than the device's 4 runs, and the paper's hold was stricter: +20-40% false clicks on the device.
- **A score with no threshold.** Row AUC cannot tell golden from the 11-29 labels (0.984 vs 0.986). What separates
  them is events: the highest score a model holds for the hold on every tap, scripted movement and tap-like movement
  (table, last column). The back test already compares each model at its own best FIRE, so it picks by that
  trade-off; the trainer's Optuna objective stays F1 at 0.85 (`OBJECTIVE=brier` remains for an A/B:
  TAP_BRIER_BUDGET.md found the objective hardly matters once the back test picks).
- **What only data can fix.** The whole data set has 14 minutes of fists, all scripted at 60 bpm, and not one
  free-form recording. The tap-like proxy has ~80 events per held-out fold. Recordings of the movements that fool
  the model (fists the way you make them, finger moves, knocks), labelled by how they were made, are the next step.
  The review page (below) checks the one assumption all this rests on.

## What each label rule does (held-out folds)

Stand-in models: the trainer's 8 XGBoost settings, each refit on half of the other folds' recordings with make
train's mix and class weight; each fold held out in turn (folds by file, never by person). The tap rule held as long
as on the device. Change against the 11-29 labels on the same folds and settings, in points of taps (of tap-like
movement clicked, at the back test's pick: more is worse); in brackets better / worse settings. Last column: the
share of the tap-like movement whose score is held at 1.00, where no FIRE can stop it.

| Labels | Folds | Taps at 1 false click/min of the movement recordings | at 2/min | Back test's own pick: taps / tap-like clicked | Taps where 10% of the tap-like movement clicks | where 20% | Tap-like movement held at 1.00 |
|---|---|---|---|---|---|---|---|
| `golden` (11-30) | 5 | +2.4 (34/6) | +2.1 (34/6) | +3.7 / +2.7 | -0.6 (3/7, 10 of 40 settings get there) | -0.8 (9/14, 23 of 40 settings get there) | 20.6% (11-29: 2.1%) |
| **`tight`** (make train) | 5 | +0.1 (19/21) | +0.1 (18/22) | +0.2 / +0.3 | +1.3 (25/11) | +0.4 (25/15) | 2.0% (11-29: 2.1%) |
| `confident` | 5 | +0.6 (25/15) | +0.5 (26/14) | +0.7 / +0.0 | +1.6 (25/10) | +1.1 (24/14) | 4.2% (11-29: 2.1%) |
| `pressed` | 5 | +0.4 (23/17) | +0.7 (27/13) | +1.4 / +1.0 | +0.9 (23/12) | +0.9 (24/14) | 3.9% (11-29: 2.1%) |
| `pressed` + the rows around each tap left out | 5 | +1.7 (30/10) | +1.8 (36/4) | +3.3 / +1.8 | +0.8 (7/9, 16 of 40 settings get there) | -0.0 (15/15) | 12.8% (11-29: 2.1%) |
| `pressed_wide` | 5 | +1.6 (28/12) | +1.3 (31/9) | +2.3 / +0.5 | -0.3 (16/15) | -0.2 (19/17) | 6.0% (11-29: 2.1%) |

![taps against false clicks on scripted movement and on tap-like movement](figures/tap_verified_labels.png)

- **Scripted movement (left):** the recipes are within ~2 points; golden is on top, which is why it looked good.
- **Tap-like movement (right):** each line starts where the fewest tap-like clicks any FIRE gives (in 3 of 4
  settings). Golden's starts at ~29%: below that no FIRE gets it, because its scores on tap-like movement sit at 1.00,
  as on the device (median over its 40 settings: 18.8%; the 11-29 labels: 0%). `tight` and `pressed` get down to
  ~5% like the 11-29 labels (`pressed_wide`: ~9%).
- Leaving out only the rows around each tap (`pressed` + rows left out: golden without the tap-like jolts left out)
  already holds 12.8% of the tap-like movement at 1.00: both of golden's changes fed it.
- Training weights on the tap-like rows (x3, like tap on hand and fist) changed nothing (fold 0: −0.7 points at 1
  false click/min, 4 / 4): there are too few of them (3,114 rows of 1.5 million).

## Tighter: only taps two votes back (`tight`, 12-02)

Every taught tap of the TAP and SWIPE recordings and whether the tap teacher backs it (its highest score within
±60 ms, at its level of 1 false event per minute of the movement recordings; at 0.5 per minute in brackets):

| Taught tap | TAP | Teacher backs | SWIPE | Teacher backs |
|---|---|---|---|---|
| A press with a crisp contact | 13,630 | 97.1% (95.1%) | 8,185 | 96.7% (95.0%) |
| A weak press (its jolt fails the contact gate) | 1,434 | 62.6% (57.3%) | 905 | 59.0% (53.0%) |
| A tap the rhythm recovered (no press) | 929 | 93.6% (92.0%) | 308 | 94.2% (90.9%) |
| The second tap inside one press (doubles, 240 bpm) | 678 | 83.0% (77.6%) | – | – |
| A tap the beat and the teacher found (verify) | 25 | 100% | 13 | 100% |

`confident` / `tight` teach only the backed ones; the rest are left out (−100..+150 ms around the jolt). The
training half of fold 0: 8,988 taps instead of 9,579, 538 left out. The weak presses are the doubtful group: the
teacher backs only 6 in 10. Left out rather than "not a tap" (the 11-29 labels) or "tap" (`pressed`): a press
happened, the signal is not sure it was a tap.

The shorter taught block is the other half of "tight": the rows taught as a tap stop closer to the peak. With it the
share of tap-like movement held at 1.00 drops from 4.2% (`confident`) to 2.0%, the 11-29 labels' level, for about
half a point of taps.

## The census: where the taps the labels miss are

All 1,339 TAP recordings, preset legacy (`claude_labeling/tap_signal.py`, `J.beat`):

| | Count | Taught by the 11-29 labels as |
|---|---|---|
| Pressed taps (a crisp contact under a press) | 13,630 | tap |
| Taps the pointer missed, recovered by the rhythm (strict jolt on an empty beat) | 929 | tap |
| Weak presses (a press, its jolt fails the contact gate) | 1,434 | not a tap (`pressed`: tap) |
| Tap-like jolt under no press on an empty beat (recordings that follow their metronome) | 38 | not a tap (`verify`: tap if the teacher agrees: 25) |
| ... off the beat | 399 | not a tap (kept) |
| ... next to a tap already there | 10 | not a tap |

Tap-like = the contact gate and EMG ch1 ≥ 2 dB above rest. 72% of the off-beat ones come before the recording's
first press, the rest in gaps between presses (median 1.1 s to the next press).

## The teacher's vote against the beat

The labeller's tap teacher (`claude_labeling/label_gestures.py`: LightGBM on ACC, EMG and WL from 240 ms before to
250 ms after; each recording scored by the file fold that never saw it), at its level of 1 false event per minute,
on the 1,111 tap-like jolts under no press of the single-tap recordings (a wider count than the census: presses
±150 ms not excluded):

| | Jolts | Teacher says tap |
|---|---|---|
| Pressed taps (reference, up to 20 per recording) | 4,048 | 97.7% |
| On an empty beat | 249 | 76.3% |
| Off the beat | 818 | 60.5% |
| Next to a tap | 44 | 38.6% |

## The back test (`backtest_tap_f1.py`)

- `HOLD=device` (default): a recording's hold is round(4 × its rows a second / 225) rows, 1 to 4. `HOLD=rows`: 4
  rows, as before. The firmware keeps `TG_CONFIRM_RUNS 4`.
- `LIKEW=2` (default): U = taps (%) − 2 × (the mean false rate of the movement kinds, fist / finger / tap on hand
  counted twice + 2/10 × 60 × the share of the tap-like movement clicked). Added, not averaged in, so fist, finger and
  tap on hand keep their weight. Its FIRE choice barely moves (tap-like clicks change slowly with FIRE); it mostly
  separates models. `LIKEW=0`: reported, not counted.
- `backtest.md` has a "Tap-like clicked" column for every model and FIRE.

## The review page

[Tap label review](https://claude.ai/artifact/4XnfJFf4eWaFjPRkY9LqjE) (private to its owner): 100 moments in random
order, blind: 40 off-beat tap-like jolts, 20 on an empty beat, 20 weak presses, 20 pressed taps. For each: the
strongest ACC axis over ±3 s with the presses and beats, ACC and EMG over −500..+700 ms. Tap / not a tap / can't
tell, then the labeller's answer and how often it agrees. The moments are drawn (seed 7) from the labeller's events
(preset legacy) in all 1,339 TAP recordings.

## Reproduce

```
S="python research/gesture/tap_verified_study.py"; W="--work /tmp/tap_verified_f0 --nw /tmp/nw_fold0"
$S rows  --labels presstap $W                           # presstap is the study's name for pressed
$S train --labels presstap --weights handfist_edge $W   # make train's weights and class balance (x0.2256)
$S eval  --labels presstap --weights handfist_edge $W   # -> curves_v.csv, events_v.csv
$S eval  --labels legacy --weights handfist_edge $W     # (after rows / train --labels legacy)
$S report $W
```

The held-out rows and the 8 settings (`--nw`) come from `research/gesture/tap_negweight_study.py` (`prepare`) for
fold 0 and from `research/gesture/tap_golden_study.py cache --test-fold K` for the others; the same steps with
`--test-fold K` and that folder. Study names: `presstap` = `pressed`, `presstap_wide` = `pressed_wide`,
`presstap_verify` = `verified`, `presstap_edge` = golden without the tap-like jolts left out.

## Limits

- **Stand-ins, not the device model.** They are trained on half the recordings; the absolute numbers are lower than
  make train's. Compare recipes, not levels.
- **The tap-like movement is a proxy.** That an off-beat tap-like jolt under no press is not a tap is an assumption
  (the review page measures it). It is the closest thing to the device's fists in the recordings, ~80 per fold.
- **Only the device decides.** Same tap_gestures.h, same live test (fists, finger moves, taps): the 11-29 model
  against the new one.
