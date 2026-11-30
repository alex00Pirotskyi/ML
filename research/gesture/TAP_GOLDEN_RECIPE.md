# TAP: the final recipe (2026-11-30)

The labels, the training weights, the tap rule and the back test of `make train` were tested again on held-out
recordings. A choice stays only if it wins there. That includes the choices we liked: one we wanted gone stays, one
we liked goes.

The judge is the back test (`backtest_tap_f1.py`): the pointer presses are the truth, so a label choice cannot grade
itself. Results are read at the same false-tap rate, so a recipe cannot win just by firing more often.

![taps against false taps, before and after](figures/tap_golden_recipe.png)

## What changed in `make train`

| Setting | Before (11-29) | Now | Why (held-out recordings, same false-tap rate) |
|---|---|---|---|
| `LABELS` | `legacy` | **`golden`** | No real tap is taught as "not a tap" any more. With weights 1: +6.6 points of taps at 2 false taps/min (7 of 8 settings better) |
| `HANDW` / `FISTW` | 3 / 3 | 3 / 3 (kept) | Still needed with the new labels: +2.1 points of taps; tap on hand −2.7/min at the back test's pick (fold 1: −3.0) |
| `NEGW` | 0.5 (edge) | **1** | No gain on top of the new labels (−0.2 points, 4 better / 4 worse): the labels now do its job |
| `FINGERW` | 1 | 1 (kept) | 2: finger false taps −0.4/min, but fist +0.3/min and taps −0.2 |
| `CONFIRM` | 13 ms | 13 ms (kept) | 17 ms: no gain at the same false-tap rate, −1.5 points of taps where the back test picks |
| Back test FIRE | 0.60–0.95 | **0.60–1.00** | Models trained on the new labels give taps higher scores |
| 2nd tap threshold, gap | FIRE − 0.15, 150 ms | kept | Every change lost double taps (below) |

**Before vs after.** Today's `make train` against the final recipe. Same 8 trainer settings, retrained on the same
recordings. Mean of the settings; in brackets, how many settings got better / worse:

| | Before | After | Change |
|---|---|---|---|
| Taps at 1 false tap/min | 63.8% | 68.4% | **+4.6** (8 / 0) |
| Taps at 2 false taps/min | 71.8% | 75.9% | **+4.1** (8 / 0) |
| Back test's own pick (rule `u`): score U | 70.1 | 74.5 | **+4.4** (8 / 0) |
| ... its taps | 75.6% | 80.3% | +4.7 (8 / 0) |
| ... its false taps/min (weighted) | 2.7 | 2.9 | +0.2 |

The class weight was set to the balance of `make train`'s rows (×0.23 of what the trainer tuned). Read with the
class weight as tuned (×1), the gain is smaller but on the same side: +2.8 points at 2 false taps/min (8 / 0), +6.2
at 1/min (6 / 0, two settings do not get down to 1/min), U +1.7 at the back test's pick (8 / 0).

Per tap kind, at 2 false taps/min: soft +6.5, slow pinch +4.5, 240 bpm +3.9, normal +3.6, double taps +3.5 points.

Fold 0 is where the variants were chosen, which flatters them a little. On fold 1, held out in a second run and used
for nothing else, the gain is smaller but on the same side: +1.4 points of taps at 1 and at 2 false taps/min (6 and
7 of 8 settings better), U +2.1 at the back test's pick (section 5).

## 1. Labels: real taps were taught as "not a tap"

You saw it in the labels zip, and it is real. The old labels (`legacy`) taught 8.4% of all pointer presses as "not
a tap". These are presses whose jolt is too weak for the contact check, or presses with no jolt at all. The
recordings: all 23,082 presses of the 2,142 TAP / SWIPE recordings.

| Kind | Presses | `legacy`: taught "not a tap" | `golden`: taught "not a tap" | `golden`: tap / left out |
|---|---|---|---|---|
| slow pinch | 765 | **26.7%** | 0 | 75.4% / 24.6% |
| soft | 2,551 | 11.4% | 0 | 97.8% / 2.2% |
| swipe | 8,859 | 9.5% | 0 | 97.9% / 2.1% |
| tap on motion | 1,097 | 9.3% | 0 | 97.4% / 2.6% |
| 240 bpm | 1,348 | 8.0% | 0 | 97.3% / 2.7% |
| mid | 2,768 | 6.6% | 0 | 95.8% / 4.2% |
| double | 2,136 | 5.2% | 0 | 98.7% / 1.3% |
| strong | 2,491 | 2.8% | 0 | 99.8% / 0.2% |
| all | 23,082 | **8.4%** (1,944) | **0** | 97.2% / 2.8% |

Of the 1,944 presses, 1,798 are now taps and 146 are left out (the press has no jolt at all). "Left out" also
covers the 46 recordings left out whole, in both: their pointer and signal disagree (mostly slow pinches and
swipes).

The `golden` labels (`claude_labeling/tap_signal.py`, preset `golden`) are `legacy` plus four rules:
1. **Weak press = tap.** A press whose jolt fails the contact check is still a tap: the top of its jolt is taught,
   as for any tap. The jolt sits where a contact sits: median 27 ms after the pointer goes down (clear contacts:
   22 ms), not at the release.
2. **No jolt = left out.** A press with no jolt at all: from 100 ms before the press to 150 ms after it, nothing is
   taught. The signal cannot say where, or whether, the hand tapped.
3. **Tap signature, no press = left out.** A jolt that passes the contact check and has the muscle burst (EMG ch1
   ≥ 2 dB) but no press: maybe a tap the pointer missed. −100 to +150 ms are left out.
4. **Edges left out.** The rows just around each taught tap: 60 ms before it and 120 ms after it. Where a tap
   starts and ends is not sharp; taught as "not a tap", these rows fought the tap taught next to them.

Each step, measured (weights 1, against `legacy` with weights 1; points of taps at 2 false taps/min; score U at the
back test's own pick):

| Labels | 2 false taps/min | Back test's pick: U |
|---|---|---|
| weak presses left out | −0.1 (3 / 5) | +0.2 |
| weak presses = taps | +1.1 (6 / 2) | +1.3 |
| + tap signature without press left out | +2.6 (7 / 1) | +1.2 |
| + edges left out, 30 ms before / 60 ms after | +4.7 (7 / 1) | +3.4 (8 / 0) |
| **+ edges 60 / 120 ms (`golden`)** | **+6.6 (7 / 1)** | **+4.5 (8 / 0)** |
| + edges 100 / 200 ms | +6.7 (7 / 1) | +4.8 (8 / 0), but more extra clicks (+0.4 points) |
| `golden` + the 46 broken recordings labelled (weak presses count as agreement) | +5.9 (7 / 1) | +4.4 |
| a longer taught block (0.8 decades, up to 80 ms after the peak) | +3.5 (6 / 2) | +3.0 |

Kept: 60 / 120 ms (100 / 200 gives no more taps, only more extra clicks). Not kept: labelling the broken recordings
(worse) and a longer taught block (worse).

## 2. Training weights on the new labels

Against `golden` with weights 1 (class weight ×1; points of taps at 2 false taps/min, at 1 false tap/min (5
settings reach it), and the back test's pick):

| Weights | 2 /min | 1 /min | Pick: U | Pick: tap on hand / fist false taps per min, notes |
|---|---|---|---|---|
| tap on hand + fist ×2 | +0.5 (5 / 3) | +0.6 | +0.7 | −2.4 / −1.4 |
| **tap on hand + fist ×3 (kept)** | **+2.1 (6 / 2)** | **+5.2** | +0.7 | −2.7 / −0.9 |
| tap on hand + fist ×5 | +2.9 (6 / 2) | +5.5 | +1.0 | −3.2 / −2.0; double taps 2.6 points fewer than ×3 |
| ×3 + not-a-tap rows near a tap ×0.5 (11-29's `NEGW`) | +2.0 (6 / 2) | +5.1 | +1.0 | −2.7 / −1.4 |
| ×3 + finger ×2 | +1.9 (5 / 3) | +3.9 | +0.4 | −1.9 / −0.7 |
| ×3 + not-a-tap rows at the release ×3 | +1.9 (5 / 3) | +4.3 | +0.4 | extra clicks −0.4 points; 240 bpm −1.5 points |

With the class weight ×0.23, tap on hand + fist ×3 gives +1.4 (6 / 2) at 2/min, +2.6 (7 / 1) at 1/min and U +1.2
(7 / 1) at the back test's pick.

- **Tap on hand / fist ×3 stays.** You thought the new state machine made it unneeded. On the held-out recordings it
  still pays: more taps at the same false-tap rate and 2.7 fewer tap-on-hand false taps per minute where the back
  test picks. ×2 loses most of the gain; ×5 adds nothing sure and costs double taps.
- **The 0.5 weight goes.** It made the rise and the tail of a tap count less as "not a tap". The `golden` labels
  leave those rows out, so the weight has nothing left to do: −0.2 points at 2/min against ×3 alone, ±0.3
  elsewhere, which is noise.
- Finger ×2 and the release weight trade one problem for another; no net gain.

## 3. The tap rule (state machine) and the back test

The tap rule on the device (13 ms held, the 2nd tap of a double at FIRE − 0.15, 150 ms minimum gap) against
changes, replayed with the `golden` models (×3 weights, class weight ×1; at 2 false taps/min unless noted):

| Change | Taps | Double taps | Extra click after a single tap | Verdict |
|---|---|---|---|---|
| held 17 ms (5 runs) | +0.3; −1.5 at the back test's pick | −0.2 | −0.2 | no gain, more delay: keep 13 |
| 2nd tap at FIRE − 0.10 | +0.4 | −1.7 (240 bpm −1.7) | −0.4 | no |
| 2nd tap at FIRE − 0.05 | +0.2 | −5.9 | −0.7 | no |
| 2nd tap at FIRE | −0.3 | −14.3 | −1.0 | no |
| minimum gap 180 ms | +0.1 | −0.3 (the old models: −2.0) | −0.4 | an option, below |
| minimum gap 200 ms | −0.1 | −2.8 | −0.8 | no |

The back test now tries FIRE up to 1.00 (fires from p ≥ 0.975). Models trained on the `golden` labels give taps
higher scores: with the class weight as tuned (×1), some only get down to 1 false tap/min above 0.95. Rule `u` (the
best taps − 2 × false taps/min, one standard error to the cautious side) stays.

## 4. What to watch on the device

- **Finger and fist false taps:** at the same overall false-tap rate, finger +0.6 per minute on fold 0 and fist +0.7
  to +0.9 on fold 1; tap on hand goes down (−0.2 to −0.8). The labels now teach weak jolts as taps, and some finger
  and fist movements make weak jolts. `FINGERW=2` lowers finger by 0.4/min but raises fist and band by 0.3/min each.
- **A single tap that clicks twice:** 0.6% → 0.9% of single taps (×0.23), 1.2% → 1.5% (×1). The 2nd click comes
  at the release of the press. If you see double clicks, a 180 ms minimum gap (`TG_MIN_GAP_MS 180u` in
  `tap_gestures.h`) removes about a quarter of them; with the `golden` models it cost 0.3 points of double taps.
- **Clicks while tapping that no press explains:** +0.7 to +0.9 per minute. Some may be real taps the pointer
  missed: 1.8 of them per minute sit on a jolt with the tap signature (contact + muscle burst) and no press.

## 5. Cross-check on fold 1

The variants above were chosen on fold 0. To see how much of the gain holds, the two recipes ran again with fold 1
held out: trained on half of the recordings of folds 0, 2, 3 and 4, measured on all 574 recordings of fold 1. Points
of taps (final recipe − today's `make train`), settings better / worse:

| Held out, class weight | 2 false taps/min | 1 false tap/min | Back test's pick: U |
|---|---|---|---|
| fold 0, ×0.23 | +4.1 (8 / 0) | +4.6 (8 / 0) | +4.4 (8 / 0) |
| fold 0, ×1 | +2.8 (8 / 0) | +6.2 (6 / 0)\* | +1.7 (8 / 0) |
| fold 1, ×0.23 | +1.4 (7 / 1) | +1.4 (6 / 2) | +2.1 (7 / 1) |
| fold 1, ×1 | +2.3 (5 / 3) | 0.0 (3 / 1)\* | +0.6 (5 / 3) |

\* only the settings that get down to 1 false tap/min at FIRE 1.00.

No setup is worse. On fold 1 the gain is smaller: with the class weight ×0.23, about a third of fold 0's. Tap on
hand + fist ×3 on the `golden` labels, on fold 1: tap on hand −3.0 and fist −2.1 false taps/min at the back test's
pick, U better for 8 of 8 settings.

With the class weight as tuned (×1), the `golden` models give higher scores and the top of the Q20 score gets
crowded: on fold 1, half of the settings without the tap-on-hand / fist weight cannot get down to 2 false taps/min
even at FIRE 1.00. With the weights all of them can. In `make train`, Optuna tunes the class weight on the new
labels, and the back test now goes up to FIRE 1.00.

## 6. Limits

- The models are stand-ins: the trainer's 8 XGBoost settings, retrained on half of the training recordings with 40
  inputs. In `make train`, Optuna also tunes the class weight and the model size on the new labels. Judge the result
  on the server's `backtest.md` against today's model (88.2% taps, 2.02 false taps/min at FIRE 0.85 held 13 ms).
- Folds are by file, gesture-balanced, never by person. Fold 0 is the fold `make train` holds out.

## Reproduce

```
S="python research/gesture/tap_golden_study.py"; W="--work /tmp/tap_golden_study"
$S rows --labels legacy $W;  $S rows --labels presstap_sig_edgeunk2 $W
$S train --labels legacy --weights handfist_edge --spw-scale 0.2256 $W                 # make train of 11-29
$S eval  --labels legacy --weights handfist_edge --spw-scale 0.2256 $W
$S train --labels presstap_sig_edgeunk2 --weights handfist --spw-scale 0.2256 $W       # the final recipe
$S eval  --labels presstap_sig_edgeunk2 --weights handfist --spw-scale 0.2256 $W
$S report --base "legacy:handfist_edge@0.2256" $W
$S figure $W
$S cache --test-fold 1 --nw /tmp/nw_fold1         # fold 1 held out: the same steps with --test-fold 1 --nw /tmp/nw_fold1
```

`presstap_sig_edgeunk2` is the study's name for `golden`. The held-out rows of fold 0 and the 8 settings come from
`research/gesture/tap_negweight_study.py` (`prepare`, `--nw`). The label audit (every press: tap, left out or "not a tap") is
the `golden` test in `tests/test_tap_signal.py` on synthetic recordings, and `make labels-zip` on the real ones.
