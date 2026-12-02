# TAP: the golden recipe (2026-11-30)

> **Why it failed (2026-12-01, [TAP_VERIFIED_LABELS.md](TAP_VERIFIED_LABELS.md)).** Two of its label changes, the
> tap-like jolts under no press left out and the rows around each tap left out, took away the model's examples of
> "looks like a tap but is not". It learned to hold 1.00 on anything tap-shaped: 20.6% of the tap-like movement of the
> held-out recordings is held at 1.00 (11-29 labels: 2.1%), and even at FIRE 1.00 it clicks on 21% of it. The back
> test below could not see it: its no-tap recordings never look like a tap. The back test now counts tap-like
> movement, and the press-backed half of this recipe (weak presses are taps) is make train's `pressed` labels.

> **Device test, 2026-11-30: too strict.** The model of this recipe (`TAP_testfold0_xgb_rank3_20261130_100734`,
> FIRE 0.90, held 13 ms) hardly took taps on the device and gave no false taps, although on the recorded held-out
> fold it found 90.4% of taps (the 11-29 model on the device: 88.2%). It reads the same kind of Lean-lite inputs as
> the 11-29 model, so a missing Lean-lite update on the device does not explain it. The recordings miss something
> about live use. Until that is understood, `make train` is back to the 11-29 recipe (`LABELS=legacy NEGW=0.5`,
> FIRE up to 0.95). To try this one: `make train LABELS=golden NEGW=1` (`BACKTEST_FIRE_MAX=1.00` for FIRE 1.00).

The labels, the training weights, the tap rule and the back test of `make train` were tested again on held-out
recordings. A choice stays only if it wins there. That includes the choices we liked: one we wanted gone stays, one
we liked goes.

The judge is the back test (`backtest_tap_f1.py`): the pointer presses are the truth, so a label choice cannot grade
itself. Results are read at the same false-tap rate, so a recipe cannot win just by firing more often.

![taps against false taps, before and after](figures/tap_golden_recipe.png)

## The recipe (opt-in since the device test)

| Setting | Before (11-29) | Now | Why (held-out recordings, same false-tap rate) |
|---|---|---|---|
| `LABELS` | `legacy` | **`golden`** | No real tap is taught as "not a tap" any more. With weights 1, fold 0: +6.6 points of taps at 2 false taps/min (7 of 8 settings better) |
| `HANDW` / `FISTW` | 3 / 3 | 3 / 3 (kept) | Still needed with the new labels: +2.1 points of taps; tap on hand −2.7/min at the back test's pick (fold 1: −3.0) |
| `NEGW` | 0.5 (edge) | **1** | No gain on top of the new labels (−0.2 points, 4 better / 4 worse): the labels now do its job |
| `FINGERW` | 1 | 1 (kept) | 2: finger false taps −0.4/min, but fist +0.3/min and taps −0.2 |
| `CONFIRM` | 13 ms | 13 ms (kept) | 17 ms: no gain at the same false-tap rate, −1.5 points of taps where the back test picks |
| Back test FIRE | 0.60–0.95 | **0.60–1.00** | Models trained on the new labels give taps higher scores |
| 2nd tap threshold, gap | FIRE − 0.15, 150 ms | kept | Every change lost double taps (below) |

**Before vs after.** Today's `make train` against the final recipe, on each of the 5 folds held out in turn (2,883
recordings; folds by file, never by person). The same 8 trainer settings, retrained for each fold on the other
folds' recordings. Mean of the 40 runs; in brackets, how many runs got better / worse:

| | Before | After | Change |
|---|---|---|---|
| Taps at 1 false tap/min | 62.8% | 66.3% | **+3.4** (36 / 4) |
| Taps at 2 false taps/min | 72.3% | 75.1% | **+2.8** (38 / 2) |
| Back test's own pick (rule `u`): score U | 71.0 | 74.5 | **+3.4** (38 / 2) |
| ... its taps | 77.1% | 80.7% | +3.6 |
| ... its false taps/min (weighted) | 3.03 | 3.13 | +0.1 |

Better on all 5 folds. Folds 1–4 were not used to choose anything: on them the gain is +2.5 points at 2 false
taps/min and +3.1 at 1/min (section 5). The class weight was set to the balance of `make train`'s rows (×0.23 of
what the trainer tuned). With the class weight as tuned (×1), the gain is smaller but on the same side: +1.8 points
at 2 false taps/min (29 / 11), U +1.5 at the back test's pick (36 / 4).

At 2 false taps/min, by kind: soft taps +4.2, slow pinch +3.8, 240 bpm +2.8, double taps +2.5 points; tap on hand
−0.3, fist 0.0, finger +0.4 false taps/min.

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

- **Where the back test picks:** at the class weight `make train`'s objective chooses, rule `u` takes part of the
  gain as false taps: 3.4 → 3.8 false taps/min (weighted), for +2.7 points of taps (section 5). Compare the server's
  chosen line with today's model before you flash; `RULE=budget` holds the false-tap rate instead.
- **Finger false taps:** +0.4 per minute at the same overall false-tap rate (mean of the 5 folds; 0.0 to +0.6 per
  fold). Fist is unchanged on average (−0.4 to +0.9 per fold), tap on hand goes down (−0.3). The labels now teach weak
  jolts as taps, and some finger movements make weak jolts. `FINGERW=2` lowers finger by 0.4/min but raises fist and
  band by 0.3/min each.
- **A single tap that clicks twice:** 0.74% → 0.86% of single taps at 2 false taps/min (5 folds); 1.1% → 1.3% where
  the back test picks. The 2nd click comes at the release of the press. If you see double clicks, a 180 ms minimum
  gap (`TG_MIN_GAP_MS 180u` in `tap_gestures.h`) removes about a quarter of them; with the `golden` models it cost
  0.3 points of double taps.
- **Clicks while tapping that no press explains:** +0.5 per minute. Some may be real taps the pointer missed: on
  fold 0, 1.8 of them per minute sit on a jolt with the tap signature (contact + muscle burst) and no press.

## 5. Cross-checks: five folds, the class weight, the score steps

The variants above were chosen on fold 0, which flatters fold 0. So the two recipes ran again with each other fold
held out: trained on half of the recordings of the other four folds, measured on all ~575 recordings of the held-out
fold. Folds 1–4 were not used to choose anything. Points of taps (final recipe − the 11-29 recipe) at the same
false-tap rate, and U at the back test's own pick; settings better / worse:

| Held out | ×0.23: 2 false taps/min | ×0.23: 1 /min | ×0.23: pick, U | ×1: 2 /min | ×1: 1 /min | ×1: pick, U |
|---|---|---|---|---|---|---|
| fold 0 | +4.1 (8 / 0) | +4.6 (8 / 0) | +4.4 (8 / 0) | +2.8 (8 / 0) | +6.2 (6 / 0)\* | +1.7 (8 / 0) |
| fold 1 | +1.4 (7 / 1) | +1.4 (6 / 2) | +2.1 (7 / 1) | +2.3 (5 / 3) | 0.0 (3 / 1)\* | +0.6 (5 / 3) |
| fold 2 | +4.4 (8 / 0) | +4.9 (8 / 0) | +5.1 (8 / 0) | +2.1 (6 / 2) | +4.4 (5 / 2)\* | +2.3 (8 / 0) |
| fold 3 | +1.8 (8 / 0) | +2.4 (7 / 1) | +2.5 (7 / 1) | +1.1 (5 / 3) | +2.5 (7 / 1) | +0.9 (7 / 1) |
| fold 4 | +2.4 (7 / 1) | +3.8 (7 / 1) | +3.1 (8 / 0) | +0.5 (5 / 3) | +2.6 (5 / 3) | +2.0 (8 / 0) |
| **all 5** | **+2.8 (38 / 2)** | **+3.4 (36 / 4)** | **+3.4 (38 / 2)** | **+1.8 (29 / 11)** | **+3.1 (26 / 7)** | **+1.5 (36 / 4)** |
| folds 1–4 | +2.5 | +3.1 | +3.2 | +1.5 | +2.4 | +1.5 |

\* only the settings that get down to 1 false tap/min at FIRE 1.00.

Better on every fold at both class weights; never worse on any fold (fold 1, ×1, 1/min: a tie). The honest size is
the folds 1–4 row: about +1.5 to +3 points of taps at the same false-tap rate, not fold 0's +4. With the class weight
×0.23, 38 of 40 settings are better at 2 false taps/min.

What it costs, at 2 false taps/min, mean of the 5 folds (×0.23): finger +0.4 false taps/min (0.0 to +0.6 per fold),
fist 0.0 (−0.4 to +0.9), tap on hand −0.3 (−0.8 to +0.1); a single tap that clicks twice +0.1 points (−0.0 to +0.3);
clicks while tapping that no press explains +0.5/min.

Tap on hand + fist ×3 on the `golden` labels, on fold 1: tap on hand −3.0 and fist −2.1 false taps/min at the back
test's pick, U better for 8 of 8 settings.

**The class weight `make train` will pick.** Optuna tunes the class weight for F1 at 0.85 on held-out training
folds. Emulated here: each setting refit with its class weight ×0.1 / ×0.23 / ×0.5 / ×1, F1 at 0.85 on training
fold 1 and fold 4 held out in turn. The objective picks ×0.5 or ×1 for the old recipe (4 settings each) and ×1 for
the new one (7 of 8): the new labels push the class weight up. Each recipe at its own picked class weight, back test
on fold 0: +2.1 points of taps at 2 false taps/min (8 / 0), +4.7 at 1/min (6 / 0), U +1.8 at the back test's pick
(8 / 0). There, rule `u` takes the gain partly as taps and partly as false taps: its pick goes from 3.4 to 3.8 false
taps/min (finger 2.7 → 4.0).

The gain does not hang on the class weight (fold 0, at 2 false taps/min, new − old at the same class weight): +3.9
(×0.1), +4.1 (×0.23), +2.9 (×0.5), +2.9 (×1). What the class weight moves is where rule `u` picks: a higher class
weight picks more taps and more false taps, for both recipes. If the server's pick has more false taps than you
want, `RULE=budget BUDGET=<false taps/min>` takes the most taps under that rate instead (weighted rate: fist,
finger and tap on hand ×2).

**The score's 0.05 steps cost nothing.** The same models with a score in 0.01 steps (the back test with FIRE 0.60 to
1.00 in 0.01 steps): at the back test's pick, U −0.4 to −0.9 (the one-standard-error rule leans further to fewer
false taps), and new − old the same as with 0.05 steps (+1.8 / +4.5 instead of +1.7 / +4.4). No reason to change
the device's Q20 score.

## 6. Limits

- The models are stand-ins: the trainer's 8 XGBoost settings, retrained on half of the training recordings with 40
  inputs. In `make train`, Optuna tunes every setting on the new labels (the class weight is emulated above; the
  input selection, the model size and LightGBM are not). Judge the result on the server's `backtest.md` against
  today's model (88.2% taps, 2.02 false taps/min at FIRE 0.85 held 13 ms).
- The 8 settings and the 40 inputs were chosen by the trainer on folds 1–4, so folds 1–4 are not fully unseen for
  them; that touches both recipes the same way.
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
$S cache --test-fold 1 --nw /tmp/nw_fold1         # fold 1 held out: the same steps with --test-fold 1 --nw /tmp/nw_fold1
$S classweight --labels presstap_sig_edgeunk2 --weights handfist $W   # the class weight make train's objective picks
$S eval --labels presstap_sig_edgeunk2 --weights handfist --q 100 $W  # a score in 0.01 steps (curves_q100.csv)
$S figure $W --more-work /tmp/tap_golden_f1 /tmp/tap_golden_f2 /tmp/tap_golden_f3 /tmp/tap_golden_f4
```

`presstap_sig_edgeunk2` is the study's name for `golden`. The held-out rows of fold 0 and the 8 settings come from
`research/gesture/tap_negweight_study.py` (`prepare`, `--nw`). The label audit (every press: tap, left out or "not a tap") is
the `golden` test in `tests/test_tap_signal.py` on synthetic recordings, and `make labels-zip` on the real ones.
