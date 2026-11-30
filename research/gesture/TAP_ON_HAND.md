# Tap on hand: the jolt of a tap without the muscle (2026-11-29)

> **2026-11-30:** tested again with the `golden` labels and the 13 ms tap rule: tap on hand + fist ×3 still pays
> (+2.1 points of taps at 2 false taps per minute, tap on hand −2.7 per minute where the back test picks), so it
> stays. The edge weight `NEGW=0.5` is off now. [TAP_GOLDEN_RECIPE.md](TAP_GOLDEN_RECIPE.md).

**Question.** On the device, tap on hand (the band hand taps the other hand) is the movement that still fires taps.
Why, and what fixes it?

**Answer.**

- **Same jolt.** At its peak, a tap-on-hand hit is as strong as a real tap on the strongest ACC axis (median 2.65 vs
  2.74 decades above rest) and has the same shape. 79% of the hits pass the labeller's own test for a tap contact.
- **No muscle.** A real tap comes with an EMG burst that starts about 65 ms before contact. At the jolt it is a median
  5.9 dB above rest on channel 1, 4.6 dB on channel 2 and 1.9 dB on channel 3. Tap on hand shows 0.0 dB on all three.
  This holds for all 15 people and sessions (channel 1: 0.01–0.11 dB). For the 5 of them who also recorded taps,
  their taps show 2.4–10.8 dB.
- **The model uses the EMG, but not strictly enough.** On the held-out fold, the models' median score at a
  tap-on-hand hit is 0.08 (0.88 at a real tap). The EMG inputs pull the hits down (−1.05 in logit, on average) and
  push real taps up (+0.69). Only 2% of the hits reach 0.85. But each tap on hand makes several jolts (the hit, the
  bounce, the lift; about 260 per minute here), so 2% was still about 5 false clicks per minute at FIRE 0.85. That
  made tap on hand the worst movement, together with tap on the band (also a hit without a pinch).
  - The clicks land on the jolt (median 0 ms, 99% within −60..+100 ms), on the hits that show a small EMG rise
    (about 1 dB, mostly on channel 3).
  - The model cannot make "no muscle = no tap" absolute: 7% of real taps show under 0.5 dB on channel 1.
- **The back test hid it.** Tap on hand counted as "wrist", which was about 5% of the false-tap rate the back test
  minimizes (44% of the held-out wrist rows, wrist one of 8 weight units). A model twice as bad on tap on hand
  barely changed its score.

![tap on hand vs a real tap](figures/tap_on_hand_vs_tap.png)

## What changed in make train

1. **Back test** (`backtest_tap_f1.py`, `evaluate_tap_f1.py`): tap on hand (a recording named Tap_on_Hand /
   TaponHand) is a movement kind of its own, counted twice like fist and finger. `backtest.md`, `tap_gestures.h` and
   `BUNDLE.md` list it.
2. **Training weights** (`build_tap_f1_dataset.py` writes them as the CSVs' `weight` column; `train_tap_f1.py` fits
   every model with them; Optuna's F1 at 0.85 and the reports stay unweighted):
   - `HANDW=3`: the rows of tap-on-hand recordings;
   - `FISTW=3`: the rows of fist recordings, the counterweight (below);
   - `NEGW=0.5 NEGROWS=edge`: the not-a-tap rows of TAP / SWIPE recordings from 200 ms before to 300 ms after a
     tap top ([TAP_NEG_WEIGHT.md](TAP_NEG_WEIGHT.md); `NEGROWS=all`: every one of them);
   - `FINGERW=1`: the other FINGER recordings (2 is an option, below);
   - every other row 1. `HANDW=1 FISTW=1 NEGW=1` trains as before.

## What to expect

The trainer's 8 XGBoost settings were retrained on the same rows with each set of weights. Every model went through
the new back test on all 584 held-out recordings. The table compares each set of weights with weight 1, setting by
setting:

| Weights | Back test's score U | Taps (points) | False taps/min, weighted | Tap on hand/min | Fist/min | Finger/min | Unexplained clicks while tapping/min |
|---|---|---|---|---|---|---|---|
| 1 (before) | 69.2 | 76.2% | 3.52 | 5.13 | 4.00 | 2.23 | 8.83 |
| tap on hand x3 + edge 0.5 | **+2.2** (8 of 8 better) | +2.1 | −0.05 | **−1.53** (8/8) | **+0.85** (6/8 worse) | +0.30 | +0.48 |
| **+ fist x3 (make train's default)** | **+2.5** (8 of 8 better) | +1.1 | **−0.70** (7/8) | **−1.16** (8/8) | **−1.03** (7/8) | +0.16 | +0.33 |
| + finger x2 (`FINGERW=2`) | +1.8 (8 of 8 better) | +0.9 | −0.41 | −0.71 | −0.63 | 0.00 | +0.30 |

Each model is read at the back test's own FIRE (rule `u`: 0.60–0.95, one standard error), which is what `make train`
ships. Read at the same weighted false-tap rate instead, the default gives:
- at 1 per minute: +4.6 points of taps, tap on hand −37% (1.40 → 0.88), fist unchanged, finger +0.32;
- at 2 per minute: +3.7 points of taps, tap on hand −18% (3.49 → 2.86), fist unchanged, finger +0.51.

**Why the fist weight.** Tap-on-hand rows weighted alone move false taps from tap on hand to fist: +0.85 fist false
taps per minute, worse in 6 of 8 settings. To reject tap on hand, the model leans on the muscle burst, and a fist is
the muscle burst without the jolt. Weighting fist as much as tap on hand teaches both halves: a tap is the jolt AND
the burst.

**Watch finger.** Finger is the one kind that loses a little: +0.16 per minute at the back test's FIRE, +0.3–0.5 at
the same false-tap rate. `FINGERW=2` removes that cost, but also halves the tap-on-hand and fist gains.

## Limits

- The models are stand-ins: the trainer's XGBoost settings, retrained on half of the training recordings with 40
  inputs. They are weaker than `make train`'s (59–69% taps at 1–2 false taps per minute). The direction carries
  over; the sizes will differ. Judge it on the server's `backtest.md`, which now shows tap on hand.
- One held-out fold: 3.6 minutes of tap on hand (16 recordings) and 2.7 minutes of fist. There, one false tap is
  0.3–0.4 per minute.
- In `make train`, Optuna tunes the class weight and the model size with the new weights; that is not in these numbers.
- The newest tap-on-hand recordings (q_new, s_tap_on, Ohad charging) are about 8 seconds each. Longer ones
  (30–60 s) from more people would add more than more 8-second files.

Reproduce: `research/gesture/tap_on_hand_study.py signal` (descriptors and the figure), then, after
`research/gesture/tap_negweight_study.py` `prepare`, `prepare_train --share 0.5` and `train --spw-scale 0.2256`:
`tap_on_hand_study.py weights --nw <its work folder>`.
