# Lower sample weight for the not-a-tap rows of TAP / SWIPE recordings (2026-11-29)

> **2026-11-30: off by default (`NEGW=1`).** The `golden` labels leave the rows just around each tap out of
> training, which is the job this weight did; on top of them it gains nothing (−0.2 points of taps at 2 false taps
> per minute, 4 settings better / 4 worse). [TAP_GOLDEN_RECIPE.md](TAP_GOLDEN_RECIPE.md). `NEGW=0.5` still works.

**Question.** What happens if the rows of TAP / SWIPE recordings that are not labeled a tap (class_id 1, label 0)
train with weight 0.5 instead of 1?

These rows are the rise and the tail of every tap (the legacy labels mark only the top as 1), the rest between taps,
the release jolt, swipe motion, and the few presses the labeler left at 0.

**Answer.**

- **It depends on how much of the training these rows are.** In `make train`'s real mix they are 47% of all
  training rows. There, weight 0.5 buys a little:
  - +2–3 points of taps at the same false-tap rate on the no-tap recordings, about +3 points of soft and
    240 bpm taps, and +1–3 points of double taps.
  - Fist and finger false taps stay about the same.
  - **The price is more false clicks while tapping:**
    - +0.5 clicks per minute in TAP / SWIPE recordings that no press explains, on a baseline of 6.3 (+9%).
    - Extra clicks after a single tap go from 0.5–0.7% to 0.8–1.0% of single taps.
  - In the reduced set (these rows only 10% of training) nothing changed (±0.3 points).
- **0.25 goes too far.** It gives +4–6 points of taps, but doubles the extra clicks after a single tap and adds +1
  false click per minute while tapping.
- **0.5 on the rows right around each tap only (edge0.5) is the best trade.** These are the rows from 200 ms before
  to 300 ms after a labeled tap top; the rows between taps stay at 1.
  - Taps: +2.4 points at 1 false tap per minute (5 of 6 models better, none worse) and +0.8 at 2.
  - Costs, about a third to half of weight 0.5's: +0.2–0.4 unexplained clicks per minute while tapping, +0.1–0.2
    points of extra clicks after a single tap.
- **The scores shift up.** Down-weighted models fire more at every FIRE, and some can no longer reach 1 false tap
  per minute below FIRE 0.95: 5 of 8 at weight 0.5 vs 8 of 8 today. In `make train`, Optuna tunes the class weight
  (scale_pos_weight) and would compensate; the FIRE range may need to reach 1.00.
- **Recommendation.**
  - If more taps matter more than a few extra clicks while tapping, try edge0.5 in `make train`.
  - If false clicks during use are the priority (they are false taps too, just not on fist / finger), keep weight 1.
  - Either way, judge it with the back test under the false-tap budget. `backtest.md` now also lists the clicks no
    press explains in tap recordings, per FIRE.

## Results on make train's mix

The models are the trainer's own XGBoost candidates (8 settings from three Optuna seeds, exact settings and inputs).
Each was retrained on half of the training recordings, from raw: labels, augmentation and every 2nd TAP / SWIPE row,
as `make train` does. Only the weight changed.
- The training rows were 2.2% tap rows, 47% not-a-tap rows of TAP / SWIPE recordings and 50% rows of no-tap
  recordings.
- The class weight (scale_pos_weight) was scaled to this tap-row share: ×0.23 of what the trainer tuned on the
  reduced set.

Every model was measured on all 584 held-out recordings and read at the same false-tap rate (weighted: the mean over
the no-tap kinds, fist and finger twice). Each difference is against the same settings at weight 1 (paired):

| Weight | False taps/min | Models reaching it | Taps vs weight 1 (points) | Better / worse | Soft | 240 bpm | Double taps | Extra clicks after a single tap (points) | Unexplained clicks while tapping /min | Fist /min | Finger /min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 (today) | 1 | 8/8 | 60.6% | | | | | 0.51% | 6.3 | 0.78 | 0.71 |
| 0.5 | 1 | 5/8 | **+2.6 ± 3.6** | 4 / 1 | +3.2 | +3.0 | +3.4 | +0.24 | +0.58 | +0.04 | +0.10 |
| 0.25 | 1 | 3/8 | +6.3 ± 6.9 | 3 / 0 | +10.0 | +6.6 | +4.3 | +0.45 | +1.06 | −0.09 | +0.34 |
| edge0.5 | 1 | 6/8 | **+2.4 ± 2.8** | 5 / 0 | +3.6 | +3.0 | +2.4 | +0.13 | +0.36 | +0.03 | +0.10 |
| 1 (today) | 2 | 8/8 | 70.1% | | | | | 0.72% | 7.8 | 1.95 | 1.49 |
| 0.5 | 2 | 8/8 | **+1.9 ± 2.9** | 4 / 1 | +3.4 | +3.5 | +1.0 | +0.32 | +0.52 | +0.09 | +0.11 |
| 0.25 | 2 | 7/8 | +4.2 ± 3.6 | 7 / 0 | +7.3 | +5.3 | +4.2 | +0.68 | +1.06 | +0.08 | +0.33 |
| edge0.5 | 2 | 8/8 | +0.8 ± 2.8 | 3 / 2 | +1.2 | +1.3 | −0.3 | +0.19 | +0.22 | +0.16 | 0.00 |

At 0.5 false taps per minute only 2–5 of 8 models get there at all, so that row is too thin to read.

**Why it works this way.**
- **What these rows teach:**
  - stay quiet right after a tap (no second click from the release or a bump);
  - come back down between taps (a double tap and a fast series need that dip);
  - don't fire during a swipe.
- **Lower weight trades those lessons for more capacity on the taps and on the no-tap recordings.** More soft, fast
  and double taps get through, more clicks fall between taps, and fist / finger don't move because those recordings
  keep their full weight.
- **The rise and tail of a tap are the noisiest negatives.** They are 0 only because the legacy labels are narrow,
  so down-weighting just them (edge0.5) keeps most of the gain and half of the cost.

## Results on the reduced set (for reference)

There, the not-a-tap rows of TAP / SWIPE are 10% of training. The table covers 11 settings at the trainer's own
class weight:

| Weight | Taps vs 1 at 1 false tap/min | at 2/min | Extra clicks after a single tap | Unexplained clicks while tapping /min | Double taps |
|---|---|---|---|---|---|
| 0.5 | +0.2 ± 2.2 | −0.3 ± 1.3 | +0.18 / +0.28 | +0.16 / +0.19 | −0.4 / −1.9 |
| 0.25 | −0.6 ± 3.1 | −0.7 ± 1.4 | +0.35 / +0.49 | +0.26 / +0.36 | −2.2 / −3.0 |
| 0.1 | −1.3 ± 2.9 | −0.6 ± 2.5 | +0.34 / +0.70 | +0.28 / +0.61 | −2.5 / −4.0 |
| edge0.5 | −0.4 ± 2.0 | 0.0 ± 0.8 | +0.07 / +0.24 | +0.03 / +0.14 | −0.7 / −1.1 |

## Limits

- 8 settings, one half of the training recordings, one held-out fold. The tap gains are about two standard errors
  from zero; the costs are consistent across settings.
- The trainer's settings were tuned on the reduced set; in `make train` Optuna would tune the class weight and the
  size together with the new weight.
- "Unexplained clicks while tapping" are clicks in TAP / SWIPE recordings that no pointer press explains. They
  include taps the pointer did not register, so the baseline of 6–8 per minute overstates real false clicks. The
  differences between weights are what count.

Reproduce: research/gesture/tap_negweight_study.py: `prepare`, then `prepare_train --share 0.5`, then
`train --spw-scale 0.2256`, then `evaluate` and `report`.
