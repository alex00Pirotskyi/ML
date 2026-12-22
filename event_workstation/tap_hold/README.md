# Hold and release after TAP

**Test build only.** The [experimental header](reference/TAP_HOLD.h) can end a press after the existing TAP detector has confirmed button-down. It has no way to initiate one. Use the combined workstation's [Muscle activity → V8 → Hold and release after TAP](http://127.0.0.1:8765/muscle-activity/v8) panel. The bundled model is ready to download. To train, choose **Rebuild labels** if no V8 snapshot exists, then **Train TAP hold**. Training reads the original spectra and pointer intervals in that snapshot. Electrode votes are a separate task.

## What changed

The earlier 0.52% was the V8 weak-burst recall averaged over wearers at its strict idle budget. A burst could only count if the detector produced a fresh onset inside it. A maintained button needs a different test. We removed that idle constraint for this experiment while preserving V8's definition and V7's default.

The [threshold sweep](reference/thresholds.json) compares eight activity models, maximum versus median support, score thresholds and quiet votes. At 65 instead of 88 the V8 maximum reached 20.9% historical weak recall, at 60.3 episodes/min of presumed rest. With eight low votes it only placed 10/102 mid and strong releases in the 0–400 ms window. The activation threshold and the threshold for clearing a button are separate decisions. The V6 handler never reads the V8 threshold macro.

We therefore fit a small conditional continuation classifier. It compares smoothed four-band power against the period before the confirmed TAP, the initial response, a slowly tracking level and two estimates of the noise floor. It measures spectral change across all three channels with no waveform length, TAP probability, FIT CHECK, gesture name or elapsed-duration feature. A single 0–100 score measures support for continuing this particular press. The firmware remains disarmed between TAPs.

## Historical benchmark

All 1,899 eligible trials were replayed using the original raw PSD. Pointer-down simulates a confirmed TAP, pointer-up is the timing reference. Results are conditional on a start. The score-only field ZIPs cannot replay a new spectral model. Physical release time and continued wrist motion after separation were not measured. Fold zero was already studied and includes only two wearer groups for mid, strong and drag, four for swipe. This is not a fresh validation cohort.

| Protocol | V7 + V6 in 0–400 ms | New in 0–400 ms | Early by >300 ms | Up to 300 ms early | Over 400 ms late | No observed release | P50 / P90 ms after up |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mid | 12/54 | 25/54 | 24 | 4 | 1 | 0 | 172 / 322 |
| Strong | 10/48 | 31/48 | 12 | 5 | 0 | 0 | 177 / 293 |
| Drag | 20/143 | 70/143 | 48 | 4 | 11 | 10 | 240 / 427 |
| Swipe ≥400 ms | 114/459 | 234/459 | 73 | 74 | 9 | 69 | 159 / 300 |
| Soft | 2/49 | 21/49 | 18 | 4 | 4 | 2 | 226 / 419 |
| Short TAP ≤250 ms | 555/1,146 | 655/1,146 | 0 | 30 | 73 | 388 | 195 / 396 |

The selected model improved movement releases within 250 ms from 103 to 241 of 602 and within 400 ms from 134 to 304. Timing quantiles include only observed releases at or after pointer-up. Earlier releases and missing outcomes stay in the table. Observation stops at the next pointer-down or file end. Among 583 short taps with at least 400 ms of follow-up, 405 released in the window and 162 were late or still unobserved, compared with 370 and 110 for the old path. Sticky taps remain a risk.

Generalization remains the largest problem. Group 26 achieved 30/75 timely mid and strong releases and group 50 achieved 26/27. Moving the simulated TAP by −60 or +60 ms gave 51 or 55 timely mid and strong releases compared with 56 at the nominal start. No release speed guarantee is supported.

### Tradeoffs

| Development-selected preview | Score / votes | Mid + strong >300 ms early | Mid + strong unobserved | Movement in 0–400 ms | Movement unobserved |
|---|---:|---:|---:|---:|---:|
| Selected | 34 / 8 | 36/102 | 0/102 | 304/602 | 79/602 |
| Prioritize holds | 21 / 2 | 1/102 | 22/102 | 145/602 | 398/602 |
| Lower release threshold | 20 / 2 | 0/102 | 33/102 | 110/602 | 456/602 |
| Prioritize speed | 40 / 8 | 45/102 | 0/102 | 290/602 | 30/602 |

The download uses the selected setting. The two hold-oriented previews show why counting only early releases would be misleading. See the [report](reference/report.json) for development, historical, per-wearer, gap-restricted and follow-up counts.

### Selection and recovery check

The [protocol](PLAN.md) describes grouped selection, ranking and the follow-up experiment. Folds 1–4 supplied 253 mid, 102 strong, 199 drag, 2,778 swipe and 9,220 short TAP trials. We searched 81 thresholds × 6 confirmation counts on grouped out-of-fold scores. Each positive interval starts at +140 ms after pointer-down and ends 85 ms before pointer-up. Negative windows start at least 70 ms after pointer-up and end by +500 ms or the next press. Ambiguous edges carry no training weight. The model is LightGBM with 56 trees, up to 14 leaves, depth 5 and seed 8041.

The initial settings of 36 / 8 improved historical timely mid and strong releases to 59/102 and movement to 312/602. Simulating an erroneous TAP at 1.3 s and every 1.25 s thereafter in CONNECTED recordings with at least a second of observation exposed a problem. The initial model failed to clear within 400 ms on 185/189 development probes and 81/84 historical probes. These deliberately injected starts cannot estimate the actual TAP error rate.

The follow-up added no-pointer CONNECTED starts as negative continuation examples, doubled the short TAP training weight and extended short TAP tails through +850 ms. Development probes that failed to clear fell to 42/189. Short TAP timely outcomes rose from 5,708 to 5,761 of 9,220. Timely mid and strong outcomes fell from 242 to 236 of 355 and movement from 1,596 to 1,557 of 2,977. These met the prespecified follow-up limits on the two combined groups. The selected follow-up cleared 72/84 historical idle probes within 400 ms. The historical error analysis informed this follow-up, so treat these comparisons as exploratory.

## Test firmware integration

Use `TAP_HOLD.h` **in place of** the current button release path in a test build. Keep TAP unchanged. The independent V7/V8 activity score functions have different semantics and are unnecessary for this path. Do not feed continuation scores to the V6 pressure handler or run both release paths at once.

* Keep one zero-initialized `tap_hold_state` per stream. Call `tap_hold_reset(&state)` on start, reconnect or refit. Feed every new spectrum during idle and during the press. Input is the original unsigned 3 × 5 log-power array before mean subtraction. Use a monotonic millisecond clock.
* Call `tap_hold_begin(&state, now_ms)` once on external confirmed down, before passing that spectrum if both coincide. A zero return means already tracking or insufficient history. Never leave a new button latched on a rejected start. Use the existing short-tap fallback until ready. At least 12 fresh spectra are needed.
* Call `tap_hold_update(&state, psd, now_ms, &support)` **once per fresh PSD**, around 46–50 Hz here. Repeating a spectrum on each 150 Hz handler tick will shorten confirmation. Use a spectrum counter if available. Otherwise compare all 15 codes. The score is meaningful only while tracking.
* A return of 1 requests button-up once. The guard is 90 ms. Scores below 34 add one low vote and others remove one, bounded at zero. Eight votes end the press. A gap over 60 ms clears the vote count. Poll `tap_hold_expired(&state, now_ms)` even without new samples. On expiry, disconnect or mode change, send button-up if pressed and reset. Call `tap_hold_cancel(&state)` after external button-up. The watchdog limits are 150 ms without fresh data and 75 s per press.
* The full standalone activity and release path links at 11,668 bytes on Cortex-M4F with 1,072 bytes static RAM and 424 bytes compiler stack bound. This excludes the pre-existing TAP detector, acquisition and unrelated firmware. Use C99 and `-ffp-contract=off` without fast math. Host C replay matched all 74,435 tracked integer scores and first releases across 1,899 trials. Device timing, production linker map and actual peak stack still require hardware verification.

## Reproduce

Use the environment in the [V8 guide](../activity_v8/README.md). Run from the repository root. For the optional threshold ablations, point the second argument at the original unreviewed V8 run containing the cached out-of-fold predictions and historical scores.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q event_workstation/tests
python -m event_workstation.tap_hold.pipeline "$snapshot" /tmp/tap-hold-new
python -m event_workstation.tap_hold.compare "$snapshot" "$v8_run" /tmp/thresholds.json
```

The training output directory must be new. Workstation results are kept separately in `lp_activity_v8/hold_runs/`. The experimental header SHA-256 is `1d26b85b8bce428cb4a9bb0fa7cda1216fb2fa32750221537ac14b92421a4f36`.
