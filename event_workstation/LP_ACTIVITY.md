# Muscle activity · three-channel PSD

[Trained C header](reference/LP_ACTIVITY.h) · [Validation results](reference/validation.json) · [V5 rollback header](https://github.com/alex00Pirotskyi/ML/blob/06ef46f184642b2d2c71957448d0e4c7abd48e09/event_workstation/reference/LP_ACTIVITY.h)

V6 reports a continuous relative EMG level from 0 to 1 for each electrode. It uses only raw log power spectra (PSD). Use FIT CHECK once while the hand is relaxed if the application requires a fitting check. It has no role in the activity estimate. TAP and long-press state remain separate. A finger can stay down as muscle activity returns to rest.

## Start training

Use a Linux checkout with the original DATA/DATA_LONG_PRESS recordings and the participant split in claude_research_lp/models/contact_folds.json. Install a host C compiler and binutils. Clang with the ARM backend enables the Cortex-M4F size check. On Ubuntu use the build-essential, binutils and clang packages. From the project root run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation
```

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity) in the combined workstation.
On another machine use the printed network address. See [access and storage](README.md).
The isolated `--tap-only` mode serves just the TAP page.

1. Choose **Download reference V6** for the [bundled model](reference/LP_ACTIVITY.h). This works before training. To retrain, choose **Train from saved labels** for saved V3 through V5 PSD labels or **Auto-label & train** for a new dataset. The training pipeline ID remains lp-activity-v3 because features and targets are compatible. The workstation rejects old firmware downloads and requires LP_ACTIVITY_RUNTIME_VERSION 6. The default search uses 40 Optuna trials.
2. Check **Held-out results** against automatic PSD targets, then **Hold and release** and **Firmware replay** for independent pointer timing and quiet-window checks. Use **Train from saved labels** to repeat a search on the current PSD cache.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, metadata and Python model are available separately. Results live in the state directory under `lp_activity/`. Closing the browser leaves the job running.

FIT CHECK and activity training share a job lock. LP_ACTIVITY_WORKERS controls label processes and LP_ACTIVITY_THREADS controls LightGBM threads. Each defaults to at most eight. LP_ACTIVITY_TRIALS changes the initial search count.

## Firmware

Check the header used in the device build for `#define LP_ACTIVITY_RUNTIME_VERSION 6`. Earlier versions share the same function name. Use the same header in all translation units. Replace the old header with the [trained V6 header](reference/LP_ACTIVITY.h) or export a new one, then rebuild and flash the firmware.

Use the original five log power codes for each electrode from `p_core->emg_psd[0]` in [t_core](../firmware_templates/core_type_def.h). Check that `EMG_PSD_MEAN=0` if your firmware supports that option. Dividing by FFT bin counts compresses the level. Run **one** prediction per new EMG spectrum, before scaling any scores for BLE. The model expects about 46–50 EMG frames per second. Repeated IMU rows do not advance the history.

The following call sequence matches the workstation replay.

```c
#include "LP_ACTIVITY.h"

void activity_stream_started(void)
{
    lp_activity_reset();
}

void activity_on_emg(t_core *core, float out[3])
{
    lp_activity_predict_probabilities(core, out);
}
```

For a device test, record all three activity scores through rest, soft, medium and hard holds, and release. Mark the timing of each hold. Compare sustained levels separately from onset peaks. An average across electrodes can obscure strong local activity. Only raw PSD frames and their history allow replay of another model.

- Reset at stream start, after refitting the band or after a wearer change. Feed a second of relaxed EMG. The first 45 fresh frames on each electrode give zero. Keep reset and prediction in the same C file because the default state is local to the translation unit. For multiple streams use one `lp_activity_state_t` per stream, initialize with `lp_psd_reset(&state)`, then use `lp_activity_predict_with_state(&state, core, out)`.
- The local filter follows each new prediction halfway. It activates at 0.15. During an active response, it follows small decreases at 35% while the trailing median rise exceeds 2 dB. For a rapid drop, the instantaneous and trailing median rises must both be under 6 dB, with the median more than 3.5 dB below the slow average for two frames. Then the filter follows decreases immediately and clears residual levels under 0.15. The 0.06 lower activation threshold still applies on ordinary decreases.
- The smaller of the trailing three-frame median and slow average above the anchor drives sustained activity. After 12 active frames, a stable local response can support levels up to 0.22. After 92 consecutive active frames above 3 dB, freeze the resting histogram and anchor. Four additional frames build up to four frames of tolerance for brief dips. Live scores keep changing during this time. After a dip near rest, a return within 2.5 dB of the established level can bypass the upward jump check up to 14 dB. An abrupt contact change with the same signature could also pass. The training feature extractor runs without the prediction-dependent freeze.
- The shared adjustment blends local and median rise, with up to 1.6 dB of absolute correction. Quiet neighbors can reduce a local rise by up to 4 dB below 5 dB of rise. The limit decreases to 1 dB at 10 dB of rise. The maximum upward correction is 2 dB. Adjusted rises of 4, 7, 11, 15 and 24 dB correspond to 0.15, 0.38, 0.78, 0.91 and 1. The boost fades in from 3 to 5 dB of local rise.
- The [streaming code](activity_runtime.h) blocks clipped signals, implausible silence, suspicious interference and abrupt changes. A return to within 5 dB of the floor can pass the 11 dB jump check up to a jump of 14 dB. A blocked electrode cannot contribute to the shared correction. Two blocked electrodes mute all outputs. A zero can indicate signal rejection. The optional legacy fit-aware entry point remains available for compatibility.
- The host-only `LP_ACTIVITY_ARRAY_ONLY` API returns **base regression** scores from selected features in channel-major order. Streaming checks need all five raw bands and history. Use the core API to reproduce the on-device scores. Compile without fast-math and with `-ffp-contract=off`.

## Training

- Group recordings by the original study's filename aliases and deduplicate decompressed content before splitting. The groups approximate participants. Fold 0 stays outside feature selection, model fitting and Optuna. The legacy contact predictor is no longer used.
- Decode each log code E to power with `10^(E / 10000) - 1`. Compute dB using a 0.001 power offset. Ignore zone 0 in the level estimate. Combine zones 1–4 in dB with weights 1, 2, 2 and 1 divided by six. Constant gain shifts approximately cancel when the electrode floor is subtracted. The [repo's spectral study](../research/gesture/EMG_PSD_ROBUST_FEATURES.md) motivates within-electrode changes. Weighting and level calibration use development recordings.
- The offline reference excludes the first second, TABLE, LOOSE and DISCONNECTED. It masks near-silent or saturated observations, flat channels, fewer than 90 usable EMG frames and implausible floors outside −22 to +7 dB. These engineering checks cannot identify every bad contact. A centered three-frame median stays within continuous valid intervals. The fifth percentile of that smoothed level over the whole recording is the offline floor. Map rises of 3.5, 6.25, 9, 16 and 28 dB to 0, 0.15, 0.25, 0.60 and 1 with linear interpolation.
- The embedded path sees only current and past spectra. [The same C kernel](activity_psd.h) computes training inputs and runs in the shipped header. It interpolates dB from a small table, maintains a decaying half-dB histogram of trailing medians, and tracks a second floor that rises slowly after warmup. Features include individual band changes, recent levels relative to the floor, and short and longer moving averages. No channel identity, absolute power, pointer state or future frames enter the trees.
- Take one sample per 40 ms bin for LP and contact contexts, or 100 ms for TAP and SWIPE, with up to 512 samples per recording. Reserve half the 120,000 search slots for long-press protocols when available. Feature selection runs inside each participant fold.
- In MID_LONG_PRESS, STRONG_LONG_PRESS and LONG_PRESS recordings, give double training weight to five consecutive active samples spanning 120–240 ms on one electrode, counting only the fifth and subsequent qualifying samples. Also double the weight on quiet samples at or below 0.08 within five previous bins and 220 ms of activity. Break context at invalid channel labels, recording boundaries or gaps over 80 ms. Caches without timestamps receive ordinary sample weights.
- Optuna gives the original participant, weak, soft and rest objective 60% weight, sustained activity 22% and return to rest 18%. Each new component adds a threshold error penalty to RMSE. Available components are renormalized for custom datasets. Refit the winner on all usable development electrodes. Prompt timing and PointerState do not enter the model or label generation.
- Reserve 5,120 of the 20,480 flash bytes for code. Compile and check the full predictor before publishing. The host size is a proxy when ARM tools are unavailable. Check the final linked map with your board toolchain.

## V6 reference run

The 40-trial search read 2,431 files and removed 118 duplicates. Training used 679,899 channel samples from 1,922 development recordings. Of these samples, 2,588 met the sustained criterion and 1,140 met the return criterion. The exported model shares 86 trees and six selected PSD features across electrodes. See [validation.json](reference/validation.json) for the full report, toolchain, base model errors and V5 comparison.

The default Cortex-M4F predictor and reset used 18,574 bytes of code and constants including 14,104 bytes of tree data. Clang 19 measured 1,148 bytes of static state and a 408-byte stack frame. The larger compatibility wrapper measured 18,734 bytes. These estimates exclude the sensor core and caller.

### Replay on reserved participants

Fold 0 supplied 138,432 usable samples from ten participant groups. Base MAE was 0.0570 and RMSE was 0.1179 against automatic PSD targets. Only two groups contributed to each long-press protocol. The same fold has been inspected for earlier comparisons. No independent force measurements are available.

| Compiled activity score | V5 | V6 |
| --- | ---: | ---: |
| Sustained medium at 1.0–1.8 s | 41/53 | 42/53 |
| Sustained strong at 1.0–1.8 s | 36/48 | 36/48 |
| Sustained soft at 1.0–1.8 s | 20/49 | 21/49 |
| Steady medium and strong over the hold | 56/79 | 56/79 |
| Steady then all three quiet within 500 ms | 24/64 | 22/64 |
| Quiet windows with a brief response | 9/132 | 10/132 |
| Quiet windows with sustained activity | 2/127 | 2/127 |

Sustained windows use the median of the strongest electrode on every frame at a threshold of 0.15. Steady requires at least 90% of frames above or at that level from 500 ms after pointer-down to 100 ms before pointer-up. The steady check excludes missing edges or gaps longer than 100 ms. Follow-up requires another 500 ms before the next press or end of data. Quiet requires all channels below 0.15 twice within 65 ms. Delays in the UI only include successful pairs. The longest usable medium and strong episodes lasted 5.59 and 6.35 seconds.

### Separate firmware handler check

A separate diagnostic used the unchanged external pressure_release_v4.h identified by hash in the report. It simulated a confirmed start at pointer-down, holding the latest available scores between spectra at 225 Hz. Predictions were truncated to integer percentages. The handler tracks two electrodes. Its release condition differs from the all-channel quiet metric above. This replay includes shorter trials and stops at the next press or end of data.

| Outcome on 102 medium and strong trials | V5 | V6 |
| --- | ---: | ---: |
| Before pointer-up | 34 | 32 |
| From pointer-up through 500 ms | 30 | 35 |
| Later than 500 ms | 10 | 11 |
| No release observed | 28 | 24 |

Two early events moved into the 500 ms window and two previously timely releases moved later. Median observed delay after pointer-up was about 231 ms for both models. The recording clock and pointer transitions cannot establish physical release latency. Keep TAP as the only initiator. Validate with both bands before deployment.

### Stress checks

In simulated 60-second single-electrode holds, two frames returned to rest every 90 frames after five seconds. At +10 dB, V5 fell from 0.334 to 0.040 and V6 went from 0.615 to 0.612. At +12 dB, V5 fell from 0.512 to zero and V6 went from 0.790 to 0.789. These synthetic checks isolate two failure modes. The score-only band recordings cannot establish which one occurred on the device.

On 12 DISCONNECTED and nine TABLE splices, no frame reached 0.80 after the first second. DISCONNECTED reached 0.15 on 8.1% of frames. One or more electrodes can remain connected. Electrode permutation produced identical scores. Halving and doubling power changed mean absolute output by 0.0201 and 0.0155.

Run the checks from the repository root.

```bash
python -m pytest -q event_workstation/tests/test_activity_runtime.py
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h --stress
python -m event_workstation.activity_contact_replay event_workstation/reference/LP_ACTIVITY.h
```
