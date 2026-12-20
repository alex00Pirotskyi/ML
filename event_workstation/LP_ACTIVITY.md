# Muscle activity · three-channel PSD

[Trained C header](reference/LP_ACTIVITY.h) · [Validation results](reference/validation.json) · [Previous PSD firmware](https://github.com/alex00Pirotskyi/ML/tree/4d3409df06cc600f600c85513d012fea1c77bbad/event_workstation)

V4 estimates relative EMG activity from 0 to 1 on each electrode. It uses raw log PSD codes throughout labeling, training and firmware inference. No waveform length (WL), Lean-lite, stored PSD mean or pointer input is required. It adds a PSD contact check and raises the score for sustained contractions. FIT CHECK can supply independent contact scores. Keep TAP and the long-press state machine separate. A finger can remain down while muscle activity falls back toward rest.

## Start training

Use a Linux checkout with the original DATA/DATA_LONG_PRESS recordings and the participant split in claude_research_lp/models/contact_folds.json. Install a host C compiler and binutils. Clang with the ARM backend enables the Cortex-M4F size check. On Ubuntu use the build-essential, binutils and clang packages. From the project root run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation
```

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity) in the combined workstation.
On another machine use the printed network address. See [access and storage](README.md).
The isolated `--tap-only` mode serves just the TAP page.

1. The [bundled header](reference/LP_ACTIVITY.h) is ready to use. To retrain, choose **Train from saved labels** for V3 PSD labels or **Auto-label & train** for a new dataset. The training pipeline ID remains lp-activity-v3 because features and targets are compatible. The workstation rejects old firmware downloads and requires LP_ACTIVITY_RUNTIME_VERSION 4. The default search uses 40 Optuna trials.
2. Check **Held-out results** against automatic PSD targets, then **Firmware replay** for independent pointer timing and quiet-window checks. Use **Train from saved labels** to repeat a search on the current PSD cache.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, metadata and Python model are available separately. Results live in the state directory under `lp_activity/`. Closing the browser leaves the job running.

FIT CHECK and activity training share a job lock. LP_ACTIVITY_WORKERS controls label processes and LP_ACTIVITY_THREADS controls LightGBM threads. Each defaults to at most eight. LP_ACTIVITY_TRIALS changes the initial search count.

## Firmware

Check the header included in the device build. Both V3 and V4 use `lp_activity_predict_probabilities`. V4 includes `#define LP_ACTIVITY_RUNTIME_VERSION 4`. If the macro is missing, replace that header with the [V4 reference](reference/LP_ACTIVITY.h) or export a new one from the updated workstation and rebuild the firmware. Updating the workstation alone leaves the device unchanged.

Use the original five log power codes for each electrode from `p_core->emg_psd[0]` in [t_core](../firmware_templates/core_type_def.h). Check that `EMG_PSD_MEAN=0` if your firmware supports that option. Dividing by FFT bin counts compresses the level. Run **one** prediction per new EMG spectrum, before scaling any scores for BLE. The model expects about 46–50 EMG frames per second. Repeated IMU rows do not advance the history.

Start with the built-in PSD checks. Keep FIT CHECK separate for logging, even when FIT_3CH is available. Its training masks active samples and a hard squeeze can produce very low FIT scores. The default call below matches the firmware replay.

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

For a device check, log all three activity and FIT scores during rest, soft and hard holds, release and a separate removal. Mark when contact actually changes. Compare the median of each channel during each hold as well as its onset peak. A three-channel mean can hide a strong local signal. A probability log can reveal a potential FIT veto, but only the original PSD frames can reproduce the streaming predictions.

The optional `lp_activity_predict_with_fit(core, fit, out)` adds an external veto. Use it only after checking that FIT stays reliable during hard holds and detects actual removal. Compute `fit_3ch_predict_probabilities(core, fit)` first and pass the three unscaled floats in [0, 1], where 1 means good contact. Choose one activity call per frame. Both modes use the same PSD checks and sustained level adjustment.

- Reset at stream start, after refitting the band or after a wearer change. Feed a second of relaxed EMG. The first 45 fresh frames on each electrode give zero. Keep reset and prediction in the same C file because the default state is local to the translation unit. For multiple streams use one `lp_activity_state_t` per stream, initialize with `lp_psd_reset(&state)`, then use `lp_activity_predict_with_state_and_fit(&state, core, fit, out)` or `lp_activity_predict_with_state(&state, core, out)`.
- With the optional veto, a fit score at or below 0.20, above 1 or nonfinite suppresses the electrode immediately. Three consecutive bad fit frames latch the fault. Two invalid electrodes suppress the entire band. A zero can mean a rejected reading, so keep the separate contact display.
- The [streaming code](activity_runtime.h) detects clipping, implausibly quiet signals, abrupt changes above 11 dB and steady interference with suspicious low or middle band energy. It freezes the affected baseline. A fault blocks for about one second. A latched fault also requires ten consecutive near-rest readings with fit at least 0.55 when provided. Reset after reattachment if the new baseline differs from the old one.
- At or below 0.15, a valid score is unchanged. Above 0.15 the firmware blends in a sustained level based on the lower of the trailing three-frame median and slow exponential average relative to the anchored floor. The blend reaches full strength at a base score of 0.30. Sustained rises of 6.25, 9, 12, 16 and 21 dB correspond to 0.15, 0.40, 0.75, 0.93 and 1. A rising level alone cannot turn a subthreshold base score into a response.
- The host-only `LP_ACTIVITY_ARRAY_ONLY` API returns **base regression** scores from selected features in channel-major order. Streaming checks need all five raw bands and history. Use the core API to reproduce the on-device scores. Compile without fast-math and with `-ffp-contract=off`.

## Training

- Group recordings by the original study's filename aliases and deduplicate decompressed content before splitting. The groups approximate participants. Fold 0 stays outside feature selection, model fitting and Optuna. The legacy contact predictor is no longer used.
- Decode each log code E to power with `10^(E / 10000) - 1`. Compute dB using a 0.001 power offset. Ignore zone 0 in the level estimate. Combine zones 1–4 in dB with weights 1, 2, 2 and 1 divided by six. Constant gain shifts approximately cancel when the electrode floor is subtracted. The [repo's spectral study](../research/gesture/EMG_PSD_ROBUST_FEATURES.md) motivates within-electrode changes. Weighting and level calibration use development recordings.
- The offline reference excludes the first second, TABLE, LOOSE and DISCONNECTED. It masks near-silent or saturated observations, flat channels, fewer than 90 usable EMG frames and implausible floors outside −22 to +7 dB. These engineering checks cannot identify every bad contact. A centered three-frame median stays within continuous valid intervals. The fifth percentile of that smoothed level over the whole recording is the offline floor. Map rises of 3.5, 6.25, 9, 16 and 28 dB to 0, 0.15, 0.25, 0.60 and 1 with linear interpolation.
- The embedded path sees only current and past spectra. [The same C kernel](activity_psd.h) computes training inputs and runs in the shipped header. It interpolates dB from a small table, maintains a decaying half-dB histogram of trailing medians, and tracks a second floor that rises slowly after warmup. Features include individual band changes, recent levels relative to the floor, and short and longer moving averages. No channel identity, absolute power, pointer state or future frames enter the trees.
- Sample one observation per 40 ms bin for LP and contact contexts and per 100 ms for TAP and SWIPE. Cap at 512 per recording. Mask each channel separately. Search on up to 120,000 development channel samples with feature selection inside each participant fold. Balance participant error, weak and soft sensitivity and quiet activity. Refit the chosen model on all usable development electrodes.
- The exporter reserves 4,096 bytes of the 20,480-byte flash budget for code. It verifies the model data, compiles the full predictor and checks the measured size. When ARM tools are unavailable the host size is a proxy. Verify the final linked firmware map on the device.

## Reference run

The 40-trial search read 2,431 files, removed 118 duplicates and used 679,899 development channel samples from 1,922 recordings. Ten of the 11 reserved groups supplied usable targets in 296 recordings. One shared 158-tree regressor uses 12 of 16 features per electrode. The Cortex-M4F object measured 17,786 bytes of code and constants including the 14,536-byte tree data. Clang 19 reported 1,124 bytes of static state and 416 bytes of stack for the standalone fit-aware wrapper. FIT_3CH itself is a separate optional model. This excludes the existing sensor core and calling application.

| Base regression against automatic PSD targets | Held-out result |
| --- | ---: |
| Labeled channel samples | 138,432 |
| Mean absolute error | 0.0575 |
| RMSE | 0.1177 |
| Constant predictor RMSE | 0.2832 |
| Recall for reference levels 0.15 to below 0.40 | 88.0% |
| Recall for active samples in soft recordings | 86.0% |
| Response on reference rest at or below 0.08 | 3.1% |

The V3 and V4 base regression trees are identical. Their prediction errors describe agreement with the offline reference before streaming adjustments. The same sensors supply both inputs and labels. The measured levels do not give physical grip force.

### Compiled header replay

A response requires two adjacent EMG frames at or above 0.15 on the same electrode, at most 65 ms apart. The 800 ms onset window starts 300 ms before pointer down. The late window spans 1.0–1.8 seconds into a press lasting at least 1.8 seconds. For each window the peak is the largest of those two-frame minimums, including windows below threshold. These replays use the built-in PSD checks without an external FIT model.

| Reserved recordings | V3 responses | V4 responses | V3 median peak | V4 median peak |
| --- | ---: | ---: | ---: | ---: |
| Soft onset | 47/49 | 47/49 | 0.49 | 0.61 |
| Soft late | 29/49 | 28/49 | 0.19 | 0.19 |
| Mid onset | 54/54 | 53/54 | 0.80 | 0.94 |
| Mid late | 51/53 | 43/53 | 0.51 | 0.95 |
| Strong onset | 49/49 | 48/49 | 0.66 | 0.94 |
| Strong late | 35/48 | 35/48 | 0.51 | 0.95 |
| Quiet | 10/132 | 10/132 | 0.02 | 0.02 |

The tighter contact checks can suppress true activity. Medium and strong peaks overlap in this small set with only two participant groups for each press protocol. Development recordings gave median late peaks of 0.17, 0.65 and 0.83 for soft, mid and strong presses. These are in-sample results. The reserved set was also inspected during development, so the comparison is exploratory.

### Loss of contact

We joined separate CONNECTED and off recordings for the same participant and orientation without resetting the firmware. DISCONNECTED means at least one electrode lost contact. TABLE has no wearer. The table reports the highest output among three channels after the first second.

| Simulated change | Files | Groups | V3 median | V4 median | V3 frames ≥0.80 | V4 frames ≥0.80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DISCONNECTED | 12 | 4 | 0.92 | 0.00 | 58.5% | 0.0% |
| TABLE | 9 | 1 | 0.95 | 0.00 | 88.8% | 0.0% |

After one second, 8.0% of DISCONNECTED frames still reached 0.15, compared with zero on TABLE. The tests simulate abrupt changes. Gradual lifting, shifting or poor skin contact can still cause false readings. Check a physical removal and reattachment, including during a hold, before deployment.

Run the checks from the repository root with the bundled header.

```bash
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h --stress
python -m event_workstation.activity_contact_replay event_workstation/reference/LP_ACTIVITY.h
```

Channel permutation preserved the outputs exactly. Half and double linear power changed the mean absolute output by 0.0079 and 0.0057 respectively. The gain simulation does not model every placement change.
