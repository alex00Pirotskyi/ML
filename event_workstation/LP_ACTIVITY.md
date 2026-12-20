# Muscle activity · three-channel PSD

[Trained C header](reference/LP_ACTIVITY.h) · [Validation results](reference/validation.json) · [Previous PSD firmware](https://github.com/alex00Pirotskyi/ML/tree/545a95a2008cd93951d3fa638ddcce6fa6ffd235/event_workstation)

V5 reports a continuous relative EMG level from 0 to 1 for each electrode. It uses only raw log power spectra (PSD). Use FIT CHECK once while the hand is relaxed if the application requires a fitting check. It has no role in the activity estimate. TAP and long-press state remain separate. A finger can stay down as muscle activity returns to rest.

## Start training

Use a Linux checkout with the original DATA/DATA_LONG_PRESS recordings and the participant split in claude_research_lp/models/contact_folds.json. Install a host C compiler and binutils. Clang with the ARM backend enables the Cortex-M4F size check. On Ubuntu use the build-essential, binutils and clang packages. From the project root run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation
```

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity) in the combined workstation.
On another machine use the printed network address. See [access and storage](README.md).
The isolated `--tap-only` mode serves just the TAP page.

1. The [bundled header](reference/LP_ACTIVITY.h) is ready to use. To retrain, choose **Train from saved labels** for saved V3 or V4 PSD labels or **Auto-label & train** for a new dataset. The training pipeline ID remains lp-activity-v3 because features and targets are compatible. The workstation rejects old firmware downloads and requires LP_ACTIVITY_RUNTIME_VERSION 5. The default search uses 40 Optuna trials.
2. Check **Held-out results** against automatic PSD targets, then **Firmware replay** for independent pointer timing and quiet-window checks. Use **Train from saved labels** to repeat a search on the current PSD cache.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, metadata and Python model are available separately. Results live in the state directory under `lp_activity/`. Closing the browser leaves the job running.

FIT CHECK and activity training share a job lock. LP_ACTIVITY_WORKERS controls label processes and LP_ACTIVITY_THREADS controls LightGBM threads. Each defaults to at most eight. LP_ACTIVITY_TRIALS changes the initial search count.

## Firmware

Check the header used in the device build for `#define LP_ACTIVITY_RUNTIME_VERSION 5`. Earlier versions share the same function name. Replace the old header with the [trained V5 header](reference/LP_ACTIVITY.h) or export a new one, then rebuild and flash the firmware.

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

- Reset at stream start, after refitting the band or after a wearer change. Feed a second of relaxed EMG. The first 45 fresh frames on each electrode give zero. Keep reset and prediction in the same C file because the default state is local to the translation unit. For multiple streams use one `lp_activity_state_t` per stream, initialize with `lp_psd_reset(&state)`, then use `lp_activity_predict_with_state_and_fit(&state, core, fit, out)` or `lp_activity_predict_with_state(&state, core, out)`.
- Each new spectrum updates the filtered local regression score halfway toward its current prediction. The sustained adjustment starts when the filtered score reaches 0.15. It fades as the score drops and ends at 0.06. A quiet electrode cannot be activated by its neighbors.
- The rise is the lower of a trailing three-frame median and a slow exponential average, relative to the anchored floor. After 92 consecutive active frames with more than 3 dB of rise, the live estimator pauses the resting histogram and anchor. The envelopes keep updating. On release the histogram resumes. Base feature extraction for training runs without this prediction-dependent pause.
- While all three channels are available, the firmware averages the local rise and the median rise. A bounded correction uses the median slow power relative to −14 dB and contributes at most 1.6 dB. The combined change stays within −4 to +2 dB of the local rise. The adjusted rises of 4, 7, 11, 15 and 24 dB map to 0.15, 0.38, 0.78, 0.91 and 1. The boost fades in from 3 to 5 dB of local rise.
- The [streaming code](activity_runtime.h) blocks clipped signals, implausible silence, suspicious interference and abrupt changes. A return to within 5 dB of the floor can pass the 11 dB jump check up to a jump of 14 dB. A blocked electrode cannot contribute to the shared correction. Two blocked electrodes mute all outputs. A zero can indicate signal rejection. The optional legacy fit-aware entry point remains available for compatibility.
- The host-only `LP_ACTIVITY_ARRAY_ONLY` API returns **base regression** scores from selected features in channel-major order. Streaming checks need all five raw bands and history. Use the core API to reproduce the on-device scores. Compile without fast-math and with `-ffp-contract=off`.

## Training

- Group recordings by the original study's filename aliases and deduplicate decompressed content before splitting. The groups approximate participants. Fold 0 stays outside feature selection, model fitting and Optuna. The legacy contact predictor is no longer used.
- Decode each log code E to power with `10^(E / 10000) - 1`. Compute dB using a 0.001 power offset. Ignore zone 0 in the level estimate. Combine zones 1–4 in dB with weights 1, 2, 2 and 1 divided by six. Constant gain shifts approximately cancel when the electrode floor is subtracted. The [repo's spectral study](../research/gesture/EMG_PSD_ROBUST_FEATURES.md) motivates within-electrode changes. Weighting and level calibration use development recordings.
- The offline reference excludes the first second, TABLE, LOOSE and DISCONNECTED. It masks near-silent or saturated observations, flat channels, fewer than 90 usable EMG frames and implausible floors outside −22 to +7 dB. These engineering checks cannot identify every bad contact. A centered three-frame median stays within continuous valid intervals. The fifth percentile of that smoothed level over the whole recording is the offline floor. Map rises of 3.5, 6.25, 9, 16 and 28 dB to 0, 0.15, 0.25, 0.60 and 1 with linear interpolation.
- The embedded path sees only current and past spectra. [The same C kernel](activity_psd.h) computes training inputs and runs in the shipped header. It interpolates dB from a small table, maintains a decaying half-dB histogram of trailing medians, and tracks a second floor that rises slowly after warmup. Features include individual band changes, recent levels relative to the floor, and short and longer moving averages. No channel identity, absolute power, pointer state or future frames enter the trees.
- Sample one observation per 40 ms bin for LP and contact contexts and per 100 ms for TAP and SWIPE. Cap at 512 per recording. Mask each channel separately. Search on up to 120,000 development channel samples with feature selection inside each participant fold. Balance participant error, weak and soft sensitivity and quiet activity. Refit the chosen model on all usable development electrodes.
- The exporter reserves 4,096 bytes of the 20,480-byte flash budget for code. It verifies the model data, compiles the full predictor and checks the measured size. When ARM tools are unavailable the host size is a proxy. Verify the final linked firmware map on the device.

## Reference run

The 40-trial search read 2,431 files, removed 118 duplicates and used 679,899 development channel samples from 1,922 recordings. Ten of the 11 reserved groups supplied usable targets in 296 recordings. One shared 158-tree regressor uses 12 of 16 features per electrode. The default PSD-only Cortex-M4F wrapper used 18,362 bytes of code and constants including the 14,536-byte tree data. Clang 19 reported 1,136 bytes of static state and 432 bytes of stack. The separate export budget check compiles the larger compatibility wrapper at 18,582 bytes. This excludes the existing sensor core and calling application.

| Base regression against automatic PSD targets | Held-out result |
| --- | ---: |
| Labeled channel samples | 138,432 |
| Mean absolute error | 0.0575 |
| RMSE | 0.1177 |
| Constant predictor RMSE | 0.2832 |
| Recall for reference levels 0.15 to below 0.40 | 88.0% |
| Recall for active samples in soft recordings | 86.0% |
| Response on reference rest at or below 0.08 | 3.1% |

V5 uses the same 158 base trees as V4. The sample metrics above measure the base regression before streaming adjustments. The same sensors supply both inputs and targets. The activity score does not measure grip force.

### Compiled firmware replay

The onset test requires two adjacent frames at or above 0.15 on one electrode, at most 65 ms apart, from 300 ms before to 500 ms after pointer down. A hold spans 1.0 to 1.8 seconds after pointer down. Its level is the median over time of the strongest electrode at each frame. A sustained response requires that level to reach 0.15. We report the median of those levels over all eligible holds, including misses. Windows need a pair within 65 ms, samples within 150 ms of both edges and no gap exceeding 100 ms. This excluded five quiet windows and no late holds.

| Reserved protocol | V4 sustained | V5 sustained | V4 typical level | V5 typical level | V5 onset response |
| --- | ---: | ---: | ---: | ---: | ---: |
| Soft | 19/49 | 20/49 | 0.056 | 0.067 | 47/49 |
| Medium | 41/53 | 41/53 | 0.897 | 0.838 | 53/54 |
| Strong | 33/48 | 36/48 | 0.904 | 0.887 | 48/49 |
| Quiet | 2/127 | 2/127 | 0.006 | 0.006 | — |

Only two participant groups contributed to each press protocol. Fold 0 was excluded from model fitting, but we inspected these results when comparing streaming adjustments. Medium and strong still overlap. Soft onsets are much easier to detect than sustained soft activity. In a separate synthetic test, a 15 dB rise across all electrodes lasted about 76 seconds. V4 fell to approximately 0.03 as the histogram adapted. V5 remained near 0.91, then fell below 0.15 after release.

### Signal loss and gain

With simulated abrupt changes from CONNECTED to a separate recording, no frame reached 0.80 after the first second on 12 DISCONNECTED recordings from four groups or nine TABLE recordings from one group. Scores reached 0.15 on 8.1% of DISCONNECTED frames and zero TABLE frames. DISCONNECTED may mean only one electrode lost contact. These tests cannot establish robustness to gradual changes in contact.

Permuting the electrodes preserved scores exactly. Halving and doubling linear power changed mean absolute output by 0.0210 and 0.0159 respectively. V4 changed by 0.0079 and 0.0057. The shared calibration in V5 is more sensitive to gain. Verify representative placements on hardware.

Run the checks from the repository root.

```bash
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h --stress
python -m event_workstation.activity_contact_replay event_workstation/reference/LP_ACTIVITY.h
```
