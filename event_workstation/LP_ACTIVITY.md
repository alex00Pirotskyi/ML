# Muscle activity · three-channel PSD

[Trained C header](reference/LP_ACTIVITY.h) · [Validation results](reference/validation.json) · [Previous WL-based version](https://github.com/alex00Pirotskyi/ML/tree/1baa92999f0f7dba4b84da4dd9f7fefdebd110cc/event_workstation)

V3 estimates relative EMG activity from 0 to 1 on each electrode. It uses raw log PSD codes throughout labeling, training and firmware inference. No waveform length (WL), Lean-lite, stored PSD mean or pointer input is required. Keep TAP, contact quality and the long-press state machine separate. A finger can remain down while muscle activity falls back toward rest.

## Start training

Use a Linux checkout with the original DATA/DATA_LONG_PRESS recordings and the participant split in claude_research_lp/models/contact_folds.json. Install a host C compiler and binutils. Clang with the ARM backend enables the Cortex-M4F size check. On Ubuntu use the build-essential, binutils and clang packages. From the project root run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation --host 0.0.0.0 --port 8769
```

Open `http://YOUR_SERVER_IP:8769/muscle-activity` on a trusted network and enter the token printed in the terminal. For local-only access omit the host flag and use [localhost](http://127.0.0.1:8769/muscle-activity). The isolated TAP mode does not serve this page.

1. Choose **Auto-label & train** after upgrading. V1/V2 caches stay on disk. The workstation rejects them for PSD training and download. The default run uses 40 Optuna trials.
2. Check **Held-out results** against automatic PSD targets, then **Firmware replay** for independent pointer timing and quiet-window checks. Use **Train from saved labels** to repeat a search on the current PSD cache.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, metadata and Python model are available separately. Results live in the state directory under `lp_activity/`. Closing the browser leaves the job running.

FIT CHECK and activity training share a job lock. LP_ACTIVITY_WORKERS controls label processes and LP_ACTIVITY_THREADS controls LightGBM threads. Each defaults to at most eight. LP_ACTIVITY_TRIALS changes the initial search count.

## Firmware

Use the original five log power codes for each of the three electrodes in `p_core->emg_psd[0]` from [t_core](../firmware_templates/core_type_def.h). Call the predictor once per fresh EMG spectrum, **before any mean subtraction**. Intermediate IMU rows with identical spectra do not advance the history. The model does not need consecutive 225 Hz IMU samples. It assumes EMG updates near 46–50 Hz.

```c
#include "LP_ACTIVITY.h"

void activity_stream_started(void)
{
    lp_activity_reset();
}

void activity_on_emg(const t_core *core, float out[3])
{
    lp_activity_predict_probabilities(core, out);
}
```

Keep both functions in the same C file since the convenience state is local to that translation unit. Reset when the stream starts, the wearer changes or the band is reattached. Feed relaxed frames during the first second and ignore their output. Use your contact check to ignore invalid electrodes. After a contact interruption, reset and establish a new baseline. For multiple streams, allocate one `lp_activity_state_t` per stream, initialize with `lp_psd_reset(&state)` and call `lp_activity_predict_with_state(&state, core, out)`.

The alias `lp_activity_predict_activity` returns the same levels. Check for finite outputs before scaling by 100. The 0.15 threshold is a diagnostic setting. Display the continuous levels. A change in placement during a stream, a prolonged contraction without a quiet baseline or poor contact can bias the values. No physical grip-force calibration was available.

For host tests, define `LP_ACTIVITY_ARRAY_ONLY` and supply precomputed features as CH1, CH2, CH3 in channel-major order. Use LP_ACTIVITY_SCALAR_INPUTS per electrode and LP_ACTIVITY_ARRAY_INPUTS in total. The array API returns 0 and writes NaNs on invalid input. Compile without fast-math and with `-ffp-contract=off`.

## How V3 works

- Group recordings by the original study's filename aliases and deduplicate decompressed content before splitting. The groups approximate participants. Fold 0 stays outside feature selection, model fitting and Optuna. The legacy contact predictor is no longer used.
- Decode each log code E to power with `10^(E / 10000) - 1`. Compute dB using a 0.001 power offset. Ignore zone 0 in the level estimate. Combine zones 1–4 in dB with weights 1, 2, 2 and 1 divided by six. Constant gain shifts approximately cancel when the electrode floor is subtracted. The [repo's spectral study](../research/gesture/EMG_PSD_ROBUST_FEATURES.md) motivates within-electrode changes. Weighting and level calibration use development recordings.
- The offline reference excludes the first second, TABLE, LOOSE and DISCONNECTED. It masks near-silent or saturated observations, flat channels, fewer than 90 usable EMG frames and implausible floors outside −22 to +7 dB. These engineering checks cannot identify every bad contact. A centered three-frame median stays within continuous valid intervals. The fifth percentile of that smoothed level over the whole recording is the offline floor. Map rises of 3.5, 6.25, 9, 16 and 28 dB to 0, 0.15, 0.25, 0.60 and 1 with linear interpolation.
- The embedded path sees only current and past spectra. [The same C kernel](activity_psd.h) computes training inputs and runs in the shipped header. It interpolates dB from a small table, maintains a decaying half-dB histogram of trailing medians, and tracks a second floor that rises slowly after warmup. Features include individual band changes, recent levels relative to the floor, and short and longer moving averages. No channel identity, absolute power, pointer state or future frames enter the trees.
- Sample one observation per 40 ms bin for LP and contact contexts and per 100 ms for TAP and SWIPE. Cap at 512 per recording. Mask each channel separately. Search on up to 120,000 development channel samples with feature selection inside each participant fold. Balance participant error, weak and soft sensitivity and quiet activity. Refit the chosen model on all usable development electrodes.
- The exporter reserves 4,096 bytes of the 20,480-byte flash budget for code. It verifies the model data, compiles the full predictor and checks the measured size. When ARM tools are unavailable the host size is a proxy. Verify the final linked firmware map on the device.

## Reference run

The 40-trial search read 2,431 files, removed 118 duplicates and used 679,899 development channel samples from 1,922 recordings. Ten of the 11 reserved groups supplied usable targets in 296 recordings. One shared 158-tree regressor uses 12 of 16 features per electrode. The Cortex-M4F object measured 16,258 bytes of code and constants including the 14,536-byte tree data. Clang 19 reported 1,016 bytes of static state and 340 bytes of stack for the standalone test wrapper. This excludes the existing sensor core and calling application.

| Measure against automatic PSD targets | Held-out result |
| --- | ---: |
| Labeled channel samples | 138,432 |
| Mean absolute error | 0.0575 |
| RMSE | 0.1177 |
| Constant predictor RMSE | 0.2832 |
| Recall for reference levels 0.15 to below 0.40 | 88.0% |
| Recall for active samples in soft recordings | 86.0% |
| Response on reference rest at or below 0.08 | 3.1% |

Strong signals are compressed. At reference levels of at least 0.60, mean output was 0.61 against a mean reference of 0.76. The labels come from the same sensor, so these errors quantify agreement with the offline PSD estimate. V2 used different labels. Compare versions on the same pointer and quiet windows below.

### Matched pointer and quiet windows

A response requires two adjacent EMG frames at or above 0.15 on the same electrode, no more than 65 ms apart. The 800 ms onset window begins 300 ms before pointer down. The late window spans 1.0–1.8 seconds into a press that lasts at least 1.8 seconds. Quiet windows are consecutive 800 ms intervals of CONNECTED recordings. These checks do not mask contacts. Lower counts are preferable for quiet windows.

| Protocol | V2 with WL, development | V3 PSD, development | V2 with WL, reserved | V3 PSD, reserved |
| --- | ---: | ---: | ---: | ---: |
| Soft onset | 193/206 | 200/206 | 49/49 | 47/49 |
| Soft late | 86/190 | 105/190 | 35/49 | 29/49 |
| Mid onset | 253/253 | 252/253 | 54/54 | 54/54 |
| Mid late | 199/243 | 214/243 | 48/53 | 51/53 |
| Strong onset | 102/102 | 102/102 | 49/49 | 49/49 |
| Strong late | 101/102 | 101/102 | 45/48 | 35/48 |
| Quiet | 23/297 | 25/297 | 6/132 | 10/132 |

Development results use four out-of-fold refits per version. Each uses the selected search parameters, that fold's feature selection and all valid samples in the three other development folds. Hyperparameters were chosen using these folds. Each version used its own automatic targets. The development soft windows cover ten participant groups. Median V3 two-frame peaks for quiet, soft, mid and strong onsets were 0.037, 0.573, 0.698 and 0.923.

The reserved replay uses the actual C headers. Only two groups supplied the seven soft recordings, and four groups supplied the quiet windows. The same reserved participants were examined during iteration. This is an exploratory comparison. V3 gave more soft responses on development recordings but fewer in the reserved set. In the reserved set, median mid onset exceeded strong onset (0.80 vs 0.66). Do not treat scores as comparable force measurements across people. Verify soft, mid, strong and quiet activity after several band placements on new wearers.

To replay the bundled header from the repository root, run

```bash
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h --stress
```

C and Python agreed within 0.00000059 across 47,436 EMG frames from 33 reserved recordings. Permuting electrodes permuted the outputs exactly. Simulating half and double linear power changed the score by 0.0030 and 0.0018 on average. These simulations test a constant gain change. They do not model all effects of shifting the band or losing contact.
