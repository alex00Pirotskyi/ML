# Legacy V7 muscle activity · three-channel PSD

For the default workstation, see [V9 training and export](activity_v9/README.md).

[Trained C header](reference/LP_ACTIVITY.h) · [Validation results](reference/validation.json) · [V6 rollback header](https://github.com/alex00Pirotskyi/ML/blob/e54a7ce01df238c78e8f597f80a1c6110bdfc19c/event_workstation/reference/LP_ACTIVITY.h) · [V5 rollback header](https://github.com/alex00Pirotskyi/ML/blob/06ef46f184642b2d2c71957448d0e4c7abd48e09/event_workstation/reference/LP_ACTIVITY.h)

V7 reports a continuous relative EMG level from 0 to 1 for each electrode. It uses only raw log power spectra (PSD). Use FIT CHECK once while the hand is relaxed if the application requires a fitting check. It has no role in the activity estimate. TAP and long-press state remain separate. A finger can stay down as muscle activity returns to rest.

## Start training

Use a Linux checkout with the original DATA/DATA_LONG_PRESS recordings and the participant split in claude_research_lp/models/contact_folds.json. Install a host C compiler and binutils. Clang with the ARM backend enables the Cortex-M4F size check. On Ubuntu use the build-essential, binutils and clang packages. From the project root run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation
```

Open [Muscle activity → Older versions → V7](http://127.0.0.1:8765/muscle-activity/v7) in the combined workstation.
On another machine use the printed network address. See [access and storage](README.md).
The isolated `--tap-only` mode serves just the TAP page.

1. Choose **Download reference V7** for the [bundled model](reference/LP_ACTIVITY.h). This works before training. To retrain, choose **Train V7 from saved labels** for saved V3 through V6 PSD labels or **Auto-label & train V7** for a new dataset. The training pipeline ID remains lp-activity-v3 because features and targets are compatible. The workstation rejects old firmware downloads and requires LP_ACTIVITY_RUNTIME_VERSION 7. The default search uses 40 Optuna trials.
2. Open **Hold and release replay** to select your trained V7 or the V5, V6 and V7 references. The reference results are available before training. The workstation automatically compiles and replays each new export on the reserved files from the label cache. Use **Exclude stale spectra** to see how gaps affect the result. Compare model counts only when the data and filter agree. **Held-out results** measures the base regression against the automatic PSD targets.
3. Download **LP_ACTIVITY.h**. The report, feature schema, RFE report, metadata and Python model are available separately. Results live in the state directory under `lp_activity/`. Closing the browser leaves the job running.

FIT CHECK and activity training share a job lock. LP_ACTIVITY_WORKERS controls label processes and LP_ACTIVITY_THREADS controls LightGBM threads. Each defaults to at most eight. LP_ACTIVITY_TRIALS changes the initial search count.

## Firmware

Check the header used in the device build for `#define LP_ACTIVITY_RUNTIME_VERSION 7`. Earlier versions share the same function name. Use the same header in all translation units. Replace the old header with the [trained V7 header](reference/LP_ACTIVITY.h) or export a new one, then rebuild and flash the firmware.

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
- V7 adds a bounded adjustment after the local model. It uses 65% fast and 35% slow rise above each channel's anchor, limited by the median across usable channels with zero for missing inputs. A fast rise of at least 8 dB on one channel and local evidence on another can support the weaker response. Its target starts at 2 dB, increases 0.14 per dB and is bounded by both 0.40 and six times the filtered local prediction. The correction follows 80% of increases and 26% of decreases per new spectrum. A local fast envelope more than 1 dB below slow with a median drop above 0.5 dB stops replenishment.
- When at least two spectra in a row show a median drop above 1.25 dB and a local drop above 0.75 dB, the score can fall faster. Attenuation starts above a 2.5 dB median drop with a local drop above 1 dB. As the remaining local level rises from 9 to 19 dB, progressively more of the score is retained. A simultaneous reduction in effort can look like release. Repeated spectra do not advance the filter. The adjustment cannot react to a physical release that leaves the PSD unchanged.
- The [streaming code](activity_runtime.h) blocks clipped signals, implausible silence, suspicious interference and abrupt changes. A return to within 5 dB of the floor can pass the 11 dB jump check up to a jump of 14 dB. A blocked electrode cannot contribute to the shared correction. Two blocked electrodes mute all outputs. A zero can indicate signal rejection. The optional legacy fit-aware entry point remains available for compatibility.
- The host-only `LP_ACTIVITY_ARRAY_ONLY` API returns **base regression** scores from selected features in channel-major order. Streaming checks need all five raw bands and history. Use the core API to reproduce the on-device scores. Compile without fast-math and with `-ffp-contract=off`.

## Training

- Group recordings by the original study's filename aliases and deduplicate decompressed content before splitting. The groups approximate participants. Fold 0 stays outside feature selection, model fitting and Optuna. The legacy contact predictor is no longer used.
- Decode each log code E to power with `10^(E / 10000) - 1`. Compute dB using a 0.001 power offset. Ignore zone 0 in the level estimate. Combine zones 1–4 in dB with weights 1, 2, 2 and 1 divided by six. Constant gain shifts approximately cancel when the electrode floor is subtracted. The [repo's spectral study](../research/gesture/EMG_PSD_ROBUST_FEATURES.md) motivates within-electrode changes. Weighting and level calibration use development recordings.
- The offline reference excludes the first second, TABLE, LOOSE and DISCONNECTED. It masks near-silent or saturated observations, flat channels, fewer than 90 usable EMG frames and implausible floors outside −22 to +7 dB. These engineering checks cannot identify every bad contact. A centered three-frame median stays within continuous valid intervals. The fifth percentile of that smoothed level over the whole recording is the offline floor. Map rises of 3.5, 6.25, 9, 16 and 28 dB to 0, 0.15, 0.25, 0.60 and 1 with linear interpolation.
- The embedded path sees only current and past spectra. [The same C kernel](activity_psd.h) computes training inputs and runs in the shipped header. It interpolates dB from a small table, maintains a decaying half-dB histogram of trailing medians, and tracks a second floor that rises slowly after warmup. Features include individual band changes, recent levels relative to the floor, and short and longer moving averages. No channel identity, absolute power, pointer state or future frames enter the trees.
- Take one sample per 40 ms bin for LP and contact contexts, or 100 ms for TAP and SWIPE, with up to 512 samples per recording. Reserve half the 120,000 search slots for long-press protocols when available. Feature selection runs inside each participant fold.
- In MID_LONG_PRESS, STRONG_LONG_PRESS, LONG_PRESS and DRAG_AND_DROP recordings, give triple training weight to five consecutive active samples spanning 120–240 ms on one electrode, counting only the fifth and subsequent qualifying samples. Give four times the weight on quiet samples at or below 0.08 within five previous bins and 220 ms of activity. Break context at invalid channel labels, recording boundaries or gaps over 80 ms. Caches without timestamps receive ordinary sample weights.
- Optuna gives the original participant, weak, soft and rest objective 44% weight, sustained activity 28% and return to rest 28%. The active penalty counts scores below 0.15. The quiet penalty counts scores of at least 0.11, which reach 11 after percentage truncation. Available components are renormalized for custom datasets. Refit the winner on all usable development electrodes. Prompt timing and PointerState do not enter the model or label generation.
- Reserve 6,656 of the 20,480 flash bytes for code. Compile and check the full predictor before publishing. The host size is a proxy when ARM tools are unavailable. Check the final linked map with your board toolchain.

## Release replay

The [event simulation](activity_events.py) uses the V6 **release handler** rules for every **activity model**. Each pointer interval of at least 400 ms after 1.3 s warmup simulates one confirmed start. The most recent PSD score is held at 150 Hz and truncated to 0–100. After 100 ms, at least seven of the last 13 updates need two channels at 25 or higher. Firm evidence accumulates at a median of 60 and decays below it. Four consecutive updates with all channels at most 10 or with firm evidence and median below 30 cause release. The alternate path needs 23 accumulated low votes below 25. The simulation stops at the first release, the next pointer-down or the end of the recording.

The window runs from 300 ms before pointer-up through 400 ms after. The table separates earlier releases, later releases and trials where no release was observed. The stricter 0–400 ms count excludes all releases before pointer-up. Median and p90 include only observed releases inside the window or later. A negative offset means the handler released before pointer-up. The clean subset excludes trials with any spectrum older than 100 ms. Drag-and-drop is the available motion protocol. Neither physical finger contact nor a real TAP start is recorded. The separate single-electrode report can look good even when two-channel support fails.

## V7 reference run

This is a device test candidate. The 40-trial run processed 2,431 files and removed 118 duplicates. The final regressor used 679,899 electrode samples from 1,922 development recordings and shared 34 trees across the three channels. Of the 3,430 sustained and 1,811 return samples given extra weight, 842 and 671 respectively came from drag-and-drop.

The PSD-only prediction and reset compiled to 15,782 bytes of Cortex-M4F code and constants, 1,172 bytes of static RAM and a 472-byte stack frame with Clang at -Os and floating-point contraction off. The compatibility entry point with the optional fit input compiled to 16,038 bytes. The host array parity check covered 2,048 rows and the largest absolute error was below 0.000001.

The workstation defaults to excluding stale spectra. The following counts use that filter on the same recordings for all three headers. Each effort group and the drag-and-drop protocol have only two held-out participant groups.

| Protocol | Model | Within window | 0–400 ms | Early | Late | Unobserved | Median offset | P90 offset |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium + strong | V5 | 29/81 | 21 | 51 | 1 | 0 | +86 ms | +284 ms |
| Medium + strong | V6 | 29/81 | 22 | 47 | 4 | 1 | +126 ms | +400 ms |
| Medium + strong | V7 | 34/81 | 18 | 43 | 4 | 0 | +41 ms | +420 ms |
| Drag-and-drop | V5 | 49/140 | 36 | 91 | 0 | 0 | +63 ms | +270 ms |
| Drag-and-drop | V6 | 47/140 | 36 | 90 | 3 | 0 | +103 ms | +308 ms |
| Drag-and-drop | V7 | 52/140 | 19 | 85 | 3 | 0 | −24 ms | +306 ms |

**Use V7 for an A/B test.** More releases fell in the broad window, but fewer came between pointer-up and +400 ms. In particular, the drag-and-drop median moved before pointer-up. Earlier scores can reflect either faster detection or a premature release. The release tail for medium and strong holds did not improve. Keep the working baseline available until an on-band comparison confirms the tradeoff.

Including stale trials, V7 retained all 39 medium/strong and all 48 drag-and-drop releases that V6 placed within the window. Totals rose to 46/102 and 53/143. Among the 51 drag-and-drop trials with a timed release under both models, the median paired change was 80 ms earlier. The slowest releases remain an issue. Some recovered holds became late releases. Soft holds remain especially difficult with only 4/49 in the window. Fold 0 was excluded from fitting and Optuna, but its replay results were reviewed during development. These are engineering comparisons on a small sample.

The replay rules matched the external V6 C handler on the recorded start and score streams for 78 triggered field trials. Those logs have no raw PSD and cannot validate V7's new predictions. For a device comparison, keep the same release handler, band and fit. Test repeated medium and strong holds while still, swiping and moving the wrist. Keep moving during finger separation and check both early drops and delayed release. TAP remains the only initiator.

The synthetic tests exercise six 60-second holds with unequal channel levels and brief dips. All six held through the simulated contraction and released 120–160 ms into a 200 ms fall. These inputs isolate filter behavior. In 12 disconnected and nine table splices, no score reached 0.80 after the first second. Disconnected recordings reached 0.15 on 8.1% of frames. Some electrodes may still be connected.

Run the checks from the repository root.

```bash
python -m pytest -q event_workstation/tests/test_activity_runtime.py event_workstation/tests/test_activity_events.py
python -m event_workstation.activity_replay event_workstation/reference/LP_ACTIVITY.h --stress
python -m event_workstation.activity_contact_replay event_workstation/reference/LP_ACTIVITY.h
```
