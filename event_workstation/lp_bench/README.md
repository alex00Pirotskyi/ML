# Mudra long-press bench

These diagnostics are isolated from the workstation's trainers, model downloads and release logic. No private recordings or firmware headers are included. Activity V6 and pressure release V6 have separate version numbers. FIT CHECK is for relaxed setup only. TAP owns button-down. Do not use cues, a pointer or activity scores as physical contact labels.

## Reproduce the field replay

Use Linux, a C99 compiler and the workstation requirements. Run from the repository root. Point H at the original 150 Hz pressure_release_v6.h. The harness checks its SHA-256 before compiling. The exact file should hash to d902752caf34e770723a3008320ffc689f22899c01b740cec3df15c9059f1687.

```bash
python -m pip install -r event_workstation/requirements.txt
H=/path/to/pressure_release_v6.h
D=/path/to/recordings
python -m event_workstation.lp_bench.events "$H" /tmp/lp-field \
  --session O previous "$D/Mudra_longPress_hpa5x18fg7.zip" \
  --session A candidate "$D/Mudra_longPress_hpajmui0py.zip" \
  --session B candidate "$D/Mudra_longPress_hpajrpic8k.zip" \
  --session M motion "$D/Mudra_longPress_hpajvmkwe1.zip"
```

Only the trials and samples CSVs are read. Each row advances the original release handler once. Reset before each cue, confirm on the second consecutive TAP ≥17/20 and stop at the first release. The start is inferred. Counters after the first decision are padded with zero. Scoring uses observed percentages, including repeats. Identical scores cannot identify a fresh spectrum. Trial IDs are the session prefix and one-based cue number.

The signed delay in events.csv is relative to the scheduled cue. Early means less than −300 ms and late means more than +400 ms. Timing medians and P90 exclude early releases, missed starts and unobserved releases. The latter are right-censored, so the reports cannot establish permanent lockup. Support uses two electrodes ≥25 on the 0–100 scale. Exclude 300 ms at both ends of the scheduled hold, compute a fraction per trial and average trials equally. The first low median diagnostic starts 100 ms before the release cue. Inspect delivery gaps and the raw trace before interpreting timing.

## Compare identical raw spectra

```bash
git show 06ef46f184642b2d2c71957448d0e4c7abd48e09:event_workstation/reference/LP_ACTIVITY.h > /tmp/lp-v5.h
python -m event_workstation.lp_bench.paired "$H" /tmp/lp-v5.h /tmp/lp-paired
python -m event_workstation.lp_bench.settling "$H" /tmp/lp-v5.h /tmp/lp-ramps.csv
python -m pytest -q event_workstation/tests/test_lp_bench.py
```

The paired replay pins both compiled headers by SHA. It uses deduplicated fold 0 files under DATA/DATA_LONG_PRESS. These participant groups were excluded from fitting but have been inspected in earlier evaluations. Stream each full recording through each predictor, truncate to integer percentages, then sample the latest available estimate causally at 150 Hz. Keep prediction history across trials. Reset only the handler at each simulated confirmed pointer-down and stop follow-up before the next press. Exclude starts in the first 1.3 seconds, holds under 400 ms and missing pointer ends. The forced starts mean TAP availability and missed starts are **unknown**. The starts and missed columns count simulated starts only. Timing windows use the pointer as reference. Duration bins are ≤2, (2,4] and >4 seconds. max_age_ms measures the oldest cached spectrum used in a trial. Measure quiet context separately. Movement is unspecified.

The ramp probe uses private copies of the two adapters to observe base and filtered levels. It asserts exact integer parity with the unmodified output for every frame. All three electrodes rise over 200 ms, hold until the decline starts and return over 0, 100, 200 or 400 ms. It simulates 50 fresh spectra/s and 150 handler updates/s. Compare first median crossings below 30 after the decline starts. Check the pre-decline columns because a base score may be below 30 throughout. Negative button times indicate early failures. These are synthetic tests.

## Capture an independent contact signal

The passive header needs integration into the firmware and a physical contact reference. It cannot obtain either from historical score logs. Use a single MCU microsecond clock, a separate synchronized contact switch or force reference, and an output sink with measured bandwidth. Do not use the cue as the switch. Verify the physical edge with an independent trace before the first session.

1. Generate the build header using the exact activity header being compiled and the firmware source commit. Rebuild it whenever either changes.
2. Define LP_BENCH_SINK(ptr, bytes) to copy a complete record immediately into a nonblocking queue. Serialize the callbacks, including interrupt producers. Do not pass stack pointers asynchronously. Use a wired or local sink with sufficient measured throughput. The binary format is little endian. Each ADC sample triplet consumes 24 bytes before transport. Do not assume the BLE debug channel has room.
3. Include lp_bench_build.h and lp_bench_capture.h. Keep one lp_bench_state per stream. Begin one file per trial with lp_bench_begin, timed from zero. Start the usual model with its normal reset and at least two seconds relaxed. Record independent initial contact and each edge with lp_bench_contact. Values are 0 apart, 1 closed, 2 uncertain. Record raw ADC triplets and IMU acceleration and gyro samples at acquisition with lp_bench_adc and lp_bench_imu.
4. Record each new original 3 × 5 log PSD with lp_bench_spectrum. Preserve the returned ID with the spectrum. Call lp_bench_predicted after every real inference, using the actual input ID and three float outputs. Do not invoke inference an extra time for debugging. Call lp_bench_update after every control update including idle, using the prediction ID actually consumed, three actual integer scores, Q20, the confirmed down edge, button state after the decision and reason on button-up (zero otherwise). Begin updates with the first valid prediction. Keep recording after physical release. End with lp_bench_end and flush the queue. Reset after each trial.
5. Preserve a separate manifest linking anonymous wearer, band, refit, session, hand, orientation, schedule block, firmware commit, handler hash, configured rates, gain and sensor scales to the file. Reject damaged or incomplete trials. Missing records, invalid references or clock reversal fail decoding. ADC and motion data are for analysis and do not enter the activity models.

```bash
python -m event_workstation.lp_bench.capture identify "$ACTIVITY_HEADER" "$FW_COMMIT" > lp_bench_build.h
python -m event_workstation.lp_bench.capture read "$H" /tmp/lp-v5.h trial.bin /tmp/lp-one
python -m event_workstation.lp_bench.plan 137 /tmp/lp-plan.csv
```

See example.c for a simulated call sequence. It has a fake switch and a desktop file sink. Observe existing firmware calls in production code. The fixture does not implement a driver or emit BLE packets.

The decoder saves ADC, IMU, contact, PSD, predictions, updates, paired score CSVs and a JSON summary. With one unambiguous open → closed → open trial and one confirmed start, it reports physical lift to the first observed median below 30 and to the actual button-up. The residual is reported only if button-up occurs at or after that score observation. An already-low score can predate physical lift. A negative button delay means premature release. Multiple starts and ambiguous transitions stay out of timed pairs. Inspect all starts, reason codes, mismatches, unused spectra, repeated inputs and measured update rates before scoring. If the actual rate differs from 150 Hz, the fixed replay is a diagnostic scenario. Actual recorded button timing remains separate.

### Collection design

The generated plan groups matched movements within orientation and effort. In each moving block, repeat the same path and speed. Start motion one second before the nominal release. For the maintained-contact condition stop movement 350 ms before the cue, then separate at the cue. For continuing motion, separate at the cue and move another 350 ms. For the apart control perform the same movement without touching. The effort on the control names the matched block only. Use the switch for labels in every case. Include stationary soft holds and at least five seconds of post-release rest. Break up the plan as needed and stop if uncomfortable.

Repeat across working bands, fits, sessions and wearers. Exclude faulty hardware from the main comparison and report it separately. Keep every session and refit of a given wearer in the same split. Reserve entire unseen wearers and a separate unseen-band check. Lock model selection on development data before opening the final test. Compare both models on the same inputs and confirmed starts. Count early, missed, unobserved, over-400 ms and apart-control false starts separately. Do not promote a model solely on support or median delay.
