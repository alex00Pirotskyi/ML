# Horizontal wrist bends without finger gestures

These nine recordings are a **no-finger-gesture challenge** for the activity and release pipeline. Two wearers used the same band. One supplied six right-hand recordings and the other supplied three left-hand recordings. Hand and wearer are confounded. The recording protocol was horizontal. The sequence of wrist movements is uncertain, so there are no frame-level bend labels or known neutral intervals.

The recording app used the “Nothing” task. Both pointer state and trigger pressure stayed at zero throughout. The app reported zero missing and malformed packets and flagged the absence of repetitions, which is expected here. The captures have 6,248 rows spanning 85.47 seconds in total. Each file starts at its first recorded sample. Names, absolute timestamps, device and session identifiers, host paths and sidecars are excluded. Hand, sample index, relative monotonic time in microseconds, the gesture fields and all 126 sensor features are retained.

## Why these files are separate

A wrist bend can activate forearm muscles without finger contact. Keep these recordings outside the relaxed training pool, the RFE and Optuna searches, calibration, and the historical fold scores. They can test whether wrist-only activity resembles hold evidence. A high activity estimate alone cannot initiate a button-down. These recordings contain no intentional press or marked finger release, so they cannot measure release delay or tell us exactly which activity to suppress during a hold.

## V12 replay

Open **Bent wrist · no finger gestures** on the [V12 workstation](http://127.0.0.1:8765/muscle-activity/v12) with the bundled reference or a newly trained V12 run. The [replay](../replay.py) resets the compiled model for each file and uses the raw three-channel PSD before centering. Sample index counts packets, not spectra. Consecutive identical spectra are collapsed using the workstation's existing reader. The percentage denominator includes observed time after warmup with all three channels valid. Intervals over 60 ms are omitted and break continuous runs. The handler-rate picker does not affect this measurement.

| File | Valid seconds | Any channel ≥25 | At least two ≥25 | Longest with at least two ≥25 |
|---|---:|---:|---:|---:|
| [left_01](left_01.csv.gz) | 17.44 | 86.7% | 85.7% | 11.72 s |
| [left_02](left_02.csv.gz) | 9.30 | 5.5% | 0.0% | 0.00 s |
| [left_03](left_03.csv.gz) | 0.16 | 0.0% | 0.0% | 0.00 s |
| [right_01](right_01.csv.gz) | 7.62 | 41.4% | 12.6% | 0.46 s |
| [right_02](right_02.csv.gz) | 7.78 | 40.6% | 28.8% | 0.43 s |
| [right_03](right_03.csv.gz) | 8.06 | 9.7% | 0.0% | 0.00 s |
| [right_04](right_04.csv.gz) | 7.97 | 0.6% | 0.0% | 0.00 s |
| [right_05](right_05.csv.gz) | 9.52 | 23.6% | 15.9% | 0.73 s |
| [right_06](right_06.csv.gz) | 8.03 | 50.8% | 9.2% | 0.19 s |

The standout case is `left_01`. From about 4.22 to 15.94 seconds, at least two scores continuously reached 25. This means the support can persist even when the wearer reports no finger gesture. The run may include different pairs of electrodes. The shortest capture, `left_03`, offers just 0.16 seconds of valid time after warmup and should carry little weight in interpretation.

The [bundled report](../v12_reference/report.json) stores per-file results and checksums under `models.v12.bent_wrist`. The existing model and original comparison metrics are unchanged. From the repository root, run `python -m pytest -q event_workstation/tests/test_bent_wrist.py` to compile the bundled C header, replay all nine files and verify the result.

A complementary recording would start with a real finger press, then bend the wrist, release the fingers while keeping the wrist bent and finally straighten. Mark the finger release separately from the wrist movement. Pair these with true sustained presses at the same wrist angle to test both stuck releases and premature release.
