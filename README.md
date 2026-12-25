# ML

Python utilities for gesture dataset validation, organization, PSD processing, and model export.

## Gesture workstation

In your Linux checkout with the Python environment activated, run the install command once. After that, run `make` each time you want to update and restart the workstation.

```bash
python -m pip install -r event_workstation/requirements.txt
make
```

`make` pulls the current branch from origin with a fast-forward only. A failed pull leaves the server running. It stops all workstation servers launched by this user from this checkout, including a separate TAP server, and starts one combined server in the background on port 8765. Detached training jobs are left alone. Wait for **Workstation ready**. From Windows, use the V11.1 link labeled **Open from another computer**. A browser on Windows treats `127.0.0.1` as the Windows machine itself.

If the first update printed **Started: TAP F1 pipeline**, the old Makefile was already running when Git downloaded the new one. Run `make workstation` once in the updated checkout. Future starts need only `make`. The `make status` and `make stop` commands apply to training jobs. Check that you want to stop every listed training job before running `make stop`.

- Use `make stop-workstation` to stop the web servers without restarting.
- Use `tail -f logs/workstation.log` to watch the server log.
- Use `make PULL=0` to restart without updating or `make PORT=8767` to change the port.
- Use `python -m event_workstation` for a foreground server. `make train` still starts TAP training.

Open [the workstation](http://127.0.0.1:8765/) on the server or use the network
address printed at startup from another machine. Access is open by default.
Anyone who can reach the port can view recordings, edit labels and run training.
Choose **TAP** for binary contact review and training, **Muscle activity** for
three-channel PSD regression or binary classification, and **Fit check** for electrode contact quality.
[Train and compare](http://127.0.0.1:8765/muscle-activity/compare) runs both models on identical file folds.
See [setup, existing reviews and remote access](event_workstation/README.md).

## Automatically commit CSV files as `.csv.gz`

Enable the repository's Git hook **once per local clone**:

```bash
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
```

Then use ordinary Git commands:

```bash
git add .
git commit -m "Add recordings"
git push
```

The pre-commit hook automatically replaces **staged** `*.csv` entries with
losslessly compressed `*.csv.gz` files in the commit. Original `.csv` files
remain on your disk; no uncompressed CSV data is included in the new commit.
It also works for CSVs in nested folders and files with spaces in their names.
The archives have deterministic contents (gzip timestamp set to zero).
Already compressed `.csv.gz` files are left as-is. Python 3 is required.

To read compressed CSVs directly:

```python
import pandas as pd

df = pd.read_csv("DATA/recording.csv.gz")
```

**Important:** Git does not automatically commit new, untracked files or push
commits. You still run `git add`, `git commit`, and `git push`; the hook takes
care of compression during `git commit`. Hooks are local Git configuration,
so the one-time setup must be done separately on each clone. If you bypass or
do not enable the hook, raw CSV files can be committed normally.

The existing `valid.py`, `org.py`, and `psd_mean.py` currently expect plain
`.csv` files, so keep or decompress local CSVs when using those scripts.
For archives approaching 100 MB each, use Git LFS instead of regular Git.

### Faster compression

The pre-commit hook processes CSVs in parallel (80% of detected logical CPU cores by default, rounded), uses
fast gzip level 3 instead of level 9, and stages thousands of archives with
batched Git operations. To adjust speed vs archive size for one commit:

```bash
CSV_GZIP_WORKERS=12 CSV_GZIP_LEVEL=1 git commit -m "Update recordings"
```

Set `CSV_GZIP_LEVEL=9` for the smallest archives (slower), or keep level 3
for a balance of size and speed. Git reads the exact **staged** CSV contents,
so edits made after `git add` do not silently affect the compressed commit.
If you update the hook while a commit is already running, that running commit
still uses the old hook; the replacement takes effect on the next attempt.

## TAP model: `make train`

```bash
make train      # labels -> no WL -> inputs (+ augmentation) -> RFE -> trainer -> back test -> firmware bundle, in the background
make status     # step, Optuna trials done, last lines, errors; the bundle summary when finished
make stop
make smoke      # the whole chain on 2 recordings per folder and fold, 8 trials (a few minutes)
make labels-zip  # TAP + SWIPE recordings, each + a tap_label column (1 tap / 0 not / -1 left out), in one zip to review by hand
```

1. **Folds** are recording files, stratified by gesture (`fold_split.py` -> `DATA/fold_roadmap_files.json`); never a
   person split or fold. Fold 0 is held out from everything below.
2. **Labels** once per recording: signal labels with a repaired pointer (`claude_labeling/tap_signal.py`, preset
   `tight`): a tap is taught only when two votes agree, the pointer or the beat (when) and the tap teacher (what it
   looks like); one they do not both back is left out, neither tap nor "not a tap"; a short taught block; jolts that
   look like a tap under no press stay "not a tap". `LABELS=confident`: the usual taught block; `LABELS=pressed`: every
   press the signal backs is a tap, no teacher; `LABELS=legacy`: the 11-29 labels; `LABELS=golden NEGW=1`: the 11-30
   labels that failed on the device
   ([research/gesture/TAP_VERIFIED_LABELS.md](research/gesture/TAP_VERIFIED_LABELS.md)).
3. **Inputs** (`build_tap_f1_dataset.py` -> `DATA/DATA_TAP_F1/`): WL, WL_head and WL_tail removed (`WL=0`: none of
   the 9 fields `p_core->wl` / `wl_head` / `wl_tail` on the 3 channels, nor their ratios; the bundle refuses a model
   that reads one; Lean-lite, relative to its own recent WL, stays, `LITE=0` drops it too); candidates are the raw
   ACC fields, every ACC-ACC diff and ratio, EMG PSD only as diffs inside one channel (over time and zone vs zone,
   `EMG=within`) and Lean-lite (`tap_f1_features.py`, 3,237); every training-fold recording gets one band placement /
   skin contact / power-grid hum / rotation change (`AUG=1`, `tap_f1_augment.py`); TAP / SWIPE recordings train on
   every 2nd row (the legacy model's data mix). Every row gets a training weight (the CSV's `weight` column): tap on
   hand x3 (`HANDW=3`: the jolt of a tap without the muscle burst, the worst false taps) and fist x3 (`FISTW=3`: the
   muscle burst without the jolt, the counterweight; [research/gesture/TAP_ON_HAND.md](research/gesture/TAP_ON_HAND.md)),
   the not-a-tap rows of TAP / SWIPE from 200 ms before to 300 ms after a tap top x0.5 (`NEGW=0.5 NEGROWS=edge`;
   `NEGROWS=all`: every not-a-tap row of TAP / SWIPE; research/gesture/TAP_NEG_WEIGHT.md), every other row x1
   (`FINGERW=1` for the other FINGER recordings; `HANDW=1 FISTW=1 NEGW=1`: none).
4. **Feature elimination** (`select_tap_f1_features.py`) keeps the useful, non-redundant inputs on the training folds.
5. **Trainer** (`train_tap_f1.py`, the legacy F1 trainer unchanged but for its paths, one line that drops unknown
   rows and the rows' weights in every fit): Optuna LightGBM + XGBoost, F1 at 0.85 (unweighted) + model size, 96 KB
   maximum, every Pareto model exported.
6. **Back test** (`backtest_tap_f1.py` -> `backtest.md`): every saved model on every row of the held-out fold, through
   the firmware tap rule, clean and with band changes (placement, power-grid hum in each zone,
   rotation). Score U = taps (% of presses) - 2 x false taps per minute, averaged over the movement kinds with fist,
   finger and tap on hand (its own kind) counted twice, then averaged over clean and the band changes. The tap rule
   (`tap_gestures.h`, 2026-12-02) counts model runs only, no clock: a tap when the mean of the last 4 scores reaches
   FIRE (`RUNS=4`, `TG_WINDOW_RUNS`, ~18 ms of signal, never one sample); after a tap the mean must fall below 0.50
   before the next one; a tap within 120 runs (~0.5 s) of the last one needs only FIRE - 0.15 (the 2nd tap of a
   double, a fast series); every tap is one click
   ([research/gesture/TAP_GESTURES.md](research/gesture/TAP_GESTURES.md)). The replay runs it as the device does
   (`HOLD=device`): a recording lost ~20% of its rows over BLE, so 4 device runs are about 3 of its rows (`HOLD=rows`:
   one row = one run). Tap-like
   movement counts too (`LIKEW=2`): jolts with the tap signature under no press, off the beat, in the TAP recordings
   that follow their metronome, the kind the device clicked on; the share that gets a click is added to the false
   rate in U ([research/gesture/TAP_VERIFIED_LABELS.md](research/gesture/TAP_VERIFIED_LABELS.md)). The model with the
   best U wins; models
   within one standard error of it are as good, and among those XGBoost goes first, then the smallest. Its FIRE is
   the one of its best U (`FIRESE=0`; the device found the cautious FIRE of `FIRESE=1`, the highest within one
   standard error, too strict on 2026-12-01 and 12-02).
7. **Firmware files** (`export_tap_bundle.py` -> `TAP_MODELS_F1_FILEFOLDS/firmware/`), in the firmware's own layout
   (`firmware_templates/`): `core_type_def.h` (unchanged), `tap_gestures.h` (unchanged but the back test's
   `TG_FIRE_Q20` / `TG_SECOND_Q20`; `tg_reset(&s)`, `tg_update(&s, q)`: no clock), the chosen `<tag>_model.h` exactly
   as the trainer exported it, and
   `model_execution.c` (`tap_probability_q20(&m_feat_core)` -> `tg_update()` -> HID clicks), plus `BUNDLE.md`.
   The four are compiled as the firmware compiles them (-Wall -Wextra -Werror; Cortex-M4F size with clang), and the
   held-out recordings are replayed through `model_execution()` / `test_air_touch_models()` and compared click by
   click with the back test (which scores what this code does: nearest-0.05 Q20, the warm-up of 248 model runs,
   one HID click per tap).

Settings: `LABELS=tight|confident|pressed|pressed_wide|verified|legacy|golden|v10rescue|v10`, `FEATURES=rfe|newacc|leg|new|lite`, `EMG=within|robust|all`, `AUG=1|0`,
`LITE=1`, `RFE_ROWS=400000`, `TAPROWS=0.5`, `WL=0`, `HANDW=3`, `FISTW=3`, `FINGERW=1`, `NEGW=0.5`, `RUNS=4`, `FIRESE=0`, `HOLD=device|rows`, `LIKEW=2`, `NEGROWS=edge|all`, `TRIALS=100`; back test `BACKTEST_LAMBDA=2` (points of taps per
false tap per minute), `BACKTEST_SE=1` (the models within it of the best are as good), `BACKTEST_PREFER=XGBoost` (empty: no type first),
`BACKTEST_STRESS_TOP=all`; `OBJECTIVE=f1|brier|logloss` (Optuna's first objective), `RULE=u|budget` and `BUDGET=1` (the back test: the best U, or the most taps under BUDGET false taps per minute, FIRE 0.25-0.95, `BACKTEST_FIRE_MAX=1.00` up to 1.00; research/gesture/TAP_BRIER_BUDGET.md). The 2026-11-27 setup: `make train EMG=all
AUG=0`. Evidence: [research/gesture/TAP_F1_LEGACY.md](research/gesture/TAP_F1_LEGACY.md),
[research/gesture/EMG_PSD_ROBUST_FEATURES.md](research/gesture/EMG_PSD_ROBUST_FEATURES.md). The previous
pipeline is `make train-unified` ([research/gesture/PIPELINE.md](research/gesture/PIPELINE.md)).

## Long-press sEMG pseudo-labeling

Generate firmware-aware, causal and non-destructive per-sample pseudo-labels for each sEMG
channel: resting, high activity, and suspected disconnection (0-1), plus a
strict global binary `lp_state` where **1 = confidently resting on all
channels**, otherwise **0**. Unknown cases have `lp_state_weight` so they
are not treated as verified active negatives.

```bash
python -m pip install numpy pandas
python lp_rest_labeler.py
```

Default input: `DATA/DATA_LONG_PRESS`. Output:
`DATA/DATA_LONG_PRESS_LABELED_V2` (ignored by Git by default).
Full documentation: [LP pseudo-label teacher](research/LP_LABELER_README.md).
The teacher does not use PointerState or class_id as truth; scores are not
validated physical muscle-state or electrode-impedance probabilities.


Firmware-corrected teacher v2:
- EMG_PSD_MEAN=0 at acquisition; PSD zones are uint16 log10(sum squared FFT-bin magnitudes+1) * 10000.
- The emg_psd_mean field is still a 15-frame temporal average of logged spectra.
- Per-channel resting floors and activity are causal; uncalibrated/poor-contact rows are UNKNOWN and low-weight.
- Legacy teacher v1 is preserved under research/legacy/; corrected research report: research/LP_CAUSAL_FIRMWARE_PSD_RESEARCH_2026-11-16.md.


## Experimental LP sensor labeling V3 (offline, opt-in)

The existing V2 labeler remains unchanged. V3 is an experimental offline
weak-supervision teacher with a separate output folder, never a direct
real-time firmware inference algorithm. It uses WL, logged five-zone
PSD (current and temporal mean), motion, and head/tail WL to propose
rest, high-activity, disconnection-artifact and UNKNOWN scores per channel.

Run from repository root:

```bash
python -m pip install numpy pandas scipy scikit-learn
python lp_v3_labeler.py --dry-run --limit-per-group 2
python lp_v3_labeler.py
```

The output is `DATA/DATA_LONG_PRESS_LABELED_V3` (Git-ignored).
Original recordings and V2 outputs stay unchanged. V3 emits
`label_summary.json` and `review_queue.json` to prioritize
uncertain samples and time spans for checking against physical truth.

**Warning:** These are pseudo-labels, not measured muscle states or
electrode impedance. V3 intentionally examines the entire recording to
identify low/high regimes, and the final firmware student must be
trained/validated using causal features. It uses folder context only
as weak reference supervision for CONNECTED/NOTHING samples.
Low-confidence `lp_state=0` means UNKNOWN, not confirmed pressing.
Do not train on every zero as a verified negative.

[Full research, measurements and limitations](research/LP_V3_SENSOR_LABELING_RESEARCH_2026-11-16.md).
