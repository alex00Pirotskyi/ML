#!/usr/bin/env bash
# The TAP model, end to end (make train starts this in the background):
#   1. file-level, gesture-aware fold roadmap   fold_split.py build          -> DATA/fold_roadmap_files.json
#   2. labels -> no WL -> candidates (ACC pairs, EMG diffs inside one channel, Lean-lite) with the band / contact /
#      hum / rotation augmentation on the training folds -> feature elimination (RFE) -> CSVs
#                                               build_tap_f1_dataset.py      -> DATA/DATA_TAP_F1/
#   3. the legacy F1 trainer                    train_tap_f1.py              -> TAP_MODELS_F1_FILEFOLDS/
#   4. back test of every saved model through the firmware tap logic (clean + band changes), choice of the model and
#      its thresholds                          backtest_tap_f1.py           -> TAP_MODELS_F1_FILEFOLDS/backtest.md
#   5. firmware bundle of the chosen model, compiled and replayed against the back test
#                                               export_tap_bundle.py         -> TAP_MODELS_F1_FILEFOLDS/firmware/
#                                               (core_type_def.h, tap_gestures.h, <tag>_model.h, model_execution.c)
# Settings (environment): TAP_F1_LABELS (tight | confident | pressed | pressed_wide | verified | legacy | golden | v10rescue | v10 | hybrid), TAP_F1_FEATURES (rfe | newacc | leg | new |
# lite), TAP_F1_TAP_ROW_SHARE (0.5: TAP / SWIPE recordings train on every 2nd row), TAP_F1_WL (0: no absolute-WL input),
# TAP_F1_LITE (1: Lean-lite candidates), TAP_F1_EMG (within | robust | all), TAP_F1_AUG (1: training augmentation),
# TAP_F1_HAND_WEIGHT (3: tap-on-hand rows), TAP_F1_FIST_WEIGHT (3: fist rows),
# TAP_F1_FINGER_WEIGHT (1: other finger rows), TAP_F1_NEG_WEIGHT (0.5) and
# TAP_F1_NEG_ROWS (edge | all: the not-a-tap rows
# of TAP / SWIPE around each tap, or all of them) - the training weights,
# TAP_F1_RFE_ROWS (400000), LEGACY_N_TRIALS (trials per family, 100), BACKTEST_LAMBDA (2), BACKTEST_SE (1, the model),
# BACKTEST_FIRE_SE (0: FIRE at the best U), BACKTEST_WINDOW_RUNS (4), BACKTEST_PREFER (XGBoost), BACKTEST_STRESS_TOP (all),
# TAP_F1_PARITY_FILES (held-out recordings replayed in C; 0 = all), PYTHON.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=TAP_MODELS_F1_FILEFOLDS
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] TAP_F1 1/5 fold roadmap (recording files, gesture aware; old files keep their fold)"
$PY fold_split.py build
LITE_ARG=""; [ "${TAP_F1_LITE:-1}" = 0 ] && LITE_ARG="--no-lite"
if [ -z "$LITE_ARG" ]; then     # Lean-lite needs every recording's Lean-8 frame counter (DATA/DATA_TAP_LEAN8, git-ignored)
  echo "[$(stamp)] TAP_F1 1/5 Lean-8 frame counters of new recordings -> DATA/DATA_TAP_LEAN8 (incremental)"
  $PY -u -c "import sys; sys.path.insert(0, 'research/gesture'); import generate_lean8_features as G; G.generate_tree(G.RAW_TAP, G.OUT_TAP)"
fi
echo "[$(stamp)] TAP_F1 2/5 labels (${TAP_F1_LABELS:-tight}), inputs (${TAP_F1_FEATURES:-rfe}, WL ${TAP_F1_WL:-0}, EMG ${TAP_F1_EMG:-within}, Lean-lite ${TAP_F1_LITE:-1}, augmentation ${TAP_F1_AUG:-1}), TAP/SWIPE rows ${TAP_F1_TAP_ROW_SHARE:-0.5}, weights: tap on hand x${TAP_F1_HAND_WEIGHT:-3}, fist x${TAP_F1_FIST_WEIGHT:-3}, finger x${TAP_F1_FINGER_WEIGHT:-1}, not-a-tap rows of TAP/SWIPE x${TAP_F1_NEG_WEIGHT:-0.5} (${TAP_F1_NEG_ROWS:-edge}) -> DATA/DATA_TAP_F1"
$PY -u build_tap_f1_dataset.py --labels "${TAP_F1_LABELS:-tight}" --features "${TAP_F1_FEATURES:-rfe}" --tap-row-share "${TAP_F1_TAP_ROW_SHARE:-0.5}" --wl "${TAP_F1_WL:-0}" --emg "${TAP_F1_EMG:-within}" --aug "${TAP_F1_AUG:-1}" --rfe-rows "${TAP_F1_RFE_ROWS:-400000}" --hand-weight "${TAP_F1_HAND_WEIGHT:-3}" --fist-weight "${TAP_F1_FIST_WEIGHT:-3}" --finger-weight "${TAP_F1_FINGER_WEIGHT:-1}" --neg-weight "${TAP_F1_NEG_WEIGHT:-0.5}" --neg-rows "${TAP_F1_NEG_ROWS:-edge}" $LITE_ARG
if [ -d "$OUT" ]; then
  old="$OUT.done_$(date +%Y%m%d_%H%M%S)"
  echo "[$(stamp)] previous results moved to $old"
  mv "$OUT" "$old"
fi
echo "[$(stamp)] TAP_F1 3/5 legacy F1 trainer (Optuna, F1 at 0.85 + size, max 96 KB), trials per family: ${LEGACY_N_TRIALS:-100}"
rc=0
$PY -u train_tap_f1.py || rc=$?
brc=0
if ls "$OUT"/*_model.pkl >/dev/null 2>&1; then
  echo "[$(stamp)] TAP_F1 4/5 back test: held-out fold through the firmware tap logic, clean and with band changes"
  $PY -u backtest_tap_f1.py "$OUT" || brc=$?
  if [ "$brc" = 0 ]; then
    echo "[$(stamp)] TAP_F1 5/5 firmware files: core_type_def.h, tap_gestures.h, <tag>_model.h, model_execution.c (compiled, replayed in C)"
    $PY -u export_tap_bundle.py "$OUT" || brc=$?
  fi
fi
if [ "$brc" != 0 ]; then echo "[$(stamp)] TAP_F1_FAILED back test / bundle exit code $brc (see the lines above)"; exit "$brc"; fi
if [ "$rc" != 0 ]; then echo "[$(stamp)] TAP_F1_FAILED trainer exit code $rc (see the lines above and $OUT/*failures*); the back test and bundle used the models that were saved"; exit "$rc"; fi
echo "[$(stamp)] TAP_F1_DONE firmware bundle in $OUT/firmware/ (BUNDLE.md), back test in $OUT/backtest.md"
