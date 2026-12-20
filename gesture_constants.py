"""Project constants read by the TAP F1 trainer (train_tap_f1.py).

The binary F1 project uses a 100 KiB maximum static payload, a 6 KiB
size-objective floor and 1300 Optuna trials per model family. N_TRIALS can
be lowered with LEGACY_N_TRIALS=<n> for the Makefile's smoke target.
"""
import os

import numpy as np

FEATURES_VAR_TYPE = np.float32
GESTURE_GROUPS_ID = {"TAP": 1, "NONE": 0}
GESTURE_GROUPS_ID_TRAIN = {"TAP": 1}

MAX_MODEL_SIZE_BYTES = 102400           # 100 KiB static tree payload budget
MIN_REALISTIC_SIZE = 6144               # 6 KiB: smaller sizes receive no additional objective reward

N_FOLDS = 5                             # must match DATA/fold_roadmap_files.json
N_TRIALS = int(os.environ.get("LEGACY_N_TRIALS", "1300"))
