"""Standalone local PSD evidence on three electrodes. One shared set of weights."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA = "local-psd-v9.1"
TEACHER = "quiet-excursions-v9.1"
FEATURES = "local-normalized-v9.1"
SEED = 9091

MODEL_SCHEMA = "local-psd-regression-v9.5"
MODEL_FEATURES = "psd-diff-v9.3"
TARGET = "local-persistence-v9.3"
RUNS = "regression_runs_v95"
BINARY_SCHEMA = "local-psd-binary-v10"
BINARY_TARGET = "local-active-v10"
BINARY_RUNS = "binary_runs_v10"
DEFAULT_TRIALS = 400

TIMED_SCHEMA = "local-psd-binary-v10.1"
TIMED_RUNS = "binary_runs_v101"
TIMED_OBJECTIVE = "whole-hold-v10.1"

LITE_SCHEMA = "local-psd-binary-v10.2"
LITE_FEATURES = "psd-diff-lite-v10.2"
LITE_RUNS = "binary_runs_v102"
LITE_OBJECTIVE = "whole-hold-v10.2"
