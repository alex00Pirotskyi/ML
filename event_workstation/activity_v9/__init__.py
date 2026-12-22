"""Standalone local PSD evidence on three electrodes. One shared set of weights."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA = "local-psd-v9.1"
TEACHER = "quiet-excursions-v9.1"
FEATURES = "local-normalized-v9.1"
SEED = 9091

MODEL_SCHEMA = "local-psd-regression-v9.3"
MODEL_FEATURES = "psd-diff-v9.3"
TARGET = "local-persistence-v9.3"
RUNS = "regression_runs_v93"
DEFAULT_TRIALS = 40
