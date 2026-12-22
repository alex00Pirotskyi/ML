"""Experimental electrode-local detection, independent of the V7 intensity workflow."""

from pathlib import Path

SCHEMA = "lp-detection-v8.1"
TEACHER = "quiet-mad-v1"
FEATURES = "local-causal-v1"
SEED = 8041
ROOT = Path(__file__).resolve().parent
