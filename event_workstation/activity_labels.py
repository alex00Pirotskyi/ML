"""Relative EMG intensity targets from the repository's LP contact research.

Only this offline teacher sees a whole recording. The student sees the
existing causal firmware fields at the sampled instant.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import median_filter

from claude_research_lp import label_long_press as lp

MODELS = Path(lp.__file__).parent / "models"
VERSION = "contact-fold0-wl-db-v2"
# The research protocol puts resting noise near 3 dB and clear activation
# at 6 dB. Keep a continuous shoulder for softer signals between them.
DB_KNOTS = (2.5, 4.5, 6., 12., 21.)
LEVELS = (0., .15, .25, .6, 1.)


@lru_cache(maxsize=1)
def contact_spec():
    return json.loads((MODELS / "contact_folds.json").read_text())


def participant(path):
    """Match the contact study's conservative person groups, including hand aliases."""
    group = lp.ContactModel.group(Path(path).name)
    if not group:
        raise ValueError("No participant prefix in recording name")
    return group


def participant_fold(group):
    # The shipped fold-0 contact model has never seen these reserved groups.
    # Assign genuinely new groups deterministically without re-splitting old ones.
    folds = contact_spec()["person_group_fold"]
    if group in folds:
        return int(folds[group])
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5


@lru_cache(maxsize=1)
def contact_model():
    import lightgbm as lgb
    return lgb.Booster(model_file=str(MODELS / "contact_fold0.txt"))


def intensity_targets(log_wl, contact):
    """10 ms grid -> per-channel level, weight and reference dB.

    Preserve ambiguity as a missing target. Never substitute zero for a bad
    contact. Median smoothing operates on the teacher alone (about 3 EMG
    frames). Good contact must also hold on the center observation.
    """
    log_wl, contact = np.asarray(log_wl), np.asarray(contact)
    if log_wl.shape != contact.shape or log_wl.ndim != 2 or log_wl.shape[1] != 3:
        raise ValueError("Expected a matching three-channel level and contact matrix")
    db = 20. * log_wl
    good = ((contact >= 0) & (contact < lp.ON_T) & (log_wl >= lp.LW_OK)
            & np.isfinite(log_wl) & (log_wl < np.log10(65526.)))
    good[:lp.WARMUP] = False
    levels = np.full(db.shape, -1., np.float32)
    weights = np.zeros_like(levels)
    floors = []
    for channel in range(3):
        keep = good[:, channel]
        if keep.sum() < lp.MIN_GOOD_FRAMES:
            floors.append(None)
            continue
        floor = float(np.percentile(db[keep, channel], 5))
        floors.append(floor)
        # No off/unknown neighbour may supply the amplitude for a valid target.
        runs = np.diff(np.r_[0, keep, 0])
        for start, end in zip(np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)):
            if end - start < 3:
                continue
            region = slice(start, end)
            raw = db[region, channel]
            smoothed = median_filter(raw, size=5, mode="nearest")
            levels[region, channel] = np.interp(smoothed - floor, DB_KNOTS, LEVELS)
            # Downweight noisy transitions without turning them into rest.
            weights[region, channel] = (1. - contact[region, channel]) / (1. + abs(raw - smoothed) / 3.)
    return levels, weights, floors


def label_recording(df):
    features, grid, relative = lp.channel_features(df)
    names = contact_spec()["features"]
    x = np.stack([features[k] for k in names], axis=2)
    contact = contact_model().predict(x.reshape(-1, len(names)), num_threads=1).reshape(-1, 3)
    y, w, floors = intensity_targets(features["lw"], contact)
    # First grid tick at or after each observation, within the same 10 ms bin.
    idx = np.searchsorted(grid, relative, side="left")
    return y[idx], w[idx], floors
