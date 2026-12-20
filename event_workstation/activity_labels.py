"""Offline spectral references. Only the teacher may use the full recording."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import median_filter

from claude_research_lp import label_long_press as lp

from . import activity_psd as psd

MODELS = Path(lp.__file__).parent / "models"
VERSION = "psd-weighted-db-v3"
DB_KNOTS = (3.5, 6.25, 9., 16., 28.)
LEVELS = (0., .15, .25, .6, 1.)
EXCLUDED = ("TABLE", "LOOSE", "DISCONNECTED")
FLOOR_RANGE = (-22., 7.)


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
    # Preserve the original study split for comparison with prior releases.
    # Assign genuinely new groups deterministically without re-splitting old ones.
    folds = contact_spec()["person_group_fold"]
    if group in folds:
        return int(folds[group])
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5


def spectral_db(raw):
    """Weighted geometric mean power in dB from zones 1..4, ignoring the motion-prone lowest band."""
    power = np.expm1(raw[:, :, 1:].astype(np.float64) * (np.log(10.) / 10000.))
    return np.average(10. * np.log10(power + .001), weights=[1, 2, 2, 1], axis=2)


def intensity_targets(db, valid, time_ms):
    """Smooth only within contiguous, usable EMG frames. Missing labels have zero weight."""
    db = np.asarray(db, np.float64)
    t = np.asarray(time_ms, np.float64)
    if db.shape != np.shape(valid) or db.shape != (len(t), 3):
        raise ValueError("Expected a time vector and three channels per PSD frame")
    good = np.isfinite(db) & np.asarray(valid, bool) & ((t - t[0])[:, None] >= 1000.)
    levels = np.full(db.shape, -1., np.float32)
    weights = np.zeros_like(levels)
    floors = [None] * 3
    for c in range(3):
        # Never smooth across a missing electrode or a gap in the recording.
        indices = np.flatnonzero(good[:, c])
        breaks = (np.diff(indices) > 1) | (np.diff(t[indices]) > 100.)
        smooth = np.full(len(db), np.nan)
        for run in np.split(indices, 1 + np.flatnonzero(breaks)):
            if len(run) >= 3:
                smooth[run] = median_filter(db[run, c], size=3, mode="nearest")
        keep = np.isfinite(smooth)
        if keep.sum() < 90:
            continue
        floor = float(np.percentile(smooth[keep], 5))
        # Conservative signal-quality screen, not a substitute for FIT CHECK.
        if not FLOOR_RANGE[0] <= floor <= FLOOR_RANGE[1] or np.ptp(db[keep, c]) < .1:
            continue
        floors[c] = floor
        levels[keep, c] = np.interp(smooth[keep] - floor, DB_KNOTS, LEVELS)
        weights[keep, c] = 1. / (1. + abs(db[keep, c] - smooth[keep]) / 3.)
    return levels, weights, floors


def label_recording(df):
    raw = psd.codes(df)
    ix = psd.transitions(raw)
    raw = raw[ix]
    t = df["Timestamp"].to_numpy(np.float64)[ix]
    db = spectral_db(raw)
    valid = (db > -23.) & (raw[:, :, 1:].max(axis=2) < 65535)
    y, w, floors = intensity_targets(db, valid, t)
    # Repeat the latest observation on intervening non-EMG rows, except stale data.
    slots = np.searchsorted(ix, np.arange(len(df)), side="right") - 1
    y, w = y[slots], w[slots]
    stale = df["Timestamp"].to_numpy(np.float64) - t[slots] > 100.
    y[stale] = -1
    w[stale] = 0
    return y, w, floors
