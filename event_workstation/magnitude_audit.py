"""Magnitude metadata, audit diagnostics and conservative positive-mass balancing.

Magnitude is metadata from the recording filename, not a second model target.
The regression student still learns one generic TAP/SWIPE event score.
"""
from __future__ import annotations

import re

import numpy as np

MAGNITUDES = ("strong", "mid", "soft")
POSITIVE_KINDS = ("TAP", "SWIPE")


def expected_magnitude(kind: str, filename: str) -> str:
    """Return the explicit recording-strength tag, or 'unspecified'.

    Do not infer strength from signal amplitude. This only reads the dataset's
    existing Strong/MID/Soft filename convention.
    """
    if str(kind).upper() not in POSITIVE_KINDS:
        return "unspecified"
    name = re.sub(r"[^a-z0-9]", "", str(filename).lower())
    markers = {
        "strong": ("strongtap", "tapstrong", "swipestrong", "strongswipe"),
        "mid": ("midtap", "tapmid", "swipemid", "midswipe"),
        "soft": ("softtap", "tapsoft", "swipesoft", "softswipe"),
    }
    found = [level for level, tokens in markers.items() if any(token in name for token in tokens)]
    return found[0] if len(found) == 1 else "unspecified"


def balance_positive_weights(y, weights, kinds, magnitudes, mismatch=None,
                              min_factor: float = 0.67, max_factor: float = 1.50):
    """Balance positive training mass across observed strength groups per kind.

    Only explicitly tagged STRONG/MID/SOFT recordings participate. Human-flagged
    magnitude mismatches remain valid generic TAP positives but are excluded
    from this strength-specific balancing calculation. Factors are deliberately
    capped so a small subgroup cannot dominate the detector.
    """
    y = np.asarray(y, dtype=np.float64)
    out = np.asarray(weights, dtype=np.float64).copy()
    kinds = np.asarray(kinds, dtype=object)
    magnitudes = np.asarray(magnitudes, dtype=object)
    mismatch = np.zeros(len(y), dtype=bool) if mismatch is None else np.asarray(mismatch, dtype=bool)
    if not (y.ndim == out.ndim == kinds.ndim == magnitudes.ndim == mismatch.ndim == 1):
        raise ValueError("magnitude balancing inputs must be one-dimensional")
    if not (len(y) == len(out) == len(kinds) == len(magnitudes) == len(mismatch)):
        raise ValueError("magnitude balancing inputs have different lengths")
    if not np.isfinite(y).all() or not np.isfinite(out).all() or np.any(out < 0):
        raise ValueError("magnitude balancing received invalid targets or weights")
    if not np.isfinite(min_factor) or not np.isfinite(max_factor) or not 0 < min_factor <= 1 <= max_factor:
        raise ValueError("invalid magnitude balance factor bounds")

    report = {}
    positive = y > 0
    for kind in POSITIVE_KINDS:
        rows = {}
        masses = {}
        for level in MAGNITUDES:
            mask = positive & (kinds == kind) & (magnitudes == level) & ~mismatch
            mass = float(out[mask].sum(dtype=np.float64))
            if mass > 0:
                rows[level] = mask
                masses[level] = mass
        target = float(np.mean(list(masses.values()))) if len(masses) >= 2 else None
        factors = {}
        if target is not None:
            for level, mask in rows.items():
                factor = float(np.clip(target / masses[level], min_factor, max_factor))
                out[mask] *= factor
                factors[level] = factor
        report[kind] = {
            "target_positive_mass": target,
            "groups": {
                level: {
                    "positive_rows": int(np.count_nonzero(positive & (kinds == kind) & (magnitudes == level))),
                    "balanced_rows": int(np.count_nonzero(mask)),
                    "mismatch_rows": int(np.count_nonzero(positive & (kinds == kind) & (magnitudes == level) & mismatch)),
                    "mass_before": masses[level],
                    "factor": factors.get(level, 1.0),
                    "mass_after": float(out[mask].sum(dtype=np.float64)),
                }
                for level, mask in rows.items()
            },
            "status": "balanced" if len(masses) >= 2 else "not_enough_magnitude_groups",
            "factor_bounds": [float(min_factor), float(max_factor)],
        }
    return out.astype(np.asarray(weights).dtype, copy=False), report
