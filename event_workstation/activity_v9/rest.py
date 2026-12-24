"""Shared evaluation of rest and weak-performing files using all three local outputs."""

import numpy as np

from . import labels, soft

EFFORT = ("strong", "mid", "soft")


class Exposure:
    """Equal weight per file, observed time per frame. Exclude warm-up, gaps and incomplete channels."""

    def __init__(self, a, meta, rows, valid):
        dt = np.diff(a["t"][rows], append=0)
        usable = (a["t"][rows] >= 1000) & valid.all(axis=1) & (dt > 0) & (dt <= 60)
        usable &= np.r_[~a["gap"][rows][1:], False]
        usable &= np.r_[np.diff(meta["file"][rows]) == 0, False]
        protocols = np.isin(
            meta["protocol"][rows], [i for i, k in enumerate(meta["kinds"]) if k in soft.HOLDS]
        )
        self.groups = {}
        quiet = meta["quiet"][rows].copy()
        if "manual" in a:
            quiet &= ~(a["manual"][rows] & (a["y"][rows] != labels.REST)).any(axis=1)
        for label, mask in (
            ("quiet", quiet),
            ("between", protocols & (a["y"][rows] == labels.REST).all(axis=1)),
        ):
            cells = np.flatnonzero(usable & mask)
            _, groups = np.unique(meta["file"][rows[cells]], return_inverse=True)
            weights = dt[cells] / np.bincount(groups, weights=dt[cells])[groups]
            self.groups[label] = (cells, groups, weights)

    def measure(self, q):
        result = {}
        for name, (cells, groups, weights) in self.groups.items():
            if not len(cells):
                result[name] = None
                continue
            high = q[cells].max(axis=1)
            zero = np.bincount(groups, weights=weights * (high == 0))
            above = np.bincount(groups, weights=weights * (high >= 25))
            result[name] = dict(
                files=len(zero),
                zero=float(zero.mean()),
                high=float(above.mean()),
                worst=float(np.sort(zero)[: (len(zero) + 3) // 4].mean()),
            )
        return result


def worst_coverage(q, replay):
    """Average coverage in the weakest quarter of files for each hold strength."""
    active = (q.max(axis=1) >= 25)[replay.take]
    duration = np.maximum(1, np.add.reduceat(replay.core, replay.start))
    covered = np.add.reduceat(active & replay.core, replay.start) / duration
    result = {}
    for kind in EFFORT:
        indices = replay.groups[kind][0]
        _, ids = np.unique(replay.files[indices], return_inverse=True)
        avg = np.bincount(ids, weights=covered[indices]) / np.bincount(ids)
        result[kind] = float(np.sort(avg)[: (len(avg) + 3) // 4].mean())
    return result
