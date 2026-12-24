"""Post-selection C replay of mostly relaxed recordings with possible light contractions."""

from hashlib import sha256
import gzip

import numpy as np

from . import ROOT, data, orientation


def checks(run, folder=ROOT / "orientation_checks", *, joint=False):
    """Reset on each file. No person metadata, force labels or scores enter training."""
    results = {}
    for pose in orientation.POSES:
        path = folder / (pose + ".csv.gz")
        raw = gzip.decompress(path.read_bytes())
        meta, a = data.read(path, raw, spectra_only=True)
        t = a["t"]
        dt = np.diff(t)
        counted = meta["clock"] != "changed PSD"
        reset = np.r_[True, (dt <= 0) | (dt > 150)]
        if counted:
            reset |= a["gap"]
        _, q = run(a["raw"], reset, counted)
        # Each valid channel contributes its observed time. Never bridge a data gap.
        elapsed = np.r_[np.where((dt > 0) & (dt <= 60) & ~a["gap"][1:], dt, 0), 0]
        weight = elapsed[:, None] * (q >= 0)
        total = weight.sum()
        # Match each model's OOF cutoff without replaying the file for every target.
        times = np.bincount((q + 1).ravel(), weights=weight.ravel(), minlength=102)
        curve = (np.cumsum(times[:0:-1])[::-1] / total).tolist() if total else [None] * 101
        results[pose] = dict(
            high_by_cutoff=curve,
            sha256=sha256(raw).hexdigest(),
            frames=len(t),
            duration_ms=meta["ms"],
            resets=int(reset.sum()),
            valid_electrode_ms=float(total),
            high=[float(weight[q >= cutoff].sum() / total) if total else None
                for cutoff in orientation.CUTOFFS],
        )
        if joint:
            weights = elapsed * (q >= 0).all(axis=1)
            maximum = q.max(axis=1)
            results[pose] = dict(
                frames=len(t), valid_ms=float(weights.sum()), sha256=results[pose]["sha256"],
                zero=float(np.average(maximum == 0, weights=weights)) if weights.sum() else None,
                high=float(np.average(maximum >= 25, weights=weights)) if weights.sum() else None,
            )
    return results
