"""Post-selection C replay of mostly relaxed recordings with possible light contractions."""

from hashlib import sha256
import gzip

import numpy as np

from . import ROOT, data, orientation


def checks(run, folder=ROOT / "orientation_checks"):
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
        results[pose] = dict(
            sha256=sha256(raw).hexdigest(),
            frames=len(t),
            duration_ms=meta["ms"],
            resets=int(reset.sum()),
            valid_electrode_ms=float(total),
            high=[float(weight[q >= cutoff].sum() / total) if total else None
                for cutoff in orientation.CUTOFFS],
        )
    return results
