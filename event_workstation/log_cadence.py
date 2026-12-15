"""Observed logging cadence, not a reconstruction of missing device runs.

Historical CSV Timestamp is not a verified firmware inference counter.
Use a recording-level cadence estimated across blocks of rows to reduce
BLE delivery jitter. Keep missing feature vectors missing.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

RUN_MS = 1000. / 225.
FIRMWARE_WINDOW = 4
WARMUP_MS = 1100.


@dataclass(frozen=True)
class Cadence:
    period_ms: float
    window: int
    gap_ms: float
    second_runs: int

    @property
    def rearm_rows(self):
        return self.window // 2 + 1


def estimate(t):
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        period = RUN_MS
    else:
        width = min(32, len(t)-1)
        blocks = (t[width:] - t[:-width]) / width
        usable = blocks[np.isfinite(blocks) & (blocks > 0)]
        period = float(np.median(usable)) if len(usable) else RUN_MS
    # Do not infer a faster firmware rate from batched host delivery.
    rate = min(1., RUN_MS / max(period, RUN_MS))
    # At least two observed rows for a proxy moving mean. Very sparse
    # streams are explicitly flagged as inadequate, not exact parity.
    window = max(2, min(FIRMWARE_WINDOW, int(np.floor(FIRMWARE_WINDOW*rate+.5))))
    second_runs = max(1, int(np.floor(120*rate+.5)))
    gap_ms = max(25., min(60., 4.*period))
    return Cadence(period,window,gap_ms,second_runs)


def core_indices(t, k, cadence):
    """Observed rows at/after the anchor; truncate at true large gaps.

    Equal host timestamps can occur when several notifications are
    delivered in one clock tick. They do not prove missing device rows.
    """
    if k < 0 or k >= len(t) or t[k] < WARMUP_MS:
        return np.empty(0, dtype=np.int64)
    end = k+1
    limit = min(len(t),k+cadence.window)
    # No synthetic rows. Bound the duration as well as individual gaps.
    span = max(25., 2.*cadence.window*max(cadence.period_ms,RUN_MS))
    while end < limit:
        dt = t[end]-t[end-1]
        if dt < 0 or dt > cadence.gap_ms or t[end]-t[k] > span:
            break
        end += 1
    return np.arange(k,end,dtype=np.int64)


def groups(t,cadence,warmup=WARMUP_MS):
    t=np.asarray(t,dtype=np.float64)
    start=int(np.searchsorted(t,warmup))
    ix=np.arange(start,len(t))
    dt=np.diff(t[ix])
    return [g for g in np.split(ix,np.flatnonzero((dt<0)|(dt>cadence.gap_ms))+1)
            if len(g)>=cadence.window]
