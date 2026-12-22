"""Independent NumPy replay for the selected normalized features."""

import numpy as np
from ..activity_v8.oracle import decode


def replay(model, raw, reset, counted):
    assert model["inputs"] == list(range(16, 24))
    # Reconstruct local clocks, compact runs of repeated codes then batch
    # independent streams together, preserving their causal time order.
    n = len(raw)
    fresh = np.tile(reset | counted, (3, 1))
    fresh[:, 1:] |= (raw[1:] != raw[:-1]).any(2).T
    take = np.flatnonzero(fresh)
    x = raw.transpose(1, 0, 2).reshape(-1, 5)[take]
    bands = decode(x[:, 1:])
    db = ((bands[:, 0] + bands[:, 3]) + 2 * (bands[:, 1] + bands[:, 2])) / 6
    valid = (x.max(1) < 65535) & (db > -23)
    gap = reset[take % n]
    start = np.flatnonzero(valid & (gap | np.r_[True, ~valid[:-1]]))
    end = np.flatnonzero(valid & np.r_[~valid[1:] | gap[1:], True])
    ok = end - start >= 32
    start, end = start[ok], end[ok]
    y = np.full(len(x), -1, "f4")
    if len(start):
        init = bands[start[:, None] + np.arange(32)]
        center = np.sort(init, axis=1)[:, 9:11].mean(1)
        scale = (1.4826 * np.median(abs(init - np.median(init, axis=1)[:, None]), axis=1)).clip(0.8, 3.5)
        fast = np.zeros(len(start), "f4")
        slow = fast.copy()
        for k in range(32, int(max(end - start)) + 1):
            p = np.flatnonzero(start + k <= end)
            ix = start[p] + k
            d = bands[ix] - center[p]
            z = (d / scale[p]).clip(-5, 10)
            avg = z.mean(1)
            inputs = np.column_stack([z, avg, z.min(1), np.ptp(z, axis=1), d.clip(-10, 18).mean(1)])
            margin = np.full(len(ix), model["bias"], "f4")
            for v, w in zip(inputs.T, np.asarray(model["weights"], "f4")):
                margin += w * v
            y[ix] = 0.5 + 0.5 * margin / (4 + abs(margin))
            fast[p] += 0.53 * (avg - fast[p])
            slow[p] += 0.09 * (avg - slow[p])
            quiet = (avg < 0.55) & (fast[p] < 0.7) & (slow[p] < 0.8)
            adapt = p[quiet]
            step = np.where((avg[quiet] < -1) & (fast[adapt] < -0.75), 0.095, 0.006).astype("f4")
            center[adapt] += step[:, None] * z[quiet].clip(-2, 2) * scale[adapt]
    return y[np.cumsum(fresh.ravel()) - 1].reshape(3, n).T
