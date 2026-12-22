"""Independent NumPy streaming check for the compact V8 linear baseline."""

import re
import numpy as np
from . import ROOT


def decode(raw):
    # Read just the shared log lookup constants. Reimplement interpolation in float32.
    source = (ROOT.parent / "activity_psd.h").read_text().split("float lp_psd_db(", 1)[1]

    def table(name):
        body = re.search(r"\b" + name + r"\[\]\s*=\s*\{([^}]+)\}", source)[1]
        return np.fromstring(body.replace("f", "").strip().rstrip(","), sep=",", dtype="f4")

    x, y = table("x"), table("y")
    i = np.minimum(np.searchsorted(x, raw, side="right") - 1, len(x) - 2)
    return y[i] + (y[i + 1] - y[i]) * ((raw - x[i]) / (x[i + 1] - x[i]))


def linear(model, raw, gap):
    """Batch only across independent, uninterrupted local channels, never across time."""
    if model["inputs"] != list(range(16, 24)):
        raise ValueError("Independent oracle covers the local eight-input control")
    b = decode(raw[:, :, 1:])
    db = ((b[:, :, 0] + b[:, :, 3]) + 2 * (b[:, :, 1] + b[:, :, 2])) / 6
    ok = ((raw.max(2) < 65535) & (db >= -23)).T.ravel()
    g = np.tile(gap, 3)
    start = np.flatnonzero(ok & (g | np.r_[True, ~ok[:-1]]))
    end = np.flatnonzero(ok & np.r_[~ok[1:] | g[1:], True]) + 1
    keep = end - start > 46
    start, end = start[keep], end[keep]
    b = b.transpose(1, 0, 2).reshape(-1, 4)
    values = np.zeros(len(b), "f4")
    if not len(start):
        return values.reshape(3, -1).T
    buf = b[start[:, None] + np.arange(46)]
    center = np.median(buf, axis=1)
    scale = np.maximum(0.8, 1.4826 * np.median(abs(buf - center[:, None, :]), axis=1))
    quick = np.zeros(len(start), "f4")
    slow = quick.copy()
    w = np.array(model["coef"], "f4")
    for j in range(46, int(max(end - start))):
        use = np.flatnonzero(start + j < end)
        ix = start[use] + j
        delta = b[ix] - center[use]
        z = delta / scale[use]
        avg = z.mean(1)
        features = [*z.T, avg, z.min(1), np.ptp(z, axis=1), delta.mean(1)]
        margin = np.full(len(ix), model["bias"], "f4")
        for f, weight in zip(features, w):
            margin += f * weight
        values[ix] = 0.5 + 0.5 * margin / (2 + abs(margin))
        quick[use] += 0.55 * (avg - quick[use])
        slow[use] += 0.10 * (avg - slow[use])
        quiet = (avg < 0.65) & (avg > -2) & (quick[use] < 0.65) & (slow[use] < 0.65)
        adapt = use[quiet]
        center[adapt] += 0.003 * z[quiet].clip(-2, 2) * scale[adapt]
    return values.reshape(3, -1).T
