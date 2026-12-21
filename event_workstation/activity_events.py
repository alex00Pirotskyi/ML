"""Offline replay of two-channel support under the 150 Hz V6 release rules.

Use PointerState only here, after fitting. There is no recorded TAP trigger or
physical contact clock. Keep the first release even if activity later recovers.
"""
from collections import Counter

import numpy as np

HZ = 150
PROTOCOL = (
    "One simulated confirmed start per pointer interval >=400 ms, after 1.3 s warmup. "
    "Latest recorded PSD at each 150 Hz tick, scores truncated to percent. "
    "Fixed V6 release logic. First release relative to pointer-up. Early < -300 ms, "
    "late > +400 ms. Strict counts only 0 to +400 ms. Unobserved means no release before next start or recording end. "
    "Median and p90 include in-window and late releases only. The clean subset excludes "
    "trials with PSD older than 100 ms at any tick. Drag-and-drop is a motion proxy. "
    "Actual TAP detection and physical release time are unknown."
)


def first_release(pair, peak):
    """Quantized median and maximum across electrodes. Index zero is button-down."""
    firm = fast = fade = 0
    for i in range(1, len(pair)):
        if i >= 75 * HZ:
            return i, "limit"
        level = pair[i]
        firm = min(15, firm + 1) if level >= 60 else max(0, firm - 1)
        if i < 15:
            continue
        if i == 15 and np.count_nonzero(pair[3:16] >= 25) < 7:
            return i, "guard"
        quiet = peak[i] <= 10
        fast = fast + 1 if quiet or (firm and level < 30) else 0
        if fast >= 4:
            return i, "quiet" if quiet else "firm drop"
        fade = fade + 1 if level < 25 else max(0, fade - 1)
        if fade >= 23:
            return i, "gradual"
    return None, "unobserved"


def replay(times, scores, presses, end):
    ticks = np.arange(int(end * .15) + 1) * (1000. / HZ)
    ix = np.searchsorted(times, ticks, side="right") - 1
    if ix.min() < 0:
        raise ValueError("Need an initial spectrum at time zero")
    percent = (np.asarray(scores, np.float32) * np.float32(100)).astype(np.int16)
    levels = np.sort(percent, axis=1)[ix]
    for j, (down, up) in enumerate(presses):
        if down < 1300 or up - down < 400 or up >= end:
            continue
        until = presses[j + 1][0] if j + 1 < len(presses) else np.inf
        sl = slice(*np.searchsorted(ticks, [down, until]))
        pos, reason = first_release(levels[sl, 1], levels[sl, 2])
        delta = None if pos is None else float(ticks[sl][pos] - up)
        stale = bool(np.any(ticks[sl] - times[ix[sl]] > 100))
        yield dict(delay_ms=delta, reason=reason, stale=stale)


def summary(events):
    observed = [x["delay_ms"] for x in events if x["delay_ms"] is not None]
    timed = [v for v in observed if v >= -300]
    late = sum(v > 400 for v in timed)
    return dict(trials=len(events), early=len(observed) - len(timed), in_window=len(timed) - late,
                strict=sum(0 <= v <= 400 for v in timed),
                late=late, unobserved=len(events) - len(observed), timed=len(timed),
                median_ms=float(np.median(timed)) if timed else None,
                p90_ms=float(np.percentile(timed, 90)) if timed else None,
                reasons=dict(Counter(x["reason"] for x in events)))


def report(groups):
    groups = dict(groups)
    groups["MID_STRONG"] = groups.get("MID_LONG_PRESS", []) + groups.get("STRONG_LONG_PRESS", [])
    return dict(protocol=PROTOCOL, hz=HZ,
                groups={k: summary(v) for k, v in groups.items()},
                clean={k: summary([x for x in v if not x["stale"]]) for k, v in groups.items()})
