"""Recording-balanced active review for cross-fitted TAP regression."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json

import numpy as np
from scipy.signal import find_peaks

from . import continuous_tap as CT, engine as E

POLICY = "tap-review-queue-v1"


def candidates(row, arrays):
    """Index actual events once, without loading every plot in the browser."""
    if row["kind"] not in E.POS or row["fold"] not in E.DEV:
        raise ValueError("Only development TAP/SWIPE recordings can enter review")
    t, seed, ids = (arrays[key] for key in ("t", "baseline", "tap_id"))
    firmware, offline, evidence = (arrays[key] for key in ("score", "context", "evidence"))
    n = len(t)
    eligible = t >= CT.WARMUP
    start = int(np.searchsorted(t, CT.WARMUP))
    if start >= n:
        return []
    result = []
    occupied = ~eligible | (ids > 0)
    for delta in range(1, 5):
        occupied[delta:] |= ids[:-delta] > 0
        occupied[:-delta] |= ids[delta:] > 0

    def offer(k, a, b, reason, priority, audit=False):
        result.append(dict(sha=row["sha"], kind=row["kind"], subtype=row["subtype"],
                           fold=row["fold"], peak=int(k), lo=max(start, int(a)), hi=min(n-1, int(b)),
                           reason=reason, priority=round(float(priority), 5), audit=audit))

    # Use the V10 identity itself for a seeded event. A rejection on an
    # adjacent high score must not leave the actual seed untouched.
    for a, b in CT.event_spans(ids):
        k = a + int(np.argmax(seed[a:b]))
        if not eligible[k]:
            continue
        local = slice(max(a, k-2), min(b, k+3))
        x, z = float(firmware[local].max()), float(offline[local].max())
        gap = abs(x - z)
        agreement = min(x, z) >= (.9 if row["kind"] == "SWIPE" else .85)
        reason = "agreement" if agreement else "split" if gap >= .30 else "seed"
        offer(k, a, b-1, reason, 1. - (x + z) / 2 + .5 * gap, agreement)

    # A separate detector can propose a physical impact even if both
    # regressors learned the same blind spot from their shared seed.
    strength = np.maximum(firmware, offline)
    peaks = find_peaks(np.r_[-1., strength, -1.], height=.50)[0] - 1
    proposed = np.union1d(peaks, np.flatnonzero(evidence)).astype(int)
    proposed = proposed[~occupied[proposed]]
    # Cluster close maxima around the strongest candidate only, never using
    # a chain of small dips that could merge both presses of a double tap.
    for k in sorted(proposed, key=lambda i: (-strength[i], i)):
        if occupied[k]:
            continue
        a, b = max(start, k-4), min(n-1, k+4)
        gap = abs(float(firmware[k]) - float(offline[k]))
        reason = "miss" if strength[k] >= .5 else "press" if evidence[k] == 2 else "impact"
        bonus = .25 if evidence[k] == 2 else .12 if evidence[k] else 0.
        offer(k, a, b, reason, .45 + float(strength[k]) + .25 * gap + bonus)
        occupied[max(start, k-8):k+9] = True

    # Blind, deterministic background audit. Sampling does not depend on any
    # answer. It is a check for systematic misses, not a physical truth set.
    quiet = np.flatnonzero(~occupied & (strength < .25))
    if len(quiet):
        k = quiet[int(row["sha"][:12], 16) % len(quiet)]
        offer(k, k-4, k+4, "background", 0., True)
    return result


def publish(folder, rows):
    """Round-robin recordings, gestures and source folders within each queue."""
    by_file = defaultdict(list)
    for r in rows:
        by_file[(r["audit"], r["sha"])].append(r)
    groups = defaultdict(list)
    for batch in by_file.values():
        for pos, r in enumerate(sorted(batch, key=lambda x: (-x["priority"], x["peak"]))):
            groups[(r["audit"], r["kind"], r["subtype"])].append((pos, r))
    kinds = defaultdict(list)
    for batch in groups.values():
        for index, (_, r) in enumerate(sorted(batch, key=lambda x: (x[0], -x[1]["priority"], x[1]["sha"]))):
            kinds[(r["audit"], r["kind"])].append((index, r))
    merged = []
    for batch in kinds.values():
        for index, (_, r) in enumerate(sorted(batch, key=lambda x: (x[0], -x[1]["priority"], x[1]["subtype"]))):
            merged.append((index, r))
    ordered = [r for _, r in sorted(merged, key=lambda x: (x[0], x[1]["kind"]))]
    # Published only once, before latest.json points at this run.
    (folder / "queue.json").write_text(json.dumps(ordered, separators=(",", ":"), allow_nan=False))
    return dict(policy=POLICY, total=len(rows), by_reason=dict(Counter(r["reason"] for r in rows)))


@lru_cache(maxsize=2)
def _read(path):
    return json.loads(path.read_text())


def pending(folder, reviews, mode="guided", limit=32, offset=0):
    """Review state lives in SQLite. Undo and refresh restore the same order."""
    if mode not in ("guided", "audit"):
        raise ValueError("Choose guided review or blind audit")
    seen = defaultdict(list)
    for r in reviews:
        seen[r["sha"]].append((r["lo"], r["hi"]))
    queue = _read(folder / "queue.json")
    counts = Counter()
    items = []
    for r in queue:
        if r["audit"] != (mode == "audit"):
            continue
        counts["total"] += 1
        if any(a <= r["hi"] and b >= r["lo"] for a, b in seen.get(r["sha"], ())):
            continue
        counts["remaining"] += 1
        counts[r["kind"]] += 1
        if counts["remaining"] > offset and len(items) < limit:
            items.append(r)
    return dict(total=counts["total"], remaining=counts["remaining"],
                tap=counts["TAP"], swipe=counts["SWIPE"], items=items)
