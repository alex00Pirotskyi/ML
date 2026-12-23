"""Offline V10.1 model selection on whole pointer intervals. Never a firmware input."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .. import lp_activity as lp
from . import labels

KINDS = {
    "STRONG_LONG_PRESS": "strong",
    "MID_LONG_PRESS": "mid",
    "SOFT_LONG_PRESS": "soft",
    "DRAG_AND_DROP": "drag",
    "SWIPE": "swipe",
    "LONG_PRESS": "other",
}
RATE = 150
QUIET = 10
COUNT = 4
WINDOW = 300
FOLLOW = 500
# Keep each protocol's share independent of the number of files or gestures.
WEIGHTS = dict(strong=0.30, mid=0.25, soft=0.15, drag=0.15, swipe=0.15)


def pointer_intervals(df):
    """Bounded down/up pairs, merging gaps shorter than 80 ms before filtering."""
    t = lp._time_ms(df)
    t = t - t[0]
    state = pd.to_numeric(df["PointerState"], errors="coerce").to_numpy()
    if not np.isfinite(state).all() or (state < 0).any():
        raise ValueError("Missing pointer states")
    down = state > 0
    pairs = []
    for start, stop in np.flatnonzero(np.diff(np.r_[0, down, 0])).reshape(-1, 2):
        if pairs and t[start] - t[pairs[-1][1]] < 80:
            pairs[-1][1] = stop
        else:
            pairs.append([start, stop])
    # An incomplete press still limits how far the previous release can be observed.
    return [
        (float(t[i]), float(t[j]), float(t[pairs[k + 1][0]]) if k + 1 < len(pairs) else None)
        for k, (i, j) in enumerate(pairs)
        if i and j < len(t)
    ]


def load_markers(m, test=False, repo=None):
    """Re-read only timestamp and pointer columns of checksum-matched source files."""
    base = Path(repo or lp.ROOT).resolve()
    records = {}
    skipped = Counter()
    for fid, r in enumerate(m["records"]):
        if r["kind"] not in KINDS or r["stress"] or (r["fold"] == 0) != test:
            continue
        path = (base / r.get("path", "")).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            skipped["missing_source"] += 1
            continue
        raw = lp.source_bytes(path)
        if sha256(raw).hexdigest() != r["sha"]:
            raise ValueError("Activity recording changed since labeling. Rebuild the snapshot.")
        cols = {"PointerState", "Timestamp", "MonotonicTimeUs"}
        df = pd.read_csv(BytesIO(raw), usecols=cols.__contains__)
        try:
            records[fid] = pointer_intervals(df)
        except (KeyError, ValueError):
            skipped["missing_or_invalid_marker"] += 1
    return records, dict(skipped)


def prepare(m, a, valid, markers, *, test=False, skipped=None):
    """Build common replay windows before any score is available."""
    windows, counts = [], Counter(skipped or {})
    for fid, pairs in markers.items():
        r = m["records"][fid]
        if (r["fold"] == 0) != test or r["stress"]:
            raise ValueError("Wrong split for activity replay")
        kind = KINDS[r["kind"]]
        start = r["offset"]
        sl = slice(start, start + r["frames"])
        t, y = a["t"][sl], a["y"][sl]
        broken = a["gap"][sl].copy()
        broken[1:] |= (np.diff(t) <= 0) | (np.diff(t) > 60)
        if not len(pairs):
            counts["no_markers"] += 1
        for down, up, next_down in pairs:
            if up - down < (80 if kind == "swipe" else 700):
                counts["short"] += 1
                continue
            if next_down is not None and next_down <= up + FOLLOW:
                counts["next_press"] += 1
                continue
            # Only onset confirmation uses the local PSD proposals. Never require a
            # sustained signal or a quiet release to admit a difficult hold.
            lo, hi = t.searchsorted([down - 300, min(up, down + 500)])
            active = (y[lo:hi] == labels.ACTIVE) & valid[sl][lo:hi].astype(bool)
            if not ((active[1:] & active[:-1]) & ~broken[lo + 1 : hi, None]).any():
                counts["unconfirmed"] += 1
                continue
            first = up if kind == "swipe" else down + WINDOW
            left = t.searchsorted(first, side="right") - 1
            right = t.searchsorted(up + FOLLOW)
            if left < 0 or right >= len(t) or broken[left + 1 : right + 1].any():
                counts["gap_or_end"] += 1
                continue
            if not valid[sl][left : right + 1].all() or (y[left : right + 1] < labels.UNCERTAIN).any():
                counts["invalid"] += 1
                continue
            windows.append((fid, kind, r["pose"], down, up, start + left, start + right))
    return Replay(windows, a["t"], counts)


def mean(values, weights):
    return float(np.average(values, weights=weights))


class Replay:
    """Carry the latest fresh PSD score to each simulated handler invocation."""

    def __init__(self, windows, times, excluded, hz=RATE):
        self.windows = windows
        self.excluded = dict(excluded)
        self.hz = hz
        self.frames = np.empty(0, dtype=np.int64)
        if not windows:
            return
        frames, offsets, lengths = [], [], []
        for _, kind, _, down, up, left, right in windows:
            first = 0 if kind == "swipe" else down + WINDOW - up
            grid = first + np.arange(int(np.floor((FOLLOW - first) * hz / 1000)) + 1) * (1000.0 / hz)
            calls = up + grid
            calls[0] = up if kind == "swipe" else down + WINDOW
            obs = times[left : right + 1].searchsorted(calls, side="right") - 1
            if obs.min() < 0:
                raise ValueError("Replay would use a future spectrum")
            frames.append(left + obs)
            offsets.append(grid)
            lengths.append(len(grid))
        self.frames, self.take = np.unique(np.concatenate(frames), return_inverse=True)
        self.time = np.concatenate(offsets)
        self.start = np.cumsum(lengths) - lengths
        self.end = self.start + lengths
        self.files = np.array([r[0] for r in windows])
        self.kind = np.array([r[1] for r in windows])
        self.pose = np.array([r[2] for r in windows])
        self.groups = {}
        for name in np.unique(self.kind):
            ids = np.flatnonzero(self.kind == name)
            owners = self.files[ids]
            self.groups[name] = (ids, 1 / np.bincount(owners)[owners])
        self.duration = np.array([r[4] - r[3] for r in windows])
        self.core = self.time < -WINDOW
        self.after = (self.time >= 200 - 1e-6) & (self.time < 400 - 1e-6)
        self.after_count = np.add.reduceat(self.after, self.start)

    def cells(self):
        return (self.frames[:, None] * 3 + np.arange(3)).ravel()

    def measure(self, q, *, details=False, file_rates=None):
        result = dict(score=None, groups={}, events=len(self.windows))
        if details:
            result.update(hz=self.hz, quiet=QUIET, consecutive=COUNT, excluded=self.excluded)
        if not len(self.windows):
            return result
        if (
            q.shape != (len(self.frames), 3)
            or not np.isfinite(q).all()
            or np.any(q < 0)
            or np.any(q > 100)
        ):
            raise ValueError("Incomplete scores in activity replay")
        low = ((q <= QUIET).sum(1) >= 2)[self.take]
        ready = low.copy()
        for i in range(1, COUNT):
            ready[i:] &= low[:-i]
        # Each marker starts a new simulated press. No cross-trial samples.
        for i in range(COUNT - 1):
            ready[self.start + i] = False
        when = np.minimum.reduceat(np.where(ready, self.time, np.inf), self.start)
        early = when < -WINDOW - 1e-6
        timely = (~early) & (when <= WINDOW + 1e-6)
        # Early, stuck and unobserved releases earn no speed credit.
        speed = np.where(early, 0.0, 1 - np.clip(when / FOLLOW, 0, 1))
        quiet = np.add.reduceat(low & self.after, self.start) / self.after_count
        live = (q.max(axis=1) >= 25)[self.take]
        coverage = np.add.reduceat(live & self.core, self.start) / np.maximum(
            1, np.add.reduceat(self.core, self.start)
        )
        total = mass = 0.0
        for name, (ids, w) in self.groups.items():
            held = name != "swipe"
            good = mean(timely[ids], w)
            fast = mean(speed[ids], w)
            recovered = mean(quiet[ids] * ~early[ids], w)
            survive = mean(~early[ids], w) if held else None
            sensitive = mean(coverage[ids], w) if held else None
            if name == "swipe":
                score = 0.55 * good + 0.30 * fast + 0.15 * recovered
            else:
                score = 0.35 * good + 0.25 * survive + 0.15 * fast + 0.15 * sensitive + 0.10 * recovered
            weight = WEIGHTS.get(name, 0.05)
            mass += weight
            total += weight * score
            row = dict(
                n=len(ids),
                files=len(np.unique(self.files[ids])),
                timely=good,
                survival=survive,
                coverage=sensitive,
                speed=fast,
                quiet_200_400=mean(quiet[ids], w),
                recovered=recovered,
            )
            if file_rates is not None:
                _, inverse = np.unique(self.files[ids], return_inverse=True)
                file_rates[str(name)] = np.bincount(inverse, weights=timely[ids]) / np.bincount(inverse)
            if details:
                observed = when[ids]
                timed = observed[np.isfinite(observed) & ~early[ids]]
                row.update(
                    early=int(early[ids].sum()),
                    on_time=int(timely[ids].sum()),
                    late=int(((observed > WINDOW + 1e-6) & np.isfinite(observed)).sum()),
                    unseen=int(np.isinf(observed).sum()),
                    median_ms=float(np.median(timed)) if len(timed) else None,
                    p90_ms=float(np.percentile(timed, 90)) if len(timed) else None,
                    longest_ms=float(self.duration[ids].max()),
                )
            result["groups"][str(name)] = row
        result["score"] = total / mass
        if details:
            result["positions"] = {}
            for pose in ("horizontal", "vertical", "reverse"):
                use = (self.pose == pose) & (self.kind != "swipe")
                if use.any():
                    result["positions"][pose] = dict(
                        n=int(use.sum()),
                        files=len(np.unique(self.files[use])),
                        early=int(early[use].sum()),
                        timely=int(timely[use].sum()),
                    )
        return result


def paired_files(current, previous):
    """Same events in each file. Report whether the timely fraction rose or fell."""
    result = {}
    for name, rates in current.items():
        delta = rates - previous[name]
        result[name] = dict(
            improved=int((delta > 0).sum()), tied=int((delta == 0).sum()), worse=int((delta < 0).sum())
        )
    return result


def shortfall(replay, baseline):
    """Discourage buying faster releases by breaking previously reliable holds."""
    excess = [0.0]
    for name in ("strong", "mid", "soft"):
        if name in baseline["groups"]:
            before, after = baseline["groups"][name], replay["groups"][name]
            excess.extend(
                [
                    before["survival"] - after["survival"] - 0.02,
                    before["coverage"] - after["coverage"] - 0.01,
                ]
            )
    return max(excess)


def objective(rmse, pooled, orientation, replay, baseline):
    """V10.1 selection. Protocol weights are fixed before the first trial."""
    if replay["score"] is None:
        raise ValueError("No whole gestures for V10.1 model selection")
    pose = orientation["score"]
    if pose is None:
        pose = pooled
    return (
        0.55 * (1 - replay["score"])
        + 0.20 * (1 - pose)
        + 0.08 * (1 - pooled)
        + 0.17 * rmse
        + 0.30 * shortfall(replay, baseline)
    )


def enqueue(study, baseline):
    """Trial 1 exactly replays the bundled V10 hyperparameters on this snapshot."""
    for rest, recovery, memory in (
        (1.0, 1.0, 1.0),
        (1.0, 3.0, 0.3),
        (0.65, 4.0, 0.12),
        (1.5, 2.0, 0.65),
        (0.8, 1.0, 0.05),
    ):
        study.enqueue_trial(
            dict(baseline, rest_weight=rest, recovery_weight=recovery, history_gain=memory)
        )
