"""V12 file-balanced hold stability and development-only label refinements."""

import numpy as np

from . import effort, labels, timing


def refine(m, a, plan, valid, events):
    """Change only automated, locally supported labels inside confirmed holds."""
    release = plan["release"].reshape(-1, 3).copy()
    target = plan["target"].reshape(-1, 3).copy()
    manual = a.get("manual")
    adjusted = deboosted = 0
    for fid, kind, _, down, up, left, right in events.windows:
        if kind not in effort.CENTERS:
            continue
        r = m["records"][fid]
        if not r["fold"] or r["quiet"] or r["stress"]:
            raise ValueError("Reserved file in stability targets")
        sl = slice(left, right + 1)
        t = a["t"][sl]
        inside = (t >= down + timing.WINDOW) & (t < up - timing.WINDOW) & ~a["gap"][sl]
        eligible = inside[:, None] & valid[sl].astype(bool)
        if manual is not None:
            eligible &= ~manual[sl]
        # Rest on one electrode is possible during a hold. Keep its zero
        # target, but don't reserve or upweight it as a finger release.
        blocked = release[sl] & eligible & (a["y"][sl] == labels.REST)
        deboosted += int(blocked.sum())
        release[sl][blocked] = False
        if len(t) < 5:
            continue
        # Smooth isolated target noise without bridging rest, bad contact,
        # unconfirmed labels, stale measurements or gaps on this channel.
        y = target[sl]
        good = eligible & (y > 0) & (a["rise"][sl] > 0)
        good &= (a["y"][sl] == labels.ACTIVE) | plan["recovered"].reshape(-1, 3)[sl]
        if r["clock"] == "changed PSD":
            raw = a["raw"][sl]
            good[0] = False
            good[1:] &= (raw[1:] != raw[:-1]).any(axis=2)
        window = np.lib.stride_tricks.sliding_window_view
        coherent = window(good, 5, axis=0).all(axis=-1)
        span = t[4:] - t[:-4]
        coherent &= ((span >= 40) & (span <= 180))[:, None]
        mid = y[2:-2]
        median = np.median(window(y, 5, axis=0)[coherent], axis=-1)
        delta = np.clip(median - mid[coherent], -0.15, 0.15)
        mid[coherent] += 0.5 * delta
        adjusted += int(np.count_nonzero(delta))
    return dict(
        plan,
        release=release.ravel(),
        target=target.ravel(),
        refinement={"removed_release_boost": deboosted, "smoothed": adjusted},
    )


class Stability:
    """Compare samples within the same hold, giving each file the same weight."""

    def __init__(self, replay):
        self.groups = {}
        if not replay.windows:
            return
        lag = max(1, round(0.1 * replay.hz))
        width = (replay.hz + 9) // 10
        for k in effort.CENTERS:
            if k not in replay.groups:
                continue
            ids, weights = replay.groups[k]
            indices, owners, eligible, changes, change_weights = [], [], [], [], []
            for i, w in zip(ids, weights):
                sl = slice(replay.start[i], replay.end[i])
                core = replay.take[sl][replay.core[sl]]
                if len(core) >= width:
                    indices.append(core)
                    owners.extend([len(eligible)] * (len(core) - width + 1))
                    eligible.append(w)
                if len(core) > lag:
                    changes.append((core[:-lag], core[lag:]))
                    change_weights.append(
                        np.full(len(core) - lag, w / (len(core) - lag))
                    )
            if not indices:
                continue
            # Windows ending before the first possible full span in each hold
            # never count as dropouts, including at adjacent hold boundaries.
            starts = np.cumsum([0] + [len(v) for v in indices[:-1]])
            ends = np.concatenate(
                [np.arange(s + width, s + len(v) + 1) for s, v in zip(starts, indices)]
            )
            change = None
            if changes:
                a, b = map(np.concatenate, zip(*changes))
                change = a, b, np.concatenate(change_weights)
            self.groups[k] = (
                np.concatenate(indices),
                ends,
                ends - width,
                np.array(owners),
                eligible,
                change,
            )

    def measure(self, q):
        if not self.groups:
            return {}
        peak = q.max(axis=1).astype(np.int16)
        result = {}
        for k, (idx, end, start, owners, weights, change) in self.groups.items():
            above = np.r_[0, np.cumsum(peak[idx] >= 25)]
            hits = (
                np.bincount(owners[above[end] == above[start]], minlength=len(weights))
                > 0
            )
            jitter = None
            if change is not None:
                a, b, w = change
                jitter = float(np.average(abs(peak[a] - peak[b]), weights=w))
            result[k] = {
                "jitter": jitter,
                "dropouts": float(np.average(hits, weights=weights)),
            }
        return result


def loss(original, stability, zones, relaxed):
    """Charge for interruptions, score fluctuation and high quiet excursions."""
    out = original + 0.5 * sum(relaxed["fractions"][2:])
    for i, name in enumerate(effort.LEVELS[1:], 1):
        s = stability[name]
        z = zones[name]
        weight = 0.20 if name == "soft" else 0.40
        out += weight * (0.23 * s["dropouts"] + 0.011 * (s["jitter"] or 0))
        out += 0.002 * max(
            0, i * 25 - z["median"], z["median"] - (100 if i == 3 else i * 25 + 24)
        )
    return float(out)


def penalty(candidate, base):
    """Protect the V11.1 operating point on the *same* validation files."""
    parts = []

    def shortfall(key, now, ref, tol, factor):
        parts.append(factor * max(0, ref[key] - now[key] - tol))

    cq, bq = (r["exposure"]["quiet"] for r in (candidate, base))
    shortfall("zero", cq, bq, 0.003, 4)
    shortfall("high", bq, cq, 0.001, 6)
    if candidate["exposure"]["between"]:
        shortfall(
            "high",
            base["exposure"]["between"],
            candidate["exposure"]["between"],
            0.004,
            2,
        )
    for k in ("mid", "strong", "soft", "swipe", "drag"):
        c, b = candidate["groups"][k], base["groups"][k]
        core = k in ("mid", "strong")
        shortfall("timely", c, b, 0.015, 1.2 if k != "soft" else 0.4)
        if k != "swipe":
            shortfall("coverage", c, b, 0.006 if core else 0.02, 2 if core else 0.8)
            shortfall("survival", c, b, 0.009 if core else 0.02, 2 if core else 0.6)
    for key in base["poses"]:
        shortfall(key, candidate["poses"], base["poses"], 0.025, 0.45)
    return float(sum(parts))


def changes(original, candidate):
    """Count decisions per valid electrode. Exclude warmup and missing spectra."""
    np.testing.assert_array_equal(original >= 0, candidate >= 0)
    valid = original >= 0
    a, b = original[valid], candidate[valid]
    return {
        "valid": int(valid.sum()),
        "score": int((a != b).sum()),
        "exact_zero": int(((a == 0) != (b == 0)).sum()),
        "release": int(((a <= timing.QUIET) != (b <= timing.QUIET)).sum()),
        "active": int(((a >= 25) != (b >= 25)).sum()),
        "mid": int(((a >= 50) != (b >= 50)).sum()),
        "strong": int(((a >= 75) != (b >= 75)).sum()),
    }


def by_pose(events, q):
    """Hold coverage by effort and orientation. Keep missing combinations empty."""
    if not events.windows:
        return {}
    active = q.max(axis=1)[events.take] >= 25
    samples = np.add.reduceat(events.core, events.start)
    hits = np.add.reduceat(active & events.core, events.start)
    result = {}
    for name in effort.CENTERS:
        result[name] = {}
        for pose in ("horizontal", "vertical", "reverse"):
            use = (events.kind == name) & (events.pose == pose) & (samples > 0)
            if not use.any():
                continue
            files, idx = np.unique(events.files[use], return_inverse=True)
            weights = 1 / np.bincount(idx)[idx]
            result[name][pose] = {
                "n": int(use.sum()),
                "files": len(files),
                "coverage": float(
                    np.average(hits[use] / samples[use], weights=weights)
                ),
            }
    return result
