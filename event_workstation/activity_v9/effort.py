"""V11.1 uses the instructed effort as weak supervision during a confirmed hold."""

import numpy as np

from . import labels, timing

LEVELS = ("relaxed", "soft", "mid", "strong")
CENTERS = {"soft": 0.375, "mid": 0.625, "strong": 0.875}


def relabel(m, a, plan, valid, events):
    """Blend local positive targets with effort cues. Preserve the quiet and manual labels."""
    target = plan["target"].reshape(-1, 3).copy()
    manual = a.get("manual")
    recovered = plan["recovered"].reshape(-1, 3).copy()
    weak = plan["weak"].reshape(-1, 3).copy()
    added = 0
    counts = dict.fromkeys(CENTERS, 0)
    for fid, kind, _, down, up, left, right in events.windows:
        if kind not in CENTERS:
            continue
        record = m["records"][fid]
        if not record["fold"] or record["stress"] or record["quiet"]:
            raise ValueError("Effort labels require development hold recordings")
        sl = slice(left, right + 1)
        t = a["t"][sl]
        interior = (t >= down + timing.WINDOW) & (t < up - timing.WINDOW) & ~a["gap"][sl]
        y = target[sl]
        # Rescue a faint soft sample only inside a run of elevated local
        # spectra with two active neighbours. No extension into rest or a gap.
        if kind == "soft" and len(t) >= 5:
            z, raw, lab = a["z"][sl], a["raw"][sl], a["y"][sl]
            coherent = interior[:, None] & valid[sl].astype(bool) & (z > 0.55) & (a["rise"][sl] > 0.5)
            coherent &= (lab == labels.ACTIVE) | (lab == labels.UNCERTAIN)
            if manual is not None:
                coherent &= ~manual[sl]
            if record["clock"] == "changed PSD":
                coherent[1:] &= np.any(raw[1:] != raw[:-1], axis=2)
            window = np.lib.stride_tricks.sliding_window_view
            good = window(coherent, 5, axis=0).all(axis=-1)
            good &= window(lab == labels.ACTIVE, 5, axis=0).sum(axis=-1) >= 2
            span = t[4:] - t[:-4]
            good &= ((span >= 40) & (span <= 180))[:, None]
            new = np.zeros_like(coherent)
            new[2:-2] = good & (lab[2:-2] == labels.UNCERTAIN) & (y[2:-2] < 0)
            y[new] = -np.expm1(-0.5 * z[new])
            recovered[sl][new] = True
            weak[sl][new] = True
            added += int(new.sum())
        # Never copy the full recording label onto quiet electrodes.
        use = interior[:, None] & valid[sl].astype(bool) & (y > 0)
        use &= (a["y"][sl] == labels.ACTIVE) | recovered[sl]
        if manual is not None:
            use &= ~manual[sl]
        # Local amplitude still matters, especially on the weaker electrodes.
        # A quiet electrode never inherits a positive score from the other two.
        local = y[use]
        blend = 0.55 * np.minimum(1.0, local / 0.4)
        y[use] = local + blend * (CENTERS[kind] - local)
        counts[kind] += int(use.sum())
    counts["additional_soft"] = added
    return dict(
        plan, target=target.ravel(), weak=weak.ravel(), recovered=recovered.ravel(), effort_counts=counts
    )


class Zones:
    """Average handler samples per hold, then holds per file. Include missed holds."""

    def __init__(self, events):
        self.groups = {}
        if not events.windows:
            return
        for kind in CENTERS:
            if kind not in events.groups:
                continue
            ids, weight = events.groups[kind]
            ii, ww = [], []
            for i, w in zip(ids, weight):
                start, end = events.start[i], events.end[i]
                core = events.take[start:end][events.core[start:end]]
                if len(core):
                    ii.append(core)
                    ww.append(np.full(len(core), w / len(core)))
            if ii:
                weights = np.concatenate(ww)
                self.groups[kind] = (np.concatenate(ii), weights / weights.sum())

    def measure(self, q):
        result = {}
        if not self.groups:
            return result
        peak = q.max(axis=1)
        for k, (at, weights) in self.groups.items():
            hist = np.bincount(peak[at], weights=weights, minlength=101)
            center = CENTERS[k] * 100
            result[k] = dict(
                fractions=[float(x.sum()) for x in np.split(hist, [25, 50, 75])],
                mean=float(hist @ np.arange(101)),
                median=int(np.searchsorted(hist.cumsum(), 0.5)),
                center_error=float(hist @ np.abs(np.arange(101) - center)),
            )
        return result


def relaxed(exposure, q):
    """Joint peak on fully valid relaxed samples with equal weight per file."""
    cells, _, weights = exposure.groups["quiet"]
    if not len(cells):
        return None
    hist = np.bincount(q[cells].max(axis=1), weights=weights, minlength=101) / weights.sum()
    return dict(
        fractions=[float(x.sum()) for x in np.split(hist, [25, 50, 75])],
        mean=float(hist @ np.arange(101)),
        median=int(np.searchsorted(hist.cumsum(), 0.5)),
    )


def objective(original, exposure, groups, zones):
    """Keep the V11 priorities and reward hitting the intended band throughout each hold."""
    q = exposure["quiet"]
    loss = original
    loss += 1.6 * max(0.0, q["high"] - 0.06) + max(0.0, 0.925 - q["zero"])
    if exposure["between"]:
        loss += 0.35 * max(0.0, exposure["between"]["high"] - 0.30)
    for name, mass, coverage, survival in (
        ("strong", 0.14, 0.93, 0.84),
        ("mid", 0.17, 0.91, 0.74),
        ("soft", 0.13, 0.81, 0.50),
    ):
        data, z = groups[name], zones[name]
        hit = z["fractions"][LEVELS.index(name)]
        loss += mass * (0.65 * (1 - hit) + 0.35 * z["center_error"] / 50)
        loss += 0.55 * max(0, coverage - data["coverage"])
        loss += 0.35 * max(0, survival - data["survival"])
    return float(loss)


def scale_rank(metrics):
    """Prefer a typical reading in each intended band and protect the least accurate band."""
    outside = 0
    worst_hit = 1.0
    for i, name in enumerate(LEVELS[1:], 1):
        zone = metrics["zones"][name]
        outside += min(3, zone["median"] // 25) != i
        worst_hit = min(worst_hit, zone["fractions"][i])
    return outside, metrics["loss"] + 0.1 * (1 - worst_hit)


def calibrate(measure, pred, initial):
    """Scale already active predictions while keeping the quiet and release decisions identical."""
    best = initial
    for low in range(2, 9):
        for high in range(12, 21):
            for mix in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90):
                params = dict(initial["params"], zone_low=low, zone_high=high, zone_mix=mix)
                result = measure(pred, params)
                if result["groups"] != initial["groups"] or result["exposure"] != initial["exposure"]:
                    raise ValueError("Effort scaling changed detection or release")
                if result["loss"] < initial["loss"] and scale_rank(result) < scale_rank(best):
                    best = dict(params=params, **result)
    return best
