"""Electrode-time and electrode-event metrics. A neighbor cannot earn a hit."""

import numpy as np
import pandas as pd
from ..activity_v8.scoring import pct, rate, group_rates, fraction
from .. import lp_activity as lp
from .labels import ACTIVE, REST, INVALID, UNCERTAIN, ARTIFACT
from . import SEED, train

BUDGETS = (1, 3, 5)


def quantize(v):
    return np.where(v < 0, -1, np.asarray(v, "f4") * np.float32(100)).astype("i2")


def limits(values):
    if len(values) < 2:
        return None
    draws = np.random.default_rng(SEED).choice(values, (1000, len(values))).mean(1)
    return np.percentile(draws, [2.5, 97.5]).tolist()


def edges(mask, gap):
    b = np.flatnonzero(mask & (gap | np.r_[True, ~mask[:-1]]))
    e = np.flatnonzero(mask & np.r_[gap[1:] | ~mask[1:], True]) + 1
    return b, e


def groups(owners, hit, mask):
    rates = group_rates(owners, hit, mask)
    v = [n / d for n, d in rates.values()]
    adequate = [n / d for n, d in rates.values() if d >= 30]
    return dict(
        **rate(mask, hit),
        macro=float(np.mean(v)) if v else None,
        worst=float(min(adequate)) if adequate else None,
        ci95=limits(v),
        wearers=rates
    )


class Local:
    def __init__(self, a, meta, idx, reviewed=False):
        self.idx = idx
        self.n = len(idx)
        t = a["t"][idx]
        gap = a["gap"][idx].copy()
        gap[0] = True
        gap[1:] |= np.diff(idx) != 1
        dt = np.r_[np.where(gap[1:], 0.0, np.diff(t)), 0.0]
        self.gap = np.tile(gap, 3)
        self.dt = np.tile(dt.astype("f4"), 3)
        self.t = np.tile(t, 3)
        y = a["y"][idx]
        if reviewed:
            y = np.where(a["manual"][idx], y, UNCERTAIN)
        self.pos = (y == ACTIVE).T.ravel()
        self.artifact = (y == ARTIFACT).T.ravel()
        self.rest = (
            (y == REST).T.ravel()
            if reviewed
            else (
                (meta["quiet"][idx] & (t >= 1000))[:, None] & ~np.isin(y, [INVALID, ACTIVE, ARTIFACT])
            ).T.ravel()
        )
        if not reviewed and "manual" in a:
            self.rest &= ~(a["manual"][idx] & (y == UNCERTAIN)).T.ravel()
        self.rest_time = float(self.dt[self.rest].sum(dtype="f8"))
        self.uncertain = (
            int(((y == UNCERTAIN) & (a["z"][idx] > 0.7) & (a["rise"][idx] < 3.5)).sum())
            if not reviewed
            else None
        )
        self.b, self.e = edges(self.pos, self.gap)
        self.faint = np.zeros(len(self.b), bool)
        if "faint" in a:
            self.faint = np.logical_or.reduceat(a["faint"][idx].T.ravel() & self.pos, self.b)
        self.length = self.e - self.b
        self.duration = self.t[self.e - 1] - self.t[self.b] + self.dt[self.e - 1]
        self.channel = self.b // self.n
        self.owner = meta["person"][idx[self.b % self.n]]
        protocol = meta["protocol"][idx[self.b % self.n]]
        self.pose = meta["reverse"][idx[self.b % self.n]]
        self.effort = {
            k: protocol == meta["kinds"].index(k.upper() + "_LONG_PRESS")
            for k in ("soft", "mid", "strong")
            if k.upper() + "_LONG_PRESS" in meta["kinds"]
        }
        self.isolated = (
            np.maximum.reduceat(np.where(self.pos, np.tile((y == ACTIVE).sum(1), 3), 0), self.b) == 1
        )
        if reviewed:
            # An unreviewed neighbor cannot confirm isolation.
            incomplete = np.tile(~np.isin(y, [ACTIVE, REST]).all(1), 3)
            self.isolated &= ~np.logical_or.reduceat(incomplete & self.pos, self.b)
        values = a["z"][idx].T.ravel()[self.pos]
        self.strength = (
            pd.Series(values).groupby(np.repeat(np.arange(len(self.b)), self.length)).median().to_numpy()
        )
        self.cut = float(np.percentile(self.strength, 25)) if len(self.b) else None
        rise = a["rise"][idx].T.ravel()
        self.peak = np.maximum.reduceat(np.where(self.pos, rise, -np.inf), self.b)
        old = a["old"][idx].T.ravel()
        self.audit = {}
        for k, db in [("below_3_5", 3.5), ("below_6_25", 6.25), ("all", np.inf)]:
            use = self.pos & (rise < db)
            self.audit[k] = dict(
                proposed_or_reviewed_frames=int(use.sum()),
                old_zero=int((use & (old == 0)).sum()),
                old_masked=int((use & (old < 0)).sum()),
                old_below_015=int((use & (old >= 0) & (old < 0.15)).sum()),
            )

    def curve(self, q, cut):
        values = q.T.ravel()
        peak = np.maximum.reduceat(np.where(self.pos, values, -1), self.b)
        weak = (self.strength <= cut) | self.faint
        rest = values[self.rest]
        time = self.dt[self.rest]
        restgap = self.gap[self.rest].copy()
        if len(restgap):
            restgap[0] = True
            restgap[1:] |= np.diff(np.flatnonzero(self.rest)) != 1
        rows = []
        for threshold in range(101):
            hit = peak >= threshold
            by = group_rates(self.owner, hit, weak)
            high = rest >= threshold
            episodes = int((high & (restgap | np.r_[True, ~high[:-1]])).sum()) if high.size else 0
            rows.append(
                dict(
                    threshold=threshold,
                    weak_hits=int(hit[weak].sum()),
                    weak_events=int(weak.sum()),
                    weak_macro=float(np.mean([n / d for n, d in by.values()])) if by else None,
                    occupancy=fraction(time[high].sum(dtype="f8"), self.rest_time),
                    episodes_per_min=fraction(60000 * episodes, self.rest_time),
                )
            )
        return rows

    def report(self, q, threshold, cut, detail=False):
        v = q.T.ravel()
        live = v >= threshold
        hits = live & self.pos
        active_time = np.cumsum(np.r_[0.0, self.dt * hits], dtype="f8")
        lengths = np.cumsum(np.r_[0.0, self.dt * self.pos], dtype="f8")
        idx = np.flatnonzero(hits)
        first = np.r_[idx, len(v)][idx.searchsorted(self.b)]
        hit = first < self.e
        weak = (self.strength <= cut) | self.faint
        starts = live & (self.gap | np.r_[True, ~live[:-1]])
        crossing = np.logical_or.reduceat(starts & self.pos, self.b)
        on = self.t[first[hit]] - self.t[self.b[hit]]
        # First quiet time at or after an observed end, censored at a new
        # event, invalid score, gap, recording end or electrode change.
        ended = self.e < len(v)
        stop = np.flatnonzero((~live) | self.gap | (self.pos & np.r_[True, ~self.pos[:-1]]))
        stop = np.r_[stop, len(v)]
        next_i = stop[stop.searchsorted(self.e)]
        safe = np.minimum(next_i, len(v) - 1)
        timed = hit & ended & (next_i < len(v)) & ~self.gap[safe] & ~self.pos[safe] & (v[safe] >= 0)
        recovery = self.t[next_i[timed]] - self.t[self.e[timed]]
        longest = np.zeros(len(hit))
        b, e = edges(self.pos & ~live, self.gap)
        if len(b):
            misses = self.t[e - 1] - self.t[b] + self.dt[e - 1]
            np.maximum.at(longest, self.b.searchsorted(b, side="right") - 1, misses)
        rest_on, _ = edges(live & self.rest, self.gap)

        def coverage(which):
            start = self.b[which]
            end = self.e[which]
            return fraction(
                (active_time[end] - active_time[start]).sum(), (lengths[end] - lengths[start]).sum()
            )

        long = self.duration >= 500
        result = dict(
            threshold=int(threshold),
            events=int(len(hit)),
            missed=int((~hit).sum()),
            overall=rate(np.ones(len(hit), bool), hit),
            weak=groups(self.owner, hit, weak),
            weak_crossing=rate(weak, crossing),
            weak_coverage=coverage(weak),
            isolated=rate(self.isolated, hit),
            weak_isolated=rate(weak & self.isolated, hit),
            weak_median_rise_cut=float(cut),
            below_3_5_db=rate(self.peak < 3.5, hit),
            below_6_25_db=rate(self.peak < 6.25, hit),
            single=rate(self.length == 1, hit),
            brief=rate(self.duration < 60, hit),
            sustained=rate(long, hit),
            sustained_coverage=coverage(long),
            longest_missed_ms=float(longest.max(initial=0)),
            gap_ms=pct(longest[long]),
            onset_ms=pct(on),
            weak_onset_ms=pct(self.t[first[hit & weak]] - self.t[self.b[hit & weak]]),
            recovery_ms=pct(recovery),
            recovery_censored=int((hit & ~timed).sum()),
            quiet_minutes=self.rest_time / 60000,
            occupancy=fraction(self.dt[self.rest & live].sum(dtype="f8"), self.rest_time),
            episodes=len(rest_on),
            episodes_per_min=fraction(len(rest_on) * 60000, self.rest_time),
            invalid_seconds=float(self.dt[v < 0].sum(dtype="f8") / 1000),
            artifact_frames=int(self.artifact.sum()),
            artifact_response=fraction((self.artifact & live).sum(), self.artifact.sum()),
            uncertain_low_frames=self.uncertain,
            effort={k: rate(mask, hit) for k, mask in self.effort.items()},
            channels=[rate(self.channel == c, hit) for c in range(3)],
        )
        if self.faint.any():
            result["reviewed_faint"] = rate(self.faint, hit)
        if detail:
            for key, mask in [("quiet_scores", self.rest), ("weak_scores", np.tile(False, len(v)))]:
                if key == "weak_scores":
                    mask[self.pos] = np.repeat(weak, self.length)
                scored = v[mask & (v >= 0)]
                result[key] = dict(
                    n=len(scored),
                    p10_50_90=np.percentile(scored, [10, 50, 90]).tolist() if len(scored) else None,
                    scores_39_40=int(np.isin(scored, [39, 40]).sum()),
                )
            result["rise_bins"] = {}
            for low, high in zip(
                [-np.inf, 1.25, 1.7, 2, 3, 4, 6, 8], [1.25, 1.7, 2, 3, 4, 6, 8, np.inf]
            ):
                mask = (self.strength >= low) & (self.strength < high)
                stat = groups(self.owner, hit, mask)
                stat["people"] = len(stat.pop("wearers"))
                stat["coverage"] = coverage(mask)
                result["rise_bins"][str(low)] = stat
            result["reverse_weak"] = rate(weak & self.pose, hit)
            result["quiet_invalid_seconds"] = float(self.dt[self.rest & (v < 0)].sum(dtype="f8") / 1000)
            result["weak_unavailable"] = int(
                (weak & ~np.logical_or.reduceat((v >= 0) & self.pos, self.b)).sum()
            )
            order = np.flatnonzero(weak & ~hit)
            order = order[np.argsort(-self.duration[order], kind="stable")[:12]]
            result["misses"] = [
                dict(
                    frame=int(self.idx[self.b[i] % self.n]),
                    channel=int(self.channel[i]),
                    ms=float(self.duration[i]),
                )
                for i in order
            ]
        else:
            result["weak"].pop("wearers")
        return result


def thresholds(curve):
    return {
        str(p): next(
            (r["threshold"] for r in curve if r["occupancy"] is not None and r["occupancy"] <= p / 100),
            101,
        )
        for p in BUDGETS
    }


def oof(meta, folder, names):
    dev = np.flatnonzero(meta["fold"] > 0)
    result = {name: np.full((len(dev), 3), -1, "i2") for name in names}
    for f in train.FOLDS:
        with np.load(folder / (str(f) + ".npz")) as z:
            np.testing.assert_array_equal(z["idx"], np.flatnonzero(meta["fold"] == f))
            for name in names:
                result[name][dev.searchsorted(z["idx"])] = quantize(z[name])
    return result


def compare(m, a, meta, folder, names, reviewed=False, progress=print):
    dev = Local(a, meta, np.flatnonzero(meta["fold"] > 0), reviewed=reviewed)
    if dev.cut is None or dev.rest_time <= 0:
        raise ValueError("Need weak events and quiet time")
    scores = oof(meta, folder, names)
    curves = {}
    table = {}
    for j, (name, q) in enumerate(scores.items()):
        progress("Matched quiet time · " + name, j + 1, len(names))
        curve = curves[name] = dev.curve(q, dev.cut)
        table[name] = {key: dev.report(q, t, dev.cut) for key, t in thresholds(curve).items()}

    def rank(name):
        rows = table[name]
        val = lambda p: rows[p]["weak"]["macro"]
        return (
            0.25 * val("1") + 0.5 * val("3") + 0.25 * val("5"),
            rows["3"]["weak"]["worst"] or 0,
            -len(train.SPECS[name]),
        )

    selection = dict(
        winner=max(table, key=rank), cut=dev.cut, table=table, audit=dev.audit, reviewed=reviewed
    )
    lp.atomic_json(folder / "selection.json", selection)
    lp.atomic_json(folder / "curves.json", curves)
    return selection
