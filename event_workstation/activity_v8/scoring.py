"""Score detection on the native clock. No pointer, cue or handler inputs."""

import ctypes
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import chi2

from ..activity_export import _compile
from .labels import ACTIVE, REST, INVALID, ARTIFACT, spans
from . import SEED

BUDGET = 0.1
EFFORT = ("SOFT_LONG_PRESS", "MID_LONG_PRESS", "STRONG_LONG_PRESS")


@lru_cache(maxsize=1)
def detector():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "events.c").write_text("""
#include <stdint.h>
int episodes(int n,const int16_t *q,const uint8_t *gap,int threshold,int32_t *on,int32_t *off){
    int count=0,previous=-1,active=0;
    for(int i=0;i<n;i++){
        if(gap[i] || q[i]<0){
            if(active)off[count-1]=-i;
            active=0; previous=-1;
            if(q[i]<0)continue;
        }
        int above=q[i]>=threshold;
        if(above==previous && active!=above){
            active=above;
            if(above)on[count++]=i;
            else off[count-1]=i;
        }
        previous=above;
    }
    if(active)off[count-1]=-n;
    return count;
}
""")
        _compile(root, ["-O3", "-shared", "-fPIC", "events.c", "-o", "events.so"])
        f = ctypes.CDLL(str(root / "events.so")).episodes
        ptr = lambda typ: np.ctypeslib.ndpointer(typ, flags="C_CONTIGUOUS")
        f.argtypes = [ctypes.c_int, ptr("i2"), ptr("u1"), ctypes.c_int, ptr("i4"), ptr("i4")]
        return f


def episodes(q, gap, threshold):
    """Negative end is a censoring boundary, never a confirmed quiet decision."""
    on = np.empty(len(q) // 2 + 1, "i4")
    off = np.empty_like(on)
    n = detector()(
        len(q), np.ascontiguousarray(q, "i2"), np.ascontiguousarray(gap, "u1"), threshold, on, off
    )
    return on[:n], off[:n]


def pct(x):
    return [round(float(v), 2) for v in np.percentile(x, [50, 90])] if len(x) else [None, None]


def fraction(n, d):
    return float(n / d) if d else None


def alarms(q, gap, rest, dt, threshold):
    # Only observe scores inside the exposure. A carry-in that stays high
    # for two samples also counts. No credit for masking valid rest.
    start, end = episodes(np.where(rest, q, -1), gap, threshold)
    cum = np.r_[0.0, np.cumsum(dt * rest)]
    times = cum[abs(end)] - cum[start]
    minutes = float(cum[-1] / 60000.0)
    return dict(
        alarms=len(start),
        minutes=minutes,
        per_min=fraction(len(start), minutes),
        false_fraction=fraction(times.sum(), cum[-1]),
        longest_ms=float(times.max(initial=0)),
        upper95_per_min=fraction(0.5 * chi2.ppf(0.95, 2 * (len(start) + 1)), minutes),
    )


def threshold_curve(q, gap, rest, dt):
    idx = np.flatnonzero(rest)
    g = gap[idx].copy()
    if len(g):
        g[0] = True
        g[1:] |= np.diff(idx) != 1
    r = q[idx]
    d = dt[idx]
    mask = np.ones(len(g), bool)
    return [dict(threshold=k, **alarms(r, g, mask, d, k)) for k in range(101)]


def choose_threshold(curve):
    for r in curve:
        if (
            r["per_min"] is not None
            and r["per_min"] <= BUDGET
            and r["false_fraction"] is not None
            and r["false_fraction"] <= 0.01
        ):
            return r["threshold"]
    return 101


def group_rates(owners, hits, mask):
    if not mask.any():
        return {}
    n = np.bincount(owners[mask])
    k = np.bincount(owners[mask], weights=hits[mask], minlength=len(n))
    return {str(i): [int(k[i]), int(n[i])] for i in np.flatnonzero(n)}


def rate(mask, hit):
    return dict(
        hits=int(hit[mask].sum()), events=int(mask.sum()), recall=fraction(hit[mask].sum(), mask.sum())
    )


def limits(rates):
    if len(rates) < 2:
        return None
    draws = np.random.default_rng(SEED).choice(rates, size=(1000, len(rates))).mean(1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def quantify(v, valid):
    return np.where(valid, (np.asarray(v, "f4") * np.float32(100)).astype("i2"), -1).astype("i2")


class Bench:
    def __init__(self, a, info, idx, channel=None, reviewed=False):
        self.idx = idx
        self.info = info
        self.t = t = a["t"][idx]
        self.gap = g = a["gap"][idx].copy()
        g[0] = True
        g[1:] |= np.diff(idx) != 1
        self.dt = np.r_[np.where(g[1:], 0.0, np.diff(t)), 0.0]
        self.block = np.cumsum(g)
        self.kind = kind = info["protocol"][idx]

        def kinds(*names):
            return np.isin(kind, [info["kinds"].index(n) for n in names if n in info["kinds"]])

        self.movement = kinds("ARM", "WRIST", "SWIPE", "DRAG_AND_DROP", "FINGER")
        connected = kinds("CONNECTED")
        y = a["y"][idx]
        if reviewed:
            y = np.where(a["manual"][idx], y, -1)
        z = a["z"][idx]
        rise = a["rise"][idx]
        if channel is not None:
            cut = slice(channel, channel + 1)
            y, z, rise = y[:, cut], z[:, cut], rise[:, cut]
        valid = y != INVALID
        self.rest = (y == REST).all(1) if reviewed else (connected & valid.any(1) & (t >= 1000))
        if not reviewed and "manual" in a:
            # A reviewed active or disputed interval is never presumed relaxed.
            manual = a["manual"][idx]
            if channel is not None:
                manual = manual[:, cut]
            self.rest &= ~(manual & (y != REST)).any(1)
        self.artifact = (y == ARTIFACT).any(1) & ~(y == ACTIVE).any(1)
        if reviewed:
            self.artifact &= np.isin(y, [REST, INVALID, ARTIFACT]).all(1)
        pos = y == ACTIVE
        if not reviewed:
            use = (~connected & (t >= 1000))[:, None]
            pos &= use | manual if "manual" in a else use
        self.pos = pos.any(1)
        self.uncertain = int(((y == -1) & (z > 1) & (rise < 3.5)).sum())
        starts = np.flatnonzero(self.pos & (g | np.r_[True, ~self.pos[:-1]]))
        ends = np.flatnonzero(self.pos & np.r_[g[1:] | ~self.pos[1:], True]) + 1
        self.a, self.b = starts, ends
        self.earliest = starts.copy()
        self.latest = ends.copy()
        if reviewed and "boundary" in a:
            boundary = a["boundary"][idx]
            uncertain = boundary[:, channel] if channel is not None else boundary.any(1)
            for j, (b, e) in enumerate(zip(starts, ends)):
                while b and not g[b] and uncertain[b - 1] and not self.pos[b - 1]:
                    b -= 1
                while e < len(t) and not g[e] and uncertain[e] and not self.pos[e]:
                    e += 1
                self.earliest[j] = max(b, self.latest[j - 1] if j else 0)
                self.latest[j] = e
        self.possible = self.pos.copy()
        if reviewed:
            for b, e in zip(self.earliest, self.latest):
                self.possible[b:e] = True
        self.length = self.b - self.a
        self.duration = t[ends - 1] - t[starts] + self.dt[ends - 1]
        self.wearer = info["person"][idx[starts]]
        # Peak over electrodes of their median standardized rise within this event.
        # Fast vectorized group medians avoid long events dominating the quartile.
        import pandas as pd

        id_at = np.cumsum(np.isin(np.arange(len(t)), starts)) - 1
        self.strength = np.full(len(starts), -np.inf)
        for c in range(pos.shape[1]):
            present = pos[:, c]
            med = pd.Series(z[present, c]).groupby(id_at[present]).median()
            ix = med.index.to_numpy(dtype=int)
            self.strength[ix] = np.maximum(self.strength[ix], med.to_numpy())
        self.db = np.maximum.reduceat(np.where(pos, rise, -np.inf).max(1), starts)
        self.protocol = {k: kinds(k)[starts] for k in EFFORT}
        self.isolated = np.maximum.reduceat(pos.sum(1), starts) == 1
        self.teacher_zero = int(
            (
                (y == ACTIVE)
                & (
                    a["old"][idx][:, channel : channel + 1] == 0
                    if channel is not None
                    else a["old"][idx] == 0
                )
            ).sum()
        )
        self.weak_cutoff = float(np.percentile(self.strength, 25)) if len(starts) else 0.0

    def match(self, q, threshold):
        on, off = episodes(q, self.gap, threshold)
        slot = np.searchsorted(on, self.earliest)
        hit = np.r_[on, len(q)][slot] < self.latest
        return on, off, slot, hit

    def curve(self, q, cutoff):
        weak = self.strength <= cutoff
        curve = threshold_curve(q, self.gap, self.rest, self.dt)
        for row in curve:
            _, _, _, hit = self.match(q, row["threshold"])
            rates = group_rates(self.wearer, hit, weak)
            row.update(
                weak_macro=float(np.mean([n / d for n, d in rates.values()])) if rates else None,
                weak_hits=int(hit[weak].sum()),
                hits=int(hit.sum()),
                events=len(hit),
            )
        return curve

    def report(self, q, threshold, cutoff, detail=False):
        q = np.ascontiguousarray(q, "i2")
        alarm = alarms(q, self.gap, self.rest, self.dt, threshold)
        on, off, slot, hit = self.match(q, threshold)
        t = self.t
        starts = on[slot[hit]]
        ends = off[slot[hit]]
        onset = t[starts] - t[self.a[hit]]
        b = self.b[hit] - 1
        same = (ends >= 0) & (self.block[np.maximum(0, ends)] == self.block[b])
        offset = t[ends[same]] - t[b[same]] - self.dt[b[same]]
        weak = self.strength <= cutoff
        rates = group_rates(self.wearer, hit, weak)
        wearer = [n / d for n, d in rates.values()]
        active = np.zeros(len(q) + 1, "i4")
        np.add.at(active, on, 1)
        np.add.at(active, abs(off), -1)
        live = np.cumsum(active[:-1]) > 0
        # Ignore the onset and offset edges for the internal-gap metric.
        continuous = {}
        long = self.duration >= 500
        clean = hit.copy()
        for i in np.flatnonzero(long & hit):
            j, k = on[slot[i]], self.b[i]
            ids = np.flatnonzero(live[j:k]) + j
            if not len(ids) or (np.max(np.diff(t[ids]), initial=0) > 100 or t[k - 1] - t[ids[-1]] > 100):
                clean[i] = False
        for name, mask in self.protocol.items():
            continuous[name] = rate(long & mask, clean)
        # Scores in unknown intervals cannot be called false positives.
        counted = self.possible | self.rest | self.artifact
        result = dict(
            threshold=int(threshold),
            rest=alarm,
            overall=rate(np.ones(len(hit), bool), hit),
            precision=fraction(hit.sum(), int(counted[on].sum())),
            unscored_starts=int((~counted[on]).sum()),
            weak=rate(weak, hit),
            weak_macro=float(np.mean(wearer)) if wearer else None,
            weak_worst=float(min(wearer)) if wearer else None,
            weak_wearers=rates,
            weak_ci95=limits(wearer),
            below_3_5_db=rate(self.db < 3.5, hit),
            below_6_25_db=rate(self.db < 6.25, hit),
            isolated=rate(self.isolated, hit),
            single=rate(self.length == 1, hit),
            short=rate(self.duration < 60, hit),
            medium_duration=rate((self.duration >= 60) & (self.duration < 500), hit),
            sustained=rate(long, hit),
            continuous=continuous,
            efforts={k: rate(mask, hit) for k, mask in self.protocol.items()},
            motion=rate(self.movement[self.a], hit),
            onset_ms=pct(onset),
            offset_ms=pct(offset),
            onset_uncertainty_ms=pct(t[self.a] - t[self.earliest]),
            offset_uncertainty_ms=pct(t[self.latest - 1] - t[self.b - 1]),
            missed=int((~hit).sum()),
            never_cleared=int((~same).sum()),
            cleared_early=int((offset < 0).sum()),
            timed_offsets=len(offset),
            invalid_seconds=float(self.dt[q < 0].sum() / 1000),
            artifact_frames=int(self.artifact.sum()),
            artifact_occupancy=fraction(live[self.artifact].sum(), self.artifact.sum()),
            artifact_motion_frames=int((self.artifact & self.movement).sum()),
            artifact_motion_occupancy=fraction(
                live[self.artifact & self.movement].sum(), (self.artifact & self.movement).sum()
            ),
            uncertain_weak_frames=self.uncertain,
        )
        if detail:
            order = np.flatnonzero(~hit)
            order = order[np.argsort(-self.duration[order], kind="stable")[:20]]
            result["misses"] = [
                dict(row=int(self.idx[self.a[i]]), ms=float(self.duration[i])) for i in order
            ]
        return result
