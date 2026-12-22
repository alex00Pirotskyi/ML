"""TAP-conditioned replay on fresh spectra. Event ends are used only for scoring and supervision."""

from functools import lru_cache
from pathlib import Path
import ctypes
from tempfile import TemporaryDirectory
import numpy as np
from ..activity_export import _compile
from .. import activity_events as v6
from ..activity_v8.scoring import pct

GROUPS = dict(
    MID_LONG_PRESS="mid",
    STRONG_LONG_PRESS="strong",
    SOFT_LONG_PRESS="soft",
    DRAG_AND_DROP="drag",
    SWIPE="swipe",
    TAP="short",
)
WEIGHTS = dict(mid=0.25, strong=0.25, drag=0.25, swipe=0.15, short=0.10)


class Trials:
    def __init__(self, root, m, a, info, folds, shift=0, idle=False):
        events = []
        groups = {"CONNECTED": "idle"} if idle else GROUPS
        for r in m["records"]:
            if r["fold"] not in folds or r["kind"] not in groups or r["stress"]:
                continue
            kind = groups[r["kind"]]
            if idle:
                start = np.arange(1300, r["ms"] - 1000, 1250)
                p = np.column_stack([start, start])
            else:
                with np.load(root / (r["sha"] + ".npz")) as d:
                    p = d["presses"]
            k = r["offset"]
            t = a["t"][k : k + r["frames"]]
            for (down, up), until in zip(p, np.r_[p[1:, 0], r["ms"]]):
                duration = up - down
                if (
                    down < 1300
                    or up >= r["ms"]
                    or (not idle and (duration > 250 if kind == "short" else duration < 400))
                ):
                    continue
                start = down + shift
                if until <= start:
                    continue
                # No trial length or up time goes to the detector.
                first, stop = np.searchsorted(t, [start, until])
                gaps = np.diff(np.r_[start, t[first:stop], until])
                events.append(
                    (
                        kind,
                        info["person"][k],
                        r["fold"],
                        k + first,
                        k + stop,
                        start,
                        up,
                        until,
                        k,
                        gaps.max(initial=0),
                        duration,
                        r["sha"][:16],
                    )
                )
        if not events:
            raise ValueError("No compatible press intervals")
        (
            self.group,
            self.person,
            self.fold,
            self.first,
            self.stop,
            self.down,
            self.up,
            self.until,
            self.record,
            self.gap,
            self.duration,
            self.source,
        ) = map(np.asarray, zip(*events))
        self.n = len(events)
        self.ranges = np.array([np.r_[self.first], np.r_[self.stop]], "i4").T.copy()
        self.time = a["t"]
        self.weights = np.zeros(self.n)
        for group, w in WEIGHTS.items():
            ok = self.group == group
            _, ix, c = np.unique(self.person[ok], return_inverse=True, return_counts=True)
            if len(c):
                self.weights[ok] = w / len(c) / c[ix]
        if not idle:
            self.weights /= self.weights.sum()

    def reference(self, scores):
        delays = np.full(self.n, np.nan)
        for i in range(self.n):
            start, up, until = self.down[i], self.up[i], self.until[i]
            t = np.arange(np.ceil(start * 0.15), np.ceil(until * 0.15)) * (1000.0 / 150.0)
            j = self.record[i]
            ix = j + np.searchsorted(self.time[j : self.stop[i]], t, side="right") - 1
            x = np.sort(np.maximum(0, scores[ix]), axis=1)
            pos, _ = v6.first_release(x[:, 1], x[:, 2])
            if pos is not None:
                delays[i] = t[pos] - up
        return delays

    def apply(self, level, threshold, count):
        out = np.full(self.n, np.nan)
        simulator()(
            self.n,
            self.ranges,
            self.time,
            self.down,
            np.ascontiguousarray(level, "i2"),
            threshold,
            count,
            out,
        )
        return out - self.up

    def utility(self, d):
        good = (d >= 0) & (d <= 400)
        return float(
            self.weights
            @ (
                1.0 * good
                + 0.25 * (good & (d <= 250))
                + 0.25 * ((d >= -150) & (d < 0))
                - 1.0 * (d < -300)
                - 0.5 * np.isnan(d)
            )
        )

    def report(self, d):
        out = {}
        for k in [*WEIGHTS, "soft", "mid_strong", "movement"]:
            ok = np.isin(
                self.group, {"mid_strong": ["mid", "strong"], "movement": ["swipe", "drag"]}.get(k, [k])
            )
            s = summary(d[ok])
            s["clean"] = summary(d[ok & (self.gap <= 100)])
            s["follow400"] = summary(d[ok & (self.until - self.up >= 400)])
            s["by_wearer"] = {
                str(p): summary(d[ok & (self.person == p)]) for p in np.unique(self.person[ok])
            }
            out[k] = s
        return out


def summary(d):
    ok = (d >= 0) & (d <= 400)
    return dict(
        trials=len(d),
        early=int((d < -300).sum()),
        before=int(((d >= -300) & (d < 0)).sum()),
        fast=int((ok & (d <= 250)).sum()),
        strict=int(ok.sum()),
        late=int((d > 400).sum()),
        unobserved=int(np.isnan(d).sum()),
        after_ms=pct(d[d >= 0]),
        signed_ms=pct(d[np.isfinite(d)]),
    )


@lru_cache(None)
def simulator():
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "replay.c").write_text("""
#include <stdint.h>
void replay(int n,const int* ranges,const double*t,const double*down,const int16_t*q,
            int thr,int count,double*out){
    for(int i=0;i<n;i++){
        int low=0;
        double last=down[i];
        for(int j=ranges[i*2];j<ranges[i*2+1];j++){
            if(t[j]-last>150. || t[j]-down[i]>=75000.) {out[i]=t[j];break;}
            if(t[j]-last>60.)low=0;
            last=t[j];
            if(q[j]<thr)low++;else if(low>0)low--;
            if(t[j]-down[i]>=90. && low>=count){out[i]=t[j];break;}
        }
    }
}
""")
        _compile(p, ["-shared", "-fPIC", "replay.c", "-o", "replay.so"])
        f = ctypes.CDLL(str(p / "replay.so")).replay
        ptr = lambda d: np.ctypeslib.ndpointer(d, flags="C_CONTIGUOUS")
        f.argtypes = [
            ctypes.c_int,
            ptr("i4"),
            ptr("f8"),
            ptr("f8"),
            ptr("i2"),
            ctypes.c_int,
            ctypes.c_int,
            ptr("f8"),
        ]
        f.restype = None
        return f


def sweep(trials, name, level, thresholds=range(5, 96, 2)):
    rows = []
    level = np.ascontiguousarray(level, "i2")
    for threshold in thresholds:
        for count in [2, 4, 6, 8, 10, 12]:
            d = trials.apply(level, threshold, count)
            rows.append(dict(model=name, threshold=threshold, count=count, utility=trials.utility(d)))
    return sorted(rows, key=lambda r: -r["utility"])


def best(trials, name, level):
    row = sweep(trials, name, level)[0]
    d = trials.apply(level, row["threshold"], row["count"])
    row["groups"] = trials.report(d)
    return row
