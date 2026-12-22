"""Threshold-only ablations on the archived V8 run. No activity model refits."""

import argparse
from pathlib import Path
import numpy as np

from .. import lp_activity as lp
from ..activity_v8 import labels, models, experiment, scoring
from .bench import Trials, best
from .pipeline import compact


def compare(root, run, output):
    m, a = labels.open_cache(root)
    info = models.layout(m)
    report = lp.read_json(run / "report.json")
    if (
        report["snapshot"]["id"] != m["id"]
        or report["review_revision"]
        or report["winner"] != models.BASE
    ):
        raise ValueError("Use the matching original V8 training run without interval reviews")
    dev = Trials(root, m, a, info, models.FOLDS)
    held = Trials(root, m, a, info, [0])
    di = np.flatnonzero(info["fold"] > 0)
    hi = np.flatnonzero(info["fold"] == 0)
    q = np.full((m["frames"], 3), -1, "i2")
    q[hi] = np.load(run / "historical.npy")
    band = q.max(1)
    bench = scoring.Bench(a, info, hi)
    threshold = {}
    for t in [50, 55, 65, 70, 80, 88]:
        v = bench.report(band[hi], t, report["weak_cutoff"])
        threshold[str(t)] = dict(
            weak_macro=v["weak_macro"],
            weak=v["weak"],
            rest=v["rest"],
            groups=compact(held.report(held.apply(band, t, 8))),
        )
    oof = experiment.band_scores(a, di, models.FOLDS, run / "cv")
    candidates = []
    for name, scores in oof.items():
        q[di] = scores
        sorted_q = np.sort(q, axis=1)
        for c in (2, 1):
            row = best(dev, name, sorted_q[:, c])
            row["channels"] = 3 - c
            row["groups"] = compact(row["groups"])
            if name == models.BASE:
                d = held.apply(sorted_q[:, c], row["threshold"], row["count"])
                row["historical"] = compact(held.report(d))
            candidates.append(row)
    lp.atomic_json(output, dict(sweep=threshold, development=candidates))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    compare(args.snapshot, args.run, args.output)
