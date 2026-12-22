"""Nested threshold and ablation comparison. Never select against pressure state."""

import numpy as np

from .. import lp_activity as lp
from . import models
from .models import SPECS, VARIANTS, BASE, FOLDS
from .scoring import Bench, threshold_curve, choose_threshold, quantify
from .trees import postprocess

NAMES = [*SPECS, *VARIANTS]


def band_scores(a, index, folds, cache, outer=None):
    """Pool only predictions from models excluding the target wearer and outer fold."""
    where = np.full(len(a["t"]), -1, "i4")
    where[index] = np.arange(len(index))
    scores = {n: np.full((len(index), 3), -1, "i2") for n in NAMES}
    for fold in folds:
        omitted = [fold] if outer is None else sorted([fold, outer])
        with np.load(cache / ("".join(map(str, omitted)) + ".npz")) as z:
            ix = z["index"]
            keep = where[ix] >= 0
            dest = where[ix[keep]]
            if not len(dest):
                continue
            valid = a["valid"][ix[keep]]
            gap = a["gap"][ix[keep]].copy()
            gap[0] = True
            gap[1:] |= np.diff(ix[keep]) != 1
            for name in NAMES:
                v, good = postprocess(z[VARIANTS.get(name, name)][keep], valid, gap, name)
                scores[name][dest] = quantify(v, good)
    return scores


def rank(rows):
    baseline = rows[BASE]

    def acceptable(r):
        for k in ("MID_LONG_PRESS", "STRONG_LONG_PRESS"):
            b = baseline["efforts"][k]["recall"]
            v = r["efforts"][k]["recall"]
            if b is not None and (v is None or v + 0.02 < b):
                return False
        for k, bound in [("onset_ms", 20), ("offset_ms", 40)]:
            b = baseline[k][1]
            v = r[k][1]
            if b is not None and (v is None or v > b + bound):
                return False
        b = baseline["artifact_motion_occupancy"]
        return b is None or r["artifact_motion_occupancy"] <= b + 0.01

    eligible = [
        k
        for k, r in rows.items()
        if acceptable(r) and r["threshold"] <= 100 and r["weak_macro"] is not None
    ]
    if not eligible:
        return BASE, []
    best = max(rows[k]["weak_macro"] for k in eligible)
    close = [k for k in eligible if rows[k]["weak_macro"] >= best - 0.01]

    def key(k):
        p = rows[k]["onset_ms"][0]
        return (
            -rows[k]["weak_worst"],
            p if p is not None else np.inf,
            0 if k == BASE else len(SPECS[VARIANTS.get(k, k)]),
            k in VARIANTS,
        )

    return min(close, key=key), eligible


def summarize(bench, values, cutoff, curve=False):
    table = {}
    curves = {}
    for name, x in values.items():
        q = x.max(1)
        rows = bench.curve(q, cutoff) if curve else threshold_curve(q, bench.gap, bench.rest, bench.dt)
        threshold = choose_threshold(rows)
        table[name] = bench.report(q, threshold, cutoff)
        if curve:
            curves[name] = rows
    return table, curves


def compare(m, a, info, folder, progress=lambda *a: None, reviewed=False):
    # Outer folds never participate in threshold choice, feature comparison or fitting.
    index = np.flatnonzero(info["fold"] > 0)
    dev = Bench(a, info, index, reviewed=reviewed)
    cv = folder / "cv"
    oof = band_scores(a, index, FOLDS, cv)
    nested = []
    for fold in FOLDS:
        progress("Validate inner selection by participant", fold, 4)
        inner = [k for k in FOLDS if k != fold]
        tr = np.flatnonzero(np.isin(info["fold"], inner))
        training = Bench(a, info, tr, reviewed=reviewed)
        threshold_z = training.weak_cutoff
        inner_scores = band_scores(a, tr, inner, cv, fold)
        table, _ = summarize(training, inner_scores, threshold_z)
        name, eligible = rank(table)
        keep = info["fold"][index] == fold
        outer = Bench(a, info, index[keep], reviewed=reviewed)
        nested.append(
            dict(
                fold=fold,
                winner=name,
                eligible=eligible,
                z=threshold_z,
                candidates={
                    k: outer.report(v[keep].max(1), table[k]["threshold"], threshold_z)
                    for k, v in oof.items()
                },
            )
        )
        del training, inner_scores
        lp.atomic_json(folder / "nested.json", nested)
    progress("Sweep band false-alarm curves", 0, len(NAMES))
    table = {}
    curves = {}
    for j, (name, values) in enumerate(oof.items()):
        t, c = summarize(dev, {name: values}, dev.weak_cutoff, True)
        table.update(t)
        curves.update(c)
        progress("Sweep " + name, j + 1, len(NAMES))
        lp.atomic_json(folder / "curves.json", curves)
        lp.atomic_json(folder / "development.json", table)
    name, eligible = rank(table)
    result = dict(
        winner=name,
        eligible=eligible,
        threshold=table[name]["threshold"],
        z=dev.weak_cutoff,
        table=table,
        nested=nested,
    )
    lp.atomic_json(folder / "selection.json", result)
    return result
