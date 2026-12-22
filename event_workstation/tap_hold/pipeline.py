"""Train a button continuation scorer using the V8 recording split, with its own targets and export."""

import argparse
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory
from hashlib import sha256

from . import ROOT, VERSION
from .bench import Trials, sweep, WEIGHTS
from .training import crossfit, extract, predict, models
from .firmware import header, verify
from .. import lp_activity as lp, activity_replay
from ..activity_v8 import labels, SEED
from ..activity_v8.scoring import pct


def compact(groups):
    return {
        name: {k: v for k, v in result.items() if k not in ("by_wearer", "clean", "follow400")}
        for name, result in groups.items()
    }


def pinned_v7(m, a, folds):
    result = np.zeros((m["frames"], 3), "i2")
    with TemporaryDirectory() as tmp:
        run = activity_replay.compile_replay(ROOT.parent / "reference/LP_ACTIVITY.h", Path(tmp))
        for r in m["records"]:
            if r["fold"] not in folds or r["stress"]:
                continue
            i = r["offset"]
            sl = slice(i, i + r["frames"])
            y = np.empty((r["frames"], 3), "f4")
            run(len(y), a["raw"][sl], y)
            result[sl] = (y * 100).astype("i2")
    return result


def levels(tr, a, nodes):
    return predict(nodes, extract(tr, a))


def outcomes(tr, q, point):
    return tr.apply(q, point["threshold"], point["count"])


def select(tr, q):
    rows = sweep(tr, "continuation", q, range(10, 91))
    profiles = {"balanced": rows[0]}
    # Additional tradeoffs are diagnostics. All operating points come from development folds.
    for row in rows:
        d = outcomes(tr, q, row)
        for k in WEIGHTS:
            mask = tr.group == k
            subset = d[mask]
            row[k] = dict(
                early=float(np.mean(subset < -300)),
                strict=float(np.mean((subset >= 0) & (subset <= 400))),
            )
        for key, cap in [("hold", 0.15), ("relaxed", 0.10)]:
            if key not in profiles and max(row[k]["early"] for k in ("mid", "strong", "drag")) <= cap:
                profiles[key] = row
    profiles["quick"] = max(rows, key=lambda r: sum(r[k]["strict"] for k in ("swipe", "drag", "short")))
    return {
        key: dict(
            threshold=row["threshold"],
            count=row["count"],
            utility=row["utility"],
            development=compact(tr.report(outcomes(tr, q, row))),
        )
        for key, row in profiles.items()
    }


def train(root, folder, progress=print):
    m, a = labels.open_cache(root)
    info = models.layout(m)
    dev = Trials(root, m, a, info, models.FOLDS)
    idle = Trials(root, m, a, info, models.FOLDS, idle=True)
    q, nodes = crossfit(dev, a, info, progress, idle=idle, recovery=True)
    progress("Choose thresholds on development wearers", 0, 1)
    profiles = select(dev, q)
    durations = outcomes(idle, q, profiles["balanced"])
    profiles["balanced"]["dev_idle"] = dict(
        probes=len(durations), past400_or_missing=int(np.sum(~(durations <= 400)))
    )
    folder.mkdir(exist_ok=False, parents=True)
    lp.atomic_json(folder / "model.json", nodes)
    lp.atomic_json(folder / "profiles.json", profiles)
    return finish(root, folder, m, a, info, profiles, nodes, progress)


def finish(root, folder, m, a, info, profiles, nodes, progress=print):
    chosen = profiles["balanced"]
    path = folder / "TAP_HOLD.h"
    path.write_text(header(nodes, chosen["threshold"], chosen["count"]))
    progress("Check historical releases and compiled firmware", 0, 1)
    tr = Trials(root, m, a, info, [0])
    q = levels(tr, a, nodes)
    d = outcomes(tr, q, chosen)
    parity = verify(path, tr, a["raw"], q, d)
    result = tr.report(d)
    reference = tr.reference(pinned_v7(m, a, [0]))
    # Timing uncertainty in using pointer-down for the confirmed TAP.
    sensitivity = {}
    for shift in [-60, 60]:
        shifted = Trials(root, m, a, info, [0], shift)
        vals = levels(shifted, a, nodes)
        sensitivity[str(shift)] = compact(shifted.report(outcomes(shifted, vals, chosen)))
    idle = Trials(root, m, a, info, [0], idle=True)
    idle_scores = levels(idle, a, nodes)
    for key, prof in profiles.items():
        prof["historical"] = compact(tr.report(outcomes(tr, q, prof)))
        duration = outcomes(idle, idle_scores, prof)
        prof["idle_probe"] = dict(
            probes=len(duration),
            past400_or_missing=int(np.sum(~(duration <= 400))),
            observed_ms=pct(duration[np.isfinite(duration)]),
        )
    report = dict(
        version=VERSION,
        snapshot=m["id"],
        seed=SEED,
        selection="balanced",
        profiles=profiles,
        timing_shift_ms=sensitivity,
        baseline=tr.report(reference),
        historical=result,
        parity=parity,
    )
    lp.atomic_json(folder / "report.json", report)
    return report


def validate(folder):
    path = folder / "TAP_HOLD.h"
    r = lp.read_json(folder / "report.json", {})
    checks = r.get("parity", {})
    if (
        r.get("version") != VERSION
        or checks.get("first_release_mismatches") != 0
        or checks.get("integer_mismatches") != 0
        or checks.get("trials", 0) <= 0
        or checks.get("sha256") != sha256(path.read_bytes()).hexdigest()
        or checks.get("hardware", {}).get("linked_bytes", 0) > lp.MAX_BYTES
    ):
        raise ValueError("Unverified TAP hold export")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train(args.snapshot, args.output)
