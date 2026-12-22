"""V8 worker. One immutable source snapshot and one journal revision per fit."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import lp_activity as lp, activity_events
from . import SCHEMA, FEATURES, TEACHER, SEED, labels, models, export, experiment, review
from .inventory import inventory, fingerprint
from .scoring import Bench, EFFORT, episodes
from .encoder import NAMES
from .trees import postprocess


def summarize(m, a):
    folds = {}
    for f in (-1, 0, *models.FOLDS):
        rows = [r for r in m["records"] if (-1 if r["stress"] else r["fold"]) == f]
        folds[str(f)] = dict(
            files=len(rows),
            groups=len({r["user"] for r in rows}),
            frames=sum(r["frames"] for r in rows),
            sha256=fingerprint([r["sha"] for r in rows]),
        )
    return dict(
        folds=folds,
        schema=SCHEMA,
        id=m["id"],
        frames=m["frames"],
        queue=m["queue_size"],
        recordings=len(m["records"]),
        files=m["files"],
        participants=len({r["user"] for r in m["records"]}),
        minutes=sum(r["minutes"] for r in m["records"]),
        queue_sha=m["queue_id"],
        labels={k: int((a["y"] == v).sum()) for k, v in labels.CODES.items()},
        target_sha256=sha256(a["y"].tobytes()).hexdigest(),
    )


def boundaries(a, idx, reviewed=False):
    y = a["y"][idx]
    active = y == labels.ACTIVE
    if reviewed:
        active &= a["manual"][idx]
    old = a["old"][idx]
    rise = a["rise"][idx]
    out = {}
    for name, cut in [("all", np.inf), ("below_3_5", 3.5), ("below_6_25", 6.25)]:
        use = active & (rise < cut)
        out[name] = dict(
            active=int(use.sum()),
            old_zero=int(((old == 0) & use).sum()),
            old_below_point15=int(((old >= 0) & (old < 0.15) & use).sum()),
            old_unusable=int(((old < 0) & use).sum()),
        )
    return out


def downstream(root, m, info, idx, q):
    by = defaultdict(list)
    for i in np.unique(info["file"][idx]):
        r = m["records"][i]
        if r["kind"] not in (*EFFORT, "DRAG_AND_DROP"):
            continue
        j = idx.searchsorted(r["offset"])
        # Midpoints round-trip integer percentages through the frozen replay API.
        pct = np.clip(q[j : j + r["frames"]], 0, 100)
        val = np.minimum(1.0, (pct + 0.25) / 100.0)
        with np.load(root / (r["sha"] + ".npz")) as data:
            by[r["kind"]].extend(activity_events.replay(data["t"], val, data["presses"], r["ms"]))
    result = activity_events.report(by)
    result["missed_start"] = None
    return result


def predictions(model, name, a, idx):
    gap = a["gap"][idx].copy()
    gap[0] = True
    gap[1:] |= np.diff(idx) != 1
    return postprocess(
        models.predict(model, a["x"][idx].reshape(-1, 32)).reshape(-1, 3), a["valid"][idx], gap, name
    )


def reviewed_reports(m, a, info, idx, q, sel, folder):
    if "manual" not in a:
        return dict(status="No independent labels. Reviewed-only control unavailable.")
    dev = np.flatnonzero(info["fold"] > 0)
    cutoff = Bench(a, info, dev, reviewed=True).weak_cutoff
    held = Bench(a, info, idx, reviewed=True)
    result = dict(
        status="Reviewed subset only",
        weak_cutoff=cutoff,
        disagreements=int(a["conflict"].sum()),
        teacher=boundaries(a, idx, True),
        band=held.report(q.max(1), sel["threshold"], cutoff),
        channels=[
            Bench(a, info, idx, c, True).report(q[:, c], sel["threshold"], cutoff) for c in range(3)
        ],
    )
    # Use only reviewed training frames for the control. Measure on the same reviewed fold.
    pool = models.training_pool(m, a, manual_only=True)
    if len(np.unique(pool[1])) != 2 or len(set(pool[2])) < 2:
        result["control"] = "Requires both reviewed classes and at least two development wearers."
    else:
        name = sel["winner"]
        model = models.fit(
            models.VARIANTS.get(name, name), a["x"].reshape(-1, 32), pool, info["fold"], models.FOLDS
        )
        scores = experiment.quantify(*predictions(model, name, a, idx))
        result["control"] = held.report(scores.max(1), sel["threshold"], cutoff)
    # Same reviewed development intervals, never scored with an in-sample fit.
    bench = Bench(a, info, dev, reviewed=True)
    oof = experiment.band_scores(a, dev, models.FOLDS, folder / "cv")
    result["development"] = {
        n: bench.report(v.max(1), sel["table"][n]["threshold"], cutoff) for n, v in oof.items()
    }
    return result


def finish(root, folder, m, a, sel, rows=()):
    info = models.layout(m)
    name = sel["winner"]
    fitname = models.VARIANTS.get(name, name)
    pool = models.training_pool(m, a, fitname == models.OLD)
    model = models.fit(fitname, a["x"].reshape(-1, 32), pool, info["fold"], models.FOLDS)
    lp.atomic_json(folder / "model.json", model)
    path = folder / "LP_ACTIVITY.h"
    threshold = sel["threshold"]
    path.write_text(export.header(model, name, threshold))
    idx = np.flatnonzero(info["fold"] == 0)
    q, parity = export.verify(path, model, name, threshold, a, idx)
    np.save(folder / "historical.npy", q)
    bench = Bench(a, info, idx, reviewed=sel.get("reviewed", False))
    band = bench.report(q.max(1), threshold, sel["z"], True)
    on, off = episodes(np.where(bench.rest, q.max(1), -1), bench.gap, threshold)
    alarm_traces = [
        dict(row=int(idx[i]), ms=float(bench.dt[i : abs(j)].sum()), category="Rest alarm")
        for i, j in zip(on, off)
    ]
    band["alarm_traces"] = sorted(alarm_traces, key=lambda v: -v["ms"])[:20]
    for case in band["misses"] + band["alarm_traces"]:
        i = case["row"]
        r = m["records"][info["file"][i]]
        case.update(sha=r["sha"], at=float(a["t"][i]), protocol=r["kind"])
    channels = [
        Bench(a, info, idx, c, sel.get("reviewed", False)).report(q[:, c], threshold, sel["z"])
        for c in range(3)
    ]
    stress = {}
    for k in {r["kind"] for r in m["records"] if r["stress"]}:
        ids = np.flatnonzero((info["fold"] == -1) & (info["protocol"] == info["kinds"].index(k)))
        scores = experiment.quantify(*predictions(model, name, a, ids)).max(1)
        stress[k] = dict(
            frames=len(ids), invalid=int((scores < 0).sum()), above=int((scores >= threshold).sum())
        )
    dev = np.flatnonzero(info["fold"] > 0)
    report = dict(
        schema=SCHEMA,
        runtime=8,
        feature_list=list(NAMES),
        teacher=TEACHER,
        features=FEATURES,
        seed=SEED,
        snapshot=summarize(m, a),
        review_revision=len(rows),
        review_sha=fingerprint(rows),
        winner=name,
        threshold=threshold,
        weak_cutoff=sel["z"],
        selected_features=[NAMES[i] for i in model["inputs"]],
        selection_evidence="reviewed" if sel.get("reviewed") else "provisional",
        decision="HOLD",
        parity=parity,
        historical=band,
        channels=channels,
        development=sel["table"],
        stress=stress,
        teacher_development=boundaries(a, dev),
        reviewed=reviewed_reports(m, a, info, idx, q, sel, folder),
        v6=downstream(root, m, info, idx, q),
    )
    lp.atomic_json(folder / "report.json", report)
    return report


def train(root, folder, rows, progress=print):
    folder.mkdir(parents=True, exist_ok=False)
    m, a = labels.open_cache(root)
    lp.atomic_json(folder / "reviews.json", rows)
    lp.atomic_json(folder / "manifest.json", m)
    a = review.apply(m, a, rows)
    info = models.layout(m)
    if any(r.get("queue") != m["queue_id"] for r in rows):
        raise ValueError("Review journal does not match this snapshot")
    models.crossfit(m, a, info, folder / "cv", progress)
    # Only switch the selection metric when all inner comparisons can use
    # reviewed events and continuous band rest. Otherwise label it provisional.
    reviewed = "manual" in a and all(
        (
            np.any((info["fold"] == f) & ((a["y"] == label) & a["manual"]).all(1))
            if label == 0
            else np.any((info["fold"] == f) & ((a["y"] == label) & a["manual"]).any(1))
        )
        for f in models.FOLDS
        for label in (0, 1)
    )
    sel = experiment.compare(m, a, info, folder, progress, reviewed)
    sel["reviewed"] = reviewed
    lp.atomic_json(folder / "selection.json", sel)
    progress("Verify exported C and score historical participants", 0, 1)
    return finish(root, folder, m, a, sel, rows)


def execute(state, action):
    def progress(stage, done=0, total=1, status="running"):
        lp.atomic_json(
            state / "job.json", dict(schema=SCHEMA, status=status, stage=stage, done=done, total=total)
        )
        print(stage, done, total, flush=True)

    try:
        job = lp.run_id()
        if action in ("label", "run"):
            root = state / "snapshots" / job
            inventory(root, progress=progress)
            labels.prepare(root, progress)
            summary = summarize(*labels.open_cache(root))
            lp.atomic_json(state / "latest.json", dict(summary, folder=job))
        if action in ("train", "run", "hold"):
            latest = lp.read_json(state / "latest.json", {})
            if latest.get("schema") != SCHEMA:
                raise ValueError("Rebuild V8 labels first")
            root = state / "snapshots" / latest["folder"]
            rows = lp.read_json(state / (latest["queue_sha"] + ".json"), [])
            if action == "hold":
                from ..tap_hold.pipeline import train as train_hold
                train_hold(root, state / "hold_runs" / job, progress)
            else:
                train(root, state / "runs" / job, rows, progress)
        progress("Finished", 1, 1, "done")
    except Exception as exc:
        progress(str(exc), 0, 1, "failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state", type=Path)
    parser.add_argument("action", choices=["label", "train", "run", "hold"])
    args = parser.parse_args()
    execute(args.state, args.action)
