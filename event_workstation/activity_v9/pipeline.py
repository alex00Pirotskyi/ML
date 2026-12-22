"""Reproducible local PSD experiment with one blinded review snapshot per run."""

import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from .. import lp_activity as lp
from ..activity_v8.inventory import fingerprint
from . import SCHEMA, FEATURES, TEACHER, SEED, data, labels, train, encoder, metrics, evaluate, export


def summarize(m, a):
    folds = {}
    for f in (-1, 0, *train.FOLDS):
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
        teacher=TEACHER,
        features=FEATURES,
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
        exclusions=m["exclusions"],
    )


def reviewed_selection(a, meta):
    if "manual" not in a:
        return False
    # Require documented exposures and multiple positive runs per inner fold.
    for f in train.FOLDS:
        use = meta["fold"] == f
        y = a["y"][use]
        manual = a["manual"][use]
        rest = (y == labels.REST) & manual
        active = (y == labels.ACTIVE) & manual
        t = a["t"][use]
        gaps = a["gap"][use]
        elapsed = np.where(gaps[1:], 0.0, np.diff(t))
        if elapsed @ (rest[:-1] & rest[1:]).sum(1) < 1000:
            return False
        if sum(len(metrics.edges(c, gaps)[0]) for c in active.T) < 4:
            return False
    return True


def finish(root, folder, m, a, meta, rows, progress=print):
    cv = folder / "cv"
    sel = lp.read_json(cv / "selection.json")
    name = sel["winner"]
    params = lp.read_json(cv / "final.json")
    model = dict(
        params["models"][name],
        name=name,
        features=FEATURES,
        schema=SCHEMA,
        teacher=TEACHER,
        snapshot=m["id"],
        queue=m["queue_id"],
        review_sha256=fingerprint(rows),
    )
    summary = summarize(m, a)
    lp.atomic_json(folder / "model.json", model)
    lp.atomic_json(
        folder / "manifest.json", dict(m, summary=summary, review_sha256=model["review_sha256"])
    )
    for filename, source in [
        ("reviews.json", None),
        ("queue.json", root),
        ("curves.json", cv),
        ("selection.json", cv),
    ]:
        lp.atomic_json(folder / filename, lp.read_json(source / filename) if source else rows)
    progress("Check streaming export", 0, 1)
    with np.load(cv / "final.npz") as z:
        idx = z["idx"]
        np.testing.assert_array_equal(idx, np.flatnonzero(meta["fold"] == 0))
        parity = export.verify(folder, model, a, meta, idx, z[name])
    progress("Score held-out wearer groups and orientation", 0, 1)
    report = dict(
        schema=SCHEMA,
        features=FEATURES,
        teacher=TEACHER,
        snapshot=summary,
        winner=name,
        seed=SEED,
        inputs=[encoder.NAMES[i] for i in model["inputs"]],
        cut=sel["cut"],
        decision="HOLD",
        parity=parity,
        revisions=len(rows),
        selection_evidence="reviewed" if sel["reviewed"] else "provisional",
        development=sel["table"],
        development_audit=sel["audit"],
        bounds_db=params["bounds"],
        historical=evaluate.table(a, meta, cv, "final", sel),
        orientation=(
            evaluate.table(a, meta, cv, "reverse", sel) if (cv / "reverse.npz").exists() else None
        ),
        verified_artifacts=int((a["y"] == labels.ARTIFACT).sum()),
        reviewed=None,
        reviewed_dev=None,
        placement_transfer=None,
        stress=evaluate.stress(a, meta, model, sel["table"][name]["3"]["threshold"]),
        simulated=evaluate.challenge(a, meta, idx, model, params["bounds"], sel),
    )
    if rows:
        if a["manual"][idx].any():
            report["reviewed"] = evaluate.table(a, meta, cv, "final", sel, reviewed=True)
        dev = np.flatnonzero(meta["fold"] > 0)
        if a["manual"][dev].any():
            b = metrics.Local(a, meta, dev, reviewed=True)
            report["reviewed_dev"] = dict(
                audit=b.audit,
                models={
                    n: {k: b.report(q, r["threshold"], sel["cut"]) for k, r in sel["table"][n].items()}
                    for n, q in metrics.oof(meta, cv, train.SPECS).items()
                },
            )
    lp.atomic_json(folder / "report.json", report)
    return report


def run_train(root, folder, rows, progress=print):
    m, a = labels.load(root)
    if any(r.get("queue") != m["queue_id"] for r in rows):
        raise ValueError("Review queue changed")
    a = labels.adjudicate(m, a, rows)
    folder.mkdir(parents=True, exist_ok=False)
    cv = folder / "cv"
    progress("Extract local features and balance development events", 0, 1)
    meta, x, v, pool, stats = train.prepare(m, a, cv, progress)
    metrics.compare(m, a, meta, cv, train.SPECS, reviewed_selection(a, meta), progress)
    progress("Fit frozen comparison on development groups", 0, 1)
    dev = meta["fold"] > 0
    train.fit_partition(m, a, meta, x, v, pool, stats, dev, meta["fold"] == 0, cv / "final")
    use = dev & ~meta["reverse"]
    test = dev & meta["reverse"] & np.isin(meta["person"], np.unique(meta["person"][use]))
    if test.any():
        progress("Withhold reverse orientation for known wearers", 0, 1)
        train.fit_partition(m, a, meta, x, v, pool, stats, use, test, cv / "reverse")
    del x, v, pool, stats
    return finish(root, folder, m, a, meta, rows, progress)


def execute(state, action):
    state.mkdir(parents=True, exist_ok=True)

    def progress(stage, done=0, total=1, status="running"):
        lp.atomic_json(
            state / "job.json", dict(schema=SCHEMA, status=status, stage=stage, done=done, total=total)
        )
        print(stage, done, total, flush=True)

    try:
        job = lp.run_id()
        if action in ("label", "run"):
            root = state / "snapshots" / job
            data.inventory(root, progress=progress)
            labels.prepare(root, progress)
            summary = summarize(*labels.load(root))
            lp.atomic_json(state / "latest.json", dict(summary, folder=job))
        if action in ("train", "run"):
            latest = lp.read_json(state / "latest.json", {})
            if latest.get("schema") != SCHEMA:
                raise ValueError("Build V9 labels first")
            root = state / "snapshots" / latest["folder"]
            rows = lp.read_json(state / (latest["queue_sha"] + ".json"), [])
            run_train(root, state / "runs" / job, rows, progress)
        progress("Finished", 1, 1, "done")
    except Exception as exc:
        progress(str(exc), 0, 1, "failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state", type=Path)
    parser.add_argument("action", choices=["label", "train", "run"])
    args = parser.parse_args()
    execute(args.state, args.action)
