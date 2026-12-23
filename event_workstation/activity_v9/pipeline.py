"""Reproducible local PSD experiment with one blinded review snapshot per run."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from .. import lp_activity as lp
from ..activity_v8.inventory import fingerprint
from . import (
    ROOT,
    SCHEMA,
    MODEL_SCHEMA,
    BINARY_SCHEMA,
    BINARY_TARGET,
    BINARY_RUNS,
    TIMED_SCHEMA,
    TIMED_RUNS,
    TIMED_OBJECTIVE,
    timing,
    compare,
    MODEL_FEATURES,
    TARGET,
    DEFAULT_TRIALS,
    RUNS,
    soft,
    SEED,
    data,
    labels,
    train,
    encoder,
    metrics,
    oracle,
    evaluate,
    export,
)


def summarize(m, a):
    return dict(
        folds=data.fold_summary(m),
        schema=SCHEMA,
        target=TARGET,
        features=MODEL_FEATURES,
        split=m["split"],
        id=m["id"],
        frames=m["frames"],
        queue=m["queue_size"],
        recordings=len(m["records"]),
        files=m["files"],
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
        use = (meta["fold"] == f) & ~meta["stress"]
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


def local_baseline(folder, identity, a, meta, x, v, idx):
    """Replay the newest matching saved weights as data. Never compile local run files."""
    from lightgbm import Booster
    from lightgbm.basic import LightGBMError
    from ..lp_activity_web import RUN_ID

    if folder.parent.name != TIMED_RUNS:
        return None
    runs = folder.parent.parent / BINARY_RUNS
    for path in sorted(runs.glob("*/report.json"), reverse=True):
        if not RUN_ID.fullmatch(path.parent.name):
            continue
        try:
            old = lp.read_json(path)
            if compare.identity(path.parent, old) != identity:
                continue
            export.validate(path.parent, binary=True)
            cols = old["selected_indices"]
            booster = Booster(model_file=str(path.parent / "model.txt"))
            if booster.num_feature() != len(cols) or booster.num_trees() != old["trees"]:
                continue
            model = SimpleNamespace(booster_=booster, n_features_in_=len(cols))
            cells = (3 * idx[:, None] + np.arange(3)).ravel()
            scores = oracle.probability(oracle.predict(model, train.matrix(x, cells, cols)))
            q = metrics.quantize(np.where(v[idx], scores.reshape(-1, 3), -1.))
            # The historical curves were computed by the original C header.
            fixed = evaluate.fixed_cutoffs(metrics.Local(a, meta, idx), q, meta["file"][idx])
            if fixed == old["historical"]["fixed"]:
                return path.parent.name, old, q
        except (ValueError, OSError, TypeError, KeyError, IndexError, LightGBMError):
            continue
    return None


def test_timing(folder, report, m, a, meta, x, v, idx, q):
    """Only run after all training, thresholds and selection have been frozen."""
    markers, skipped = timing.load_markers(m, test=True)
    held = timing.prepare(m, a, v, markers, test=True, skipped=skipped)
    streams = {"test": q}
    key = compare.identity(folder, report)
    source = "reference"
    prior = local_baseline(folder, key, a, meta, x, v, idx) if held.windows else None
    if prior:
        source, old, streams["reference"] = prior
    elif held.windows:
        ref = ROOT / "binary_reference"
        old = lp.read_json(ref / "report.json")
        if key == compare.identity(ref, old):
            path = export.validate(ref, binary=True)
            with TemporaryDirectory() as build:
                run = export.compile_stream(path, Path(build))
                streams["reference"] = run(a["raw"][idx], meta["reset"][idx], meta["counted"][idx])[1]

    def measure(replay):
        indices = idx.searchsorted(replay.frames)
        np.testing.assert_array_equal(idx[indices], replay.frames)
        rates = {k: {} for k in streams}
        results = {k: replay.measure(stream[indices], details=True, file_rates=rates[k])
                   for k, stream in streams.items()}
        if "reference" in streams:
            results["paired_files"] = timing.paired_files(rates["test"], rates["reference"])
        return results

    results = measure(held)
    if "reference" in streams:
        results["reference"].update(header_sha256=old["parity"]["header_sha256"],
                                    trials=old["trials"], run=source)
    # Sensitivity checks use the same eligible events and original PSD timestamps.
    results["other_rates"] = {
        str(hz): measure(timing.Replay(held.windows, a["t"], held.excluded, hz))
        for hz in (46, 50)
    }
    return results


def finish(root, folder, m, a, meta, rows, x, v, y, study, fitted, progress=print, *, binary=False, replay=None):
    model, inputs, count, dev, oof = fitted
    timed = replay is not None
    if timed and (not binary or study["objective"] != TIMED_OBJECTIVE):
        raise ValueError("V10.1 requires whole-hold binary selection")
    name = "binary" if binary else "regression"
    schema = TIMED_SCHEMA if timed else BINARY_SCHEMA if binary else MODEL_SCHEMA
    target = BINARY_TARGET if binary else TARGET
    chosen = study["completed"][0]
    summary = summarize(m, a)
    inputs_names = [encoder.NAMES[i] for i in inputs]
    payload = export.write_header(folder, model, inputs, binary=binary, timed=timed)
    model.booster_.save_model(str(folder / "model.txt"))
    info = dict(
        schema=schema,
        objective=study["objective"],
        features=MODEL_FEATURES,
        target=target,
        snapshot=m["id"],
        review_sha256=fingerprint(rows),
        inputs=inputs,
        input_names=inputs_names,
        parameters=train.fit_parameters(chosen["params"], inputs),
        pose_balance=chosen["params"]["pose_balance"],
        refit_weights=train.REFIT_WEIGHTS,
        name=name,
        training_rows=count,
        model_bytes=payload,
    )
    if timed:
        info["tuning"] = chosen["params"]
    lp.atomic_json(folder / "model.json", info)
    lp.atomic_json(folder / "reviews.json", rows)
    queue = data.snapshot_view(root, "queue.json")
    lp.atomic_json(folder / "queue.json", queue)
    # The original queue hash stays in the journal so pre-upgrade reviews are reusable.
    summary["source_queue_sha"] = summary["queue_sha"]
    summary["queue_sha"] = fingerprint(queue)
    summary["priority_clips"] = len(queue) - summary["queue"]
    summary["queue"] = len(queue)
    columns = ["sha", "fold", "frames", "stress", "quiet", "pose", "kind"]
    lp.atomic_json(
        folder / "manifest.json",
        dict(
            summary,
            seed=SEED,
            review_sha256=info["review_sha256"],
            columns=columns,
            records=[[r[k] for k in columns] for r in m["records"]],
        ),
    )
    progress("Freeze score cutoffs on development files", 0, 1)
    b = metrics.Local(a, meta, dev, reviewed=study["reviewed"])
    # Recompute all cutoffs and orientation metrics from the full validation replays.
    cells, score = train.event_evaluation(b)
    refit, _ = score(oof[dev.searchsorted(cells // 3), cells % 3])
    refit["weights"] = train.REFIT_WEIGHTS
    del cells, score
    scores = metrics.quantize(oof)
    curve = b.curve(scores, study["cut"])
    points = {p: b.report(scores, t, study["cut"]) for p, t in metrics.thresholds(curve).items()}
    selection = dict(
        winner=name,
        cut=study["cut"],
        reviewed=study["reviewed"],
        table={name: points},
        trial=chosen,
        refit=refit,
        split=m["split"],
        audit=b.audit,
        coverage_points=compare.freeze(b, scores),
    )
    if timed:
        positions = dev.searchsorted(replay.frames)
        np.testing.assert_array_equal(dev[positions], replay.frames)
        selection["timing"] = replay.measure(scores[positions], details=True)
        np.testing.assert_allclose(selection["timing"]["score"], chosen["timing"]["score"],
                                   rtol=0, atol=1e-6)
    lp.atomic_json(folder / "selection.json", selection)
    lp.atomic_json(folder / "curves.json", {name: curve})
    del b
    progress("Verify C on held-out files and link Cortex-M4F", 0, 1)
    idx = np.flatnonzero((meta["fold"] == 0) & ~meta["stress"])
    if not len(idx):
        raise ValueError("No test files in fold 0")
    cells = (3 * idx[:, None] + np.arange(3)).ravel()
    test = train.matrix(x, cells, inputs)
    q, parity = export.verify(folder, model, inputs, a, meta, idx, test, v[idx], binary=binary)
    pred = train.common._predict(model, test, train.threads())
    reg = evaluate.regression(y[cells], np.where(v[idx].ravel(), pred, -1.0))
    if not reg["n"]:
        raise ValueError("No labelled observations in test files")
    progress(f"Score frozen {name} on test files", 0, 1)
    # Fixed simulation offsets. No person- or file-specific fitting.
    bounds = dict(gain=4.6, drift=0.92)
    report = dict(
        schema=schema,
        objective=study["objective"],
        features=MODEL_FEATURES,
        target=target,
        seed=SEED,
        snapshot=summary,
        winner=name,
        inputs=inputs_names,
        selected_indices=inputs,
        candidates=encoder.DIM,
        tree_bytes=payload,
        trees=model.booster_.num_trees(),
        trials=study["trials"],
        completed=len(study["completed"]),
        chosen=chosen,
        baseline=next((t for t in study["completed"] if t["number"] == 1), None),
        refit=refit,
        search_rows=study["search_rows"],
        sampling=study["sampling"],
        training_rows=count,
        **({"classification": dict(reg, brier=reg["rmse"] ** 2)} if binary else {"regression": reg}),
        cut=study["cut"],
        decision="HOLD",
        field=parity.pop("field"),
        parity=parity,
        revisions=len(rows),
        selection_evidence="reviewed" if study["reviewed"] else "provisional",
        development=selection["table"],
        development_audit=selection["audit"],
        historical=evaluate.table(a, meta, idx, q, selection),
        verified_artifacts=int((a["y"] == labels.ARTIFACT).sum()),
        reviewed=None,
        reviewed_dev=None,
        stress=evaluate.stress(a, meta, (model, inputs), points["3"]["threshold"]),
        bounds_db=bounds,
        simulated=evaluate.challenge(a, meta, idx, (model, inputs), bounds, selection),
    )
    report["matched"] = compare.measure(
        metrics.Local(a, meta, idx), q, selection["coverage_points"], report["historical"]["fixed"]
    )
    if timed:
        progress("Replay first release on held-out pointer intervals", 0, 1)
        report["timing"] = dict(development=selection["timing"],
                                **test_timing(folder, report, m, a, meta, x, v, idx, q))
    if rows:
        if a["manual"][idx].any():
            report["reviewed"] = evaluate.table(a, meta, idx, q, selection, reviewed=True)
        if a["manual"][dev].any():
            report["reviewed_dev"] = evaluate.table(a, meta, dev, scores, selection, reviewed=True)
    # Display the archived C replay only when the recordings, label ledger,
    # weakness cutoff and test frame set all match. Never feed it to Optuna.
    if not rows and not binary:
        prior = lp.read_json(ROOT / "v94_test.json", {})
        if (
            prior.get("snapshot") == summary["id"]
            and prior.get("target_sha256") == summary["target_sha256"]
            and prior.get("cut") == report["cut"]
            and prior.get("frame_sha256") == report["historical"]["frame_sha256"]
        ):
            report["previous_test"] = prior
    lp.atomic_json(folder / "report.json", report)
    return report


def run_train(root, folder, rows, progress=print, trials=DEFAULT_TRIALS, *,
              binary=False, pair_folder=None, timed=False):
    """Freeze reviews and compute feature and label arrays once for a paired run."""
    m, a = labels.load(root)
    if any(r.get("queue") != m["queue_id"] for r in rows):
        raise ValueError("Review queue changed")
    a = labels.adjudicate(m, a, rows)
    folder.mkdir(parents=True, exist_ok=False)
    meta = train.index(m, a)
    progress("Extract PSD features and differences", 0, 1)
    x, v = encoder.encode(a["raw"], meta["reset"], meta["counted"])
    y = train.targets(a, v)
    progress("Find sustained soft activity and early rest examples", 0, 1)
    plan = soft.prepare(m, a, v, y)
    reviewed = reviewed_selection(a, meta)
    replay = None
    if timed:
        if not binary or pair_folder is not None:
            raise ValueError("Choose the V10.1 binary job")
        progress("Check pointer intervals in development files", 0, 1)
        markers, skipped = timing.load_markers(m)
        replay = timing.prepare(m, a, v, markers, skipped=skipped)

    def fit(destination, classifier):
        name = "V10.1 binary" if timed else "V10 binary" if classifier else "V9.5 regression"

        def stage(message, done=0, total=1):
            progress(f"{name} · {message}", done, total)

        truth = train.binary_targets(y) if classifier else y
        targets = dict(plan, target=train.binary_targets(plan["target"])) if classifier else plan
        study = train.search(
            m, a, meta, x, v, truth, destination, trials, reviewed, stage, targets,
            binary=classifier, replay=replay
        )
        fitted = train.refit(
            m, a, meta, x, v, targets, destination, study, stage, binary=classifier
        )
        return finish(root, destination, m, a, meta, rows, x, v, truth, study, fitted, stage,
                      binary=classifier, replay=replay)

    first = fit(folder, binary)
    if pair_folder is None:
        return first
    pair_folder.mkdir(parents=True, exist_ok=False)
    fit(pair_folder, True)
    return compare.pair(folder, pair_folder)


ACTIONS = ("label", "train", "run", "binary-train", "binary-run", "pair-train", "pair-run",
           "timed-train", "timed-run")


def execute(state, action, trials=DEFAULT_TRIALS):
    if action not in ACTIONS:
        raise ValueError("Unknown training job")
    mode, _, task = action.rpartition("-")
    state.mkdir(parents=True, exist_ok=True)

    def progress(stage, done=0, total=1, status="running"):
        lp.atomic_json(
            state / "job.json",
            dict(
                schema=TIMED_SCHEMA if mode == "timed" else BINARY_SCHEMA if mode == "binary" else MODEL_SCHEMA,
                action=action,
                status=status,
                trials=trials,
                stage=stage,
                done=done,
                total=total,
            ),
        )
        print(stage, done, total, flush=True)

    try:
        job = lp.run_id()
        if task in ("label", "run"):
            root = state / "snapshots" / job
            data.inventory(root, progress=progress)
            labels.prepare(root, progress)
            summary = summarize(*labels.load(root))
            lp.atomic_json(state / "latest.json", dict(summary, folder=job))
        if task in ("train", "run"):
            latest = lp.read_json(state / "latest.json", {})
            if latest.get("schema") != SCHEMA:
                raise ValueError("Build V9 labels first")
            root = state / "snapshots" / latest["folder"]
            rows = lp.read_json(state / (latest["queue_sha"] + ".json"), [])
            timed = mode == "timed"
            binary = timed or mode == "binary"
            folder = state / (TIMED_RUNS if timed else BINARY_RUNS if binary else RUNS) / job
            pair_folder = state / BINARY_RUNS / job if mode == "pair" else None
            run_train(root, folder, rows, progress, trials, binary=binary, pair_folder=pair_folder, timed=timed)
        progress("Finished", 1, 1, "done")
    except Exception as exc:
        progress(str(exc), 0, 1, "failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state", type=Path)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    args = parser.parse_args()
    if not 1 <= args.trials <= 100000:
        parser.error("--trials must be 1 to 100000")
    execute(args.state, args.action, args.trials)
