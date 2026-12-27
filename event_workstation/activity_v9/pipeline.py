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
    BINARY_TARGET,
    timing,
    versions,
    compare,
    MODEL_FEATURES,
    TARGET,
    DEFAULT_TRIALS,
    soft,
    SEED,
    data,
    labels,
    train,
    encoder,
    metrics,
    oracle,
    persistence,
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


def comparison_key(folder, report):
    """V10.2 changes only the candidate features in a matched V10.1 comparison."""
    key = compare.identity(folder, report)
    if report["schema"] == versions.V102.schema:
        if key["features"] != versions.V102.features:
            raise ValueError("Unexpected V10.2 input schema")
        key["features"] = versions.V101.features
    return key


def saved_model(folder, report):
    """Load tree data only. Use the float32 firmware link for every replay."""
    from lightgbm import Booster

    booster = Booster(model_file=str(folder / "model.txt"))
    n = len(report["selected_indices"])
    if booster.num_feature() != n or booster.num_trees() != report["trees"]:
        raise ValueError("Saved activity trees differ from the recorded model")
    return SimpleNamespace(booster_=booster, n_features_in_=n)


def local_baseline(folder, identity, a, meta, x, v, idx):
    """Replay the newest matching saved weights as data. Never compile local run files."""
    from lightgbm.basic import LightGBMError
    from ..lp_activity_web import RUN_ID

    before = {versions.V102.runs: versions.V101, versions.V101.runs: versions.V10}.get(folder.parent.name)
    if before is None:
        return None
    runs = folder.parent.parent / before.runs
    for path in sorted(runs.glob("*/report.json"), reverse=True):
        if not RUN_ID.fullmatch(path.parent.name):
            continue
        try:
            old = lp.read_json(path)
            if compare.identity(path.parent, old) != identity:
                continue
            export.validate(path.parent, binary=True, timed=before.timed)
            cols = old["selected_indices"]
            model = saved_model(path.parent, old)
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
    key = comparison_key(folder, report)
    lite = report["schema"] == versions.V102.schema
    before = versions.V101 if lite else versions.V10
    source = "reference"
    prior = local_baseline(folder, key, a, meta, x, v, idx) if held.windows else None
    if prior:
        source, old, streams["reference"] = prior
        ref = folder.parent.parent / before.runs / source
    elif held.windows:
        ref = before.reference
        old = lp.read_json(ref / "report.json")
        if key == compare.identity(ref, old):
            path = export.validate(ref, binary=True, timed=before.timed)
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
                                    trials=old["trials"], run=source, version=before.label)
        if lite:
            results["comparison"] = dict(
                version=before.label, trial=old["chosen"]["number"], arm=old["parity"]["arm"],
                orientation=old["historical"]["orientation"], fixed=old["historical"]["fixed"],
                field=old["field"], inputs=len(old["inputs"]), trees=old["trees"],
            )
    if lite:
        def predict(key, matrix):
            path, info = (folder, report) if key == "test" else (ref, old)
            model = saved_model(path, info)
            inputs = np.ascontiguousarray(matrix[:, info["selected_indices"]])
            return metrics.quantize(oracle.probability(oracle.predict(model, inputs)))

        results["persistence"] = persistence.measure(m, a, meta, held, idx, streams, predict)
    # Sensitivity checks use the same eligible events and original PSD timestamps.
    results["other_rates"] = {
        str(hz): measure(timing.Replay(held.windows, a["t"], held.excluded, hz))
        for hz in (46, 50)
    }
    return results


def finish(root, folder, m, a, meta, rows, x, v, y, study, fitted, progress=print, *, binary=False, replay=None):
    model, inputs, count, dev, oof = fitted
    timed = replay is not None
    lite = x.shape[-1] == len(encoder.LITE_NAMES)
    spec = versions.resolve(binary, timed, lite)
    if study["objective"] != spec.objective:
        raise ValueError(f"{spec.label} requires {spec.objective} selection")
    name = "binary" if binary else "regression"
    schema = spec.schema
    target = BINARY_TARGET if binary else TARGET
    chosen = study["completed"][0]
    summary = summarize(m, a)
    names = encoder.names(lite)
    inputs_names = [names[i] for i in inputs]
    payload = export.write_header(folder, model, inputs, binary=binary, timed=timed, lite=lite)
    model.booster_.save_model(str(folder / "model.txt"))
    info = dict(
        schema=schema,
        objective=study["objective"],
        features=spec.features,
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
    first = next((t for t in study["completed"] if t["number"] == 1), None)
    report = dict(
        schema=schema,
        objective=study["objective"],
        features=spec.features,
        target=target,
        seed=SEED,
        snapshot=summary,
        winner=name,
        inputs=inputs_names,
        selected_indices=inputs,
        candidates=len(names),
        tree_bytes=payload,
        trees=model.booster_.num_trees(),
        trials=study["trials"],
        completed=len(study["completed"]),
        chosen=chosen,
        baseline=study["baseline"] if lite else first,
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
    if lite:
        folds = lp.read_json(folder / "rfe_report.json")["by_validation_fold"]
        width = str(chosen["params"]["width"])
        selected_in = {
            name: [int(fold) for fold, choices in folds.items() if i in choices[width]]
            for i, name in enumerate(encoder.PSD_LITE, start=encoder.DIM)
        }
        splits = dict(zip(inputs_names, model.booster_.feature_importance("split").tolist()))
        report["lite"] = dict(
            first=first,
            candidates=list(encoder.PSD_LITE),
            selected=[n for n in inputs_names if n in encoder.PSD_LITE],
            folds=selected_in,
            splits={n: splits.get(n, 0) for n in encoder.PSD_LITE},
        )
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
              binary=False, pair_folder=None, timed=False, lite=False, experimental=False, graded=False, stable=False):
    """Freeze reviews and compute feature and label arrays once for a paired run."""
    spec = versions.resolve(binary, timed, lite, graded=graded, stable=stable)
    if timed and pair_folder is not None:
        raise ValueError("Choose one whole-hold training job")
    m, a = labels.load(root)
    if any(r.get("queue") != m["queue_id"] for r in rows):
        raise ValueError("Review queue changed")
    a = labels.adjudicate(m, a, rows)
    folder.mkdir(parents=True, exist_ok=False)
    meta = train.index(m, a)
    progress("Extract PSD features and differences", 0, 1)
    args = (a["raw"], meta["reset"], meta["counted"])
    x, v = encoder.encode(*args, lite=True) if lite else encoder.encode(*args)
    y = train.targets(a, v)
    progress("Find sustained soft activity and early rest examples", 0, 1)
    plan = soft.prepare(m, a, v, y)
    reviewed = reviewed_selection(a, meta)
    replay = None
    if timed:
        progress("Check pointer intervals in development files", 0, 1)
        markers, skipped = timing.load_markers(m)
        replay = timing.prepare(m, a, v, markers, skipped=skipped)

    if experimental or spec in (versions.V11, versions.V111, versions.V12):
        if not spec.lite or not timed:
            raise ValueError("Experimental filtering needs V10.2 PSD features")

        # Freeze the exact review journal and file split used for this paired comparison.
        lp.atomic_json(folder / "reviews.json", rows)
        columns = ["sha", "fold", "frames", "stress", "quiet", "pose", "kind"]
        lp.atomic_json(
            folder / "manifest.json",
            dict(
                id=m["id"], split=m["split"], seed=SEED, queue_sha=m["queue_id"],
                review_sha256=fingerprint(rows), columns=columns,
                records=[[r[k] for k in columns] for r in m["records"]],
            ),
        )
        if spec in (versions.V11, versions.V111, versions.V12):
            from . import effort, regression

            if graded or stable:
                progress(f"{spec.label} · label confirmed hold interiors", 0, 1)
                plan = effort.relabel(m, a, plan, v, replay)
            if stable:
                from . import v12

                return v12.run(m, a, meta, x, v, plan, replay, folder, trials, progress)
            return regression.run(m, a, meta, x, v, plan, replay, folder, trials, progress)
        from . import zero

        targets = dict(plan, target=train.binary_targets(plan["target"]))
        model, selection = zero.prepare(m, a, meta, x, v, targets, replay, folder, trials, progress)
        return zero.finish(m, a, meta, x, v, folder, model, selection, rows, progress)

    def fit(destination, classifier):
        name = f"{spec.label} binary" if timed else "V10 binary" if classifier else "V9.5 regression"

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
           "timed-train", "timed-run", "lite-train", "lite-run", "zero-train", "zero-run", "v11-train", "v11-run", "v111-train", "v111-run", "v12-train", "v12-run")


def execute(state, action, trials=DEFAULT_TRIALS):
    if action not in ACTIONS:
        raise ValueError("Unknown training job")
    mode, _, task = action.rpartition("-")
    spec = versions.V95 if mode == "pair" else versions.BY_MODE[mode]
    state.mkdir(parents=True, exist_ok=True)

    def progress(stage, done=0, total=1, status="running"):
        lp.atomic_json(
            state / "job.json",
            dict(
                schema=spec.schema,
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
            folder = state / spec.runs / job
            pair_folder = state / versions.V10.runs / job if mode == "pair" else None
            run_train(root, folder, rows, progress, trials, binary=spec.binary, pair_folder=pair_folder,
                      timed=spec.timed, lite=spec.lite, experimental=spec is versions.EXPERIMENTAL,
                      graded=spec is versions.V111, stable=spec is versions.V12)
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
