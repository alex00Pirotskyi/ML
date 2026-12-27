"""V12 anchored file-only regression study. Nothing from fold zero enters selection."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna

from .. import activity_training as common
from .. import lp_activity as lp
from . import effort, metrics, regression, stability, train, versions


def propose(t):
    # Sample the entire deployed readout during search, including the scale.
    t.suggest_categorical("refine", [False, True])
    t.suggest_categorical("width", regression.WIDTHS)
    t.suggest_int("num_leaves", 19, 31)
    for k, lo, hi in (
        ("capacity", 0.77, 0.96),
        ("learning_rate", 0.08, 0.16),
        ("reg_lambda", 0.5, 6.0),
        ("colsample_bytree", 0.76, 1.0),
        ("quiet_mass", 1.2, 2.8),
        ("soft_mass", 0.45, 1.1),
        ("weak", 1.5, 3.2),
        ("recovery", 2.3, 5.0),
        ("balance", 0.55, 1.0),
        ("rest", 0.60, 1.15),
        ("attack", 0.31, 0.52),
        ("release", 0.055, 0.13),
        ("fall", 2.4, 5.9),
        ("fast", 0.46, 0.84),
        ("on", 0.43, 0.61),
        ("off_ratio", 0.27, 0.51),
        ("offset_ratio", 0.14, 0.48),
        ("gain", 0.93, 1.29),
        ("tracking", 0.32, 0.58),
        ("trend", 0.03, 0.08),
        ("linear", 0.17, 0.29),
        ("curve", 8.0, 15.0),
        ("rise_rate", 0.20, 0.41),
        ("rise_db", 4.3, 6.1),
        ("zone_low", 3.0, 7.0),
        ("zone_high", 13.0, 19.0),
        ("zone_mix", 0.42, 0.77),
        ("steady", 0.0, 0.78),
    ):
        t.suggest_float(k, lo, hi)
    t.suggest_int("min_child_samples", 28, 110)
    t.suggest_categorical("confirmed", [False, True])
    return t.params


def seeds():
    p = lp.read_json(versions.V111.reference / "selection.json")["calibration"][
        "params"
    ]
    for refine in (False, True):
        yield dict(p, refine=refine, confirmed=False, steady=0.0)
    for refine in (False, True):
        yield dict(p, refine=refine, confirmed=False, steady=0.72)
        yield dict(p, refine=refine, confirmed=True, steady=0.72)
        yield dict(
            p,
            refine=refine,
            confirmed=True,
            steady=0.68,
            on=0.52,
            gain=1.08,
            rise_db=5.4,
            tracking=0.45,
            zone_mix=0.55,
            zone_low=5.0,
        )


def compare(result, baseline):
    result["penalty"] = stability.penalty(result, baseline)
    result["loss"] += result["penalty"]
    return result


def search(a, meta, x, datasets, folder, trials, progress):
    if not 1 <= trials <= 100000:
        raise ValueError("Invalid trial count")
    ref = datasets[False]
    rows = ref["rows"]
    measure = regression.validation(a, meta, ref)
    workers = min(train.threads(), len(train.FOLDS))
    threads = max(1, train.threads() // workers)
    splits = {}
    for key, obj in datasets.items():
        np.testing.assert_array_equal(obj["rows"], rows)
        splits[key] = []
        for tr, va, design, features in obj["design"]:
            cols = features[max(regression.WIDTHS)]
            grid = x[np.ix_(rows[va], np.arange(3), cols)].reshape(-1, len(cols))
            splits[key].append((tr, va, design, features, grid, cols))

    baseline = None
    best = None
    best_loss = float("inf")

    def fit(t):
        nonlocal baseline, best, best_loss
        p = propose(t)
        key = p["refine"]
        pred = np.empty((len(rows), 3), "f4")

        def evaluate(split):
            tr, va, design, features, grid, cols = split
            keep = features[p["width"]]
            model = design.fit(datasets[key]["sx"][np.ix_(tr, keep)], p, threads)
            pred[va] = common._predict(
                model, grid[:, cols.searchsorted(keep)], threads
            ).reshape(-1, 3)

        list(pool.map(evaluate, splits[key]))
        result = measure(pred, p)
        if baseline is None:
            baseline = result.copy()
        compare(result, baseline)
        loss = result.pop("loss")
        if loss < best_loss:
            best_loss, best = loss, pred
        for k, value in result.items():
            t.set_user_attr(k, value)
        return loss

    def callback(study, t):
        winner = study.best_trial
        g = winner.user_attrs["groups"]
        q = winner.user_attrs["exposure"]["quiet"]
        progress(
            f"V12 · Optuna · best loss {winner.value:.5f} · zero {q['zero']:.1%} · "
            f"mid survival {g['mid']['survival']:.1%} · strong {g['strong']['survival']:.1%}",
            t.number + 1,
            trials,
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=regression.SEED)
    )
    for p in seeds():
        study.enqueue_trial(p)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        study.optimize(fit, n_trials=trials, callbacks=[callback])
    log = [
        dict(number=t.number + 1, loss=t.value, params=t.params, **t.user_attrs)
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    lp.atomic_json(
        folder / "trials.json",
        {"seed": regression.SEED, "direction": "minimize", "completed": log},
    )
    return log[study.best_trial.number], best, log[0]


def prepare(m, a, meta, x, valid, plan, events, folder, progress):
    plans = {
        False: dict(plan, refinement=None),
        True: stability.refine(m, a, plan, valid, events),
    }
    datasets = {}
    for key, recipe in plans.items():
        obj = regression.prepare(m, a, meta, x, valid, recipe, events, folder, progress)
        obj["rfe"] = lp.read_json(folder / "fold_rfe.json")
        datasets[key] = obj
    return plans, datasets


def calibrate(measure, pred, chosen, anchor, progress):
    """Only refine the selected trial on its own four validation streams."""
    progress("V12 · replay the selected settings on validation files", 0, 1)
    p = chosen["params"]
    best = dict(params=p, **compare(measure(pred, p), anchor))
    if abs(best["loss"] - chosen["loss"]) > 1e-7:
        raise ValueError("V12 validation replay differs from the winning trial")
    progress("V12 · verify active score stability and effort zones", 0, 1)
    base = best
    # Changes to the active score mapping must never move an activation or a
    # release. Verify that property for each grid point on the full replay.
    p = base["params"]
    for low in (p["zone_low"] - 1, p["zone_low"], p["zone_low"] + 1):
        for high in (p["zone_high"] - 1, p["zone_high"], p["zone_high"] + 1):
            for mix in (p["zone_mix"] - 0.08, p["zone_mix"], p["zone_mix"] + 0.08):
                for steady in sorted({p["steady"], 0.55, 0.7, 0.78}):
                    params = dict(
                        p, zone_low=low, zone_high=high, zone_mix=mix, steady=steady
                    )
                    result = compare(measure(pred, params), anchor)
                    if (
                        result["groups"] != base["groups"]
                        or result["exposure"] != base["exposure"]
                    ):
                        raise ValueError(
                            "V12 strength calibration changed a threshold decision"
                        )
                    if result["loss"] < base["loss"] and effort.scale_rank(
                        result
                    ) < effort.scale_rank(best):
                        best = dict(params=params, **result)
    return best


def finish(
    m,
    a,
    meta,
    x,
    valid,
    plans,
    datasets,
    chosen,
    pred,
    anchor,
    folder,
    trials,
    progress,
):
    key = chosen["params"]["refine"]
    obj = datasets[key]
    measure = regression.validation(a, meta, obj)
    calibration = calibrate(measure, pred, chosen, anchor, progress)
    # The group summaries above could hide offsetting mistakes. Also verify
    # the actual per-channel decisions before freezing the selected model.
    before = metrics.quantize(obj["stream"].apply(pred, chosen["params"]))
    after = metrics.quantize(obj["stream"].apply(pred, calibration["params"]))
    delta = stability.changes(before, after)
    if any(delta[key] for key in ("exact_zero", "release", "active")):
        raise ValueError("Calibration changed a channel decision")
    calibration["decisions"] = delta
    # Keep both fold-local feature rankings and sampling hashes for audit.
    obj["recipes"] = {
        ("refined" if flag else "original"): {
            "sampling": d["summary"],
            "by_validation_fold": d["rfe"],
        }
        for flag, d in datasets.items()
    }
    lp.atomic_json(folder / "fold_rfe.json", obj["rfe"])
    return regression.finish(
        m,
        a,
        meta,
        x,
        valid,
        plans[key],
        obj,
        chosen,
        folder,
        trials,
        progress,
        calibration=calibration,
    )


def run(m, a, meta, x, valid, plan, events, folder, trials, progress):
    plans, datasets = prepare(m, a, meta, x, valid, plan, events, folder, progress)
    chosen, pred, anchor = search(a, meta, x, datasets, folder, trials, progress)
    return finish(
        m,
        a,
        meta,
        x,
        valid,
        plans,
        datasets,
        chosen,
        pred,
        anchor,
        folder,
        trials,
        progress,
    )
