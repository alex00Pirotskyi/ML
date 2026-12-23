"""Fold-local recursive elimination, Optuna search and shared per-electrode PSD models."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna
import export_plus as EX

from .. import activity_training as common, lp_activity as lp
from . import ROOT, SEED, TIMED_OBJECTIVE, LITE_OBJECTIVE, encoder, metrics, soft, orientation, timing
from .labels import ACTIVE, REST, ARTIFACT

FOLDS = (1, 2, 3, 4)
WIDTHS = (12, 24, 40, 64)
MAX_BYTES = 20480
TREE_BUDGET = MAX_BYTES - 5120  # Reserve flash for the streaming encoder and prediction code.
REFIT_WEIGHTS = dict(zero_target=1.12, early_rest=1.25)


def threads():
    return max(1, int(os.environ.get("LP_ACTIVITY_THREADS", min(8, os.cpu_count() or 1))))


def index(m, a):
    n = len(a["t"])
    meta = {k: np.zeros(n, bool) for k in ("quiet", "reverse", "counted", "reset", "stress")}
    for key in ("file", "protocol", "fold"):
        meta[key] = np.empty(n, "i4")
    meta["kinds"] = sorted({r["kind"] for r in m["records"]})
    pose_ids = {p: i for i, p in enumerate(orientation.POSES)}
    meta["file_pose"] = np.array([pose_ids.get(r["pose"], -1) for r in m["records"]])
    meta["file_kind"] = np.array([meta["kinds"].index(r["kind"]) for r in m["records"]])
    start = 0
    for fid, r in enumerate(m["records"]):
        if r["offset"] != start:
            raise ValueError("Recording offsets differ from the snapshot")
        sl = slice(start, start + r["frames"])
        start += r["frames"]
        meta["file"][sl] = fid
        meta["protocol"][sl] = meta["kinds"].index(r["kind"])
        meta["fold"][sl] = r["fold"]
        meta["stress"][sl] = r["stress"]
        meta["quiet"][sl] = r["quiet"]
        meta["reverse"][sl] = r["pose"] == "reverse"
        meta["counted"][sl] = r["clock"] != "changed PSD"
        dt = np.diff(a["t"][sl])
        meta["reset"][sl] = np.r_[True, (dt <= 0) | (dt > 150)] | (
            a["gap"][sl] & meta["counted"][sl]
        )
    if start != n:
        raise ValueError("Incomplete file index")
    return meta


def targets(a, v):
    """Local activation evidence, with uncertainty masked. No cue or gesture input."""
    y = a["y"]
    out = np.full(y.shape, -1, "f4")
    active = y == ACTIVE
    out[active] = -np.expm1(-0.5 * np.maximum(a["z"][active], 0))
    if "manual" in a:
        out[active & a["manual"]] = 1.0
    out[(y == REST) | (y == ARTIFACT)] = 0.0
    out[v == 0] = -1.0
    return out.ravel()


def binary_targets(y):
    """Keep the same trainable examples, including supported weak positives.

    Unknown, invalid and unsupported observations stay masked. A local positive
    indicates PSD activity on this electrode, independent of tap or press state.
    """
    return np.where(y > 0, 1.0, y).astype("f4")


def validation_rows(m, a, y):
    """V9.2 RMSE sample. New training labels never enter validation."""
    rng = np.random.default_rng(SEED)
    selected = []
    for r in m["records"]:
        if r["fold"] == 0:
            continue
        start = 3 * r["offset"]
        sl = slice(start, start + 3 * r["frames"])
        eligible = y[sl] >= 0
        if "manual" in a:
            manual = a["manual"].reshape(-1)[sl]
            selected.append(start + np.flatnonzero(eligible & manual))
            eligible &= ~manual
        ids = np.flatnonzero(eligible)
        if len(ids) > 48:
            ids = rng.choice(ids, 48, replace=False)
        selected.append(start + ids)
    return np.sort(np.concatenate(selected))


def weights(y, files, plan=None, rows=None, weak_boost=1.0, soft_mass=8.0):
    """Apply protocol mass *after* per-file normalization, also during full refit."""
    pos = y > 0
    if not pos.any() or pos.all():
        raise ValueError("Need quiet and active training files")
    w = 1.0 / np.bincount(files)[files]
    if plan is not None:
        mass = plan["mass"][files]
        w *= np.where(plan["soft_file"][files], soft_mass, mass)
        w[plan["weak"][rows]] *= weak_boost
        w[plan["release"][rows]] *= 1.5
    w /= np.bincount(pos.astype(int), weights=w)[pos.astype(int)]
    return (w / w.mean()).astype("f4")


def refit_weights(plan, meta, rows, config):
    """Use the same training-only weighting for search, fold replay and final fit."""
    y = plan["target"][rows]
    w = weights(y, meta["file"][rows // 3], plan, rows, config["weak_boost"], config["soft_mass"])
    strength = config.get("pose_balance", 0.0)
    if strength:
        scales = orientation.balance(meta["file"][rows // 3], meta["file_pose"], meta["file_kind"])
        w *= scales ** strength
        # Preserve the positive to zero target mass ratio.
        for mask in (y > 0, y == 0):
            w[mask] /= w[mask].sum(dtype="f8")
        w /= w.mean()
    # Apply after class balancing, which would otherwise cancel the zero-target weight.
    w[y == 0] *= REFIT_WEIGHTS["zero_target"]
    w[plan["release"][rows]] *= REFIT_WEIGHTS["early_rest"]
    if "recovery_weight" in config:
        # Only already-labeled quiet after local activity gets the recovery boost.
        w[y == 0] *= config["rest_weight"]
        w[plan["release"][rows]] *= config["recovery_weight"]
    w /= w.mean()
    return w


def parameters(p, budget=TREE_BUDGET):
    leaves = p["num_leaves"]
    # export_plus packs <=32-leaf LightGBM trees at six bytes per node.
    cap = budget // (6 * (2 * leaves - 1) + 2)
    return dict(
        n_estimators=max(1, int(cap * p["capacity"])),
        **{
            k: p[k]
            for k in (
                "num_leaves",
                "learning_rate",
                "min_child_samples",
                "reg_lambda",
                "colsample_bytree",
            )
        },
    )


def fit_parameters(config, cols):
    """Discount gain on slow envelopes and the longest windows during tree fitting."""
    params = parameters(config)
    gain = config.get("history_gain", 1.)
    if gain < 1:
        params["feature_contri"] = [
            gain if encoder.LITE_NAMES[c] in ("slow_rise", "above_slow", "slow_z", "fast_minus_slow")
            or encoder.LITE_NAMES[c].endswith(("_lag8", "_9")) else 1. for c in cols
        ]
    return params


def event_evaluation(bench):
    """Validate on the original, frozen events. Include every weak and hold frame."""
    if bench.cut is None or bench.rest_time <= 0:
        raise ValueError("Need active intervals and quiet exposure on development files")
    weak = (bench.strength <= bench.cut) | bench.faint
    use = weak.copy()
    for mask in bench.effort.values():
        use |= mask
    owner = bench.owner[weak]
    mass = 1.0 / np.bincount(owner)[owner]
    length = bench.length[use]
    offsets = np.cumsum(length) - length
    cells = np.repeat(bench.b[use] - offsets, length) + np.arange(length.sum())
    hold_time = {}
    for k, mask in bench.effort.items():
        long = np.repeat((mask & (bench.duration >= 500))[use], length)
        w = bench.dt[cells] * long
        if w.sum():
            hold_time[k] = w / w.sum()
    soft_events = bench.effort.get("soft", np.zeros_like(use))[use]
    end = len(cells) + int(bench.rest.sum())
    i = np.r_[cells, np.flatnonzero(bench.rest), np.flatnonzero(bench.motion_rest)]
    boundary = len(i)
    pose_cells, pose_score = orientation.prepare(bench)
    i = np.r_[i, pose_cells]
    rows = 3 * bench.idx[i % bench.n] + i // bench.n

    def score(pred):
        q = metrics.quantize(pred)
        oriented = pose_score(q[boundary:])
        q = q[:boundary]
        peak = np.maximum.reduceat(q[: len(cells)], offsets)
        quiet = q[len(cells) : end]
        exposure = np.bincount(quiet + 1, weights=bench.dt[bench.rest], minlength=102)
        occupancy = np.r_[np.cumsum(exposure[:0:-1])[::-1], 0] / bench.rest_time
        values = dict(weak=[], soft=[], hold=[], motion_high=[], thresholds=[])
        utility = []
        for limit in metrics.BUDGETS:
            t = int(np.flatnonzero(occupancy <= limit / 100)[0])
            values["thresholds"].append(t)
            hit = peak >= t
            active = q[: len(cells)] >= t
            recall = float(np.average(hit[weak[use]], weights=mass))
            soft_recall = float(hit[soft_events].mean()) if soft_events.any() else None
            coverage = (
                float(np.mean([w[active].sum() for w in hold_time.values()])) if hold_time else None
            )
            high = float((q[end:] >= t).mean()) if len(q) > end else None
            for key, value in zip(
                ("weak", "soft", "hold", "motion_high"), (recall, soft_recall, coverage, high)
            ):
                values[key].append(value)
            terms = [
                (recall, 0.40),
                (soft_recall, 0.25),
                (coverage, 0.25),
                (1 - high if high is not None else None, 0.10),
            ]
            kept = [(v, w) for v, w in terms if v is not None]
            utility.append(sum(v * w for v, w in kept) / sum(w for v, w in kept))
        values["orientation"] = oriented
        values["pooled_utility"] = float(np.average(utility, weights=[1, 2, 2]))
        return values, values["pooled_utility"]

    return rows, score


def search(m, a, meta, x, v, y, folder, trials, reviewed, progress, plan, *, binary=False, replay=None):
    if not 1 <= trials <= 100000:
        raise ValueError("Invalid Optuna trial count")
    timed = replay is not None
    lite = x.shape[-1] == len(encoder.LITE_NAMES) if x is not None else False
    if lite and not timed:
        raise ValueError("PSD Lite requires whole-hold selection")
    if timed and (not binary or not any(w[1] != "swipe" for w in replay.windows)):
        raise ValueError("Whole-hold selection needs complete pointer intervals. Rebuild from the original PSD files.")
    flat = x.reshape(-1, x.shape[-1])
    sample = soft.select(m, a, plan)
    sampling = soft.audit(m, plan, sample)
    sx = flat[sample]
    sy = plan["target"][sample]
    files = meta["file"][sample // 3]
    fold = meta["fold"][sample // 3]
    validation = validation_rows(m, a, y)
    truth = y[validation]
    validation_weight = weights(truth, meta["file"][validation // 3])
    if set(np.unique(fold)) != set(FOLDS):
        raise ValueError("Need labelled files in each development fold")
    dev = np.flatnonzero((meta["fold"] > 0) & ~meta["stress"])
    bench = metrics.Local(a, meta, dev, reviewed)
    score_rows, score = event_evaluation(bench)
    cut = bench.cut
    boundary = len(validation) + len(score_rows)
    needed = np.r_[validation, score_rows, replay.cells()] if timed else np.r_[validation, score_rows]
    all_rows, unpack = np.unique(needed, return_inverse=True)
    check_x = flat[all_rows]
    check_fold = meta["fold"][all_rows // 3]
    available = v.ravel()[all_rows].astype(bool)
    if not np.isin(check_fold, FOLDS).all():
        raise ValueError("Reserved file entered model selection")
    splits = []
    rfe = {}
    baseline = None
    if lite:
        # Re-evaluate V10.1 on these development files with its own 100-column RFE.
        # It is a fixed comparator, outside the 400 new Optuna candidates.
        prior = lp.read_json(ROOT / "timed_reference" / "report.json")["chosen"]["params"]
        reference = np.empty(len(all_rows), "f4")
    for f in FOLDS:
        progress("RFE · file fold", f, len(FOLDS))
        tr = np.flatnonzero(fold != f)
        va = np.flatnonzero(check_fold == f)
        w = weights(sy[tr], files[tr], plan, sample[tr])
        if lite:
            original = common.eliminate(sx[tr, :encoder.DIM], sy[tr], w, WIDTHS, threads(), binary=True)
            cols = original[prior["width"]]
            model = common._fit(sx[np.ix_(tr, cols)], sy[tr], refit_weights(plan, meta, sample[tr], prior),
                                threads(), fit_parameters(prior, cols), binary=True)
            reference[va] = common._predict(model, check_x[np.ix_(va, cols)], threads())
        choices = common.eliminate(sx[tr], sy[tr], w, WIDTHS, threads(), binary=binary)
        rfe[str(f)] = {str(width): idx.tolist() for width, idx in choices.items()}
        splits.append((tr, va, choices))
    lp.atomic_json(folder / "fold_rfe.json", rfe)

    # Independent fits run in parallel. Optuna itself stays serial and seeded.
    workers = min(len(FOLDS), threads()) if timed else 1
    per_fit = max(1, threads() // workers)
    anchor = None
    if lite:
        reference[~available] = -1
        ref_pred = reference[unpack]
        anchor = replay.measure(metrics.quantize(ref_pred[boundary:].reshape(-1, 3)), details=True)
        ref_metrics, _ = score(ref_pred[len(validation):boundary])
        baseline = dict(version="V10.1", params=prior, timing=anchor, **ref_metrics)
        del reference, ref_pred
        progress(f"V10.1 validation · hold/release {anchor['score']:.2%}", 1, 1)

    def objective(trial):
        nonlocal anchor
        width = trial.suggest_categorical("width", WIDTHS)
        trial.suggest_int("num_leaves", 7, 31)
        trial.suggest_float("capacity", 0.55, 1.0)
        trial.suggest_float("learning_rate", 0.035, 0.20, log=True)
        trial.suggest_int("min_child_samples", 16, 170, log=True)
        trial.suggest_float("reg_lambda", 0.05, 25.0, log=True)
        trial.suggest_float("colsample_bytree", 0.6, 1.0)
        trial.suggest_float("weak_boost", 1.0, 5.0)
        trial.suggest_float("soft_mass", 3.0, 10.0)
        trial.suggest_float("pose_balance", 0.0, 1.0)
        if timed:
            trial.suggest_float("rest_weight", .45, 2.0, log=True)
            trial.suggest_float("recovery_weight", 1., 6., log=True)
            trial.suggest_float("history_gain", .04, 1., log=True)
        config = trial.params
        prediction = np.empty(len(all_rows), "f4")

        def fit_split(split):
            tr, va, choices = split
            cols = choices[width]
            model = common._fit(
                sx[np.ix_(tr, cols)], sy[tr],
                refit_weights(plan, meta, sample[tr], config), per_fit,
                fit_parameters(config, cols), binary=binary,
            )
            size = EX.estimate_compact_tree_payload(model)["tree_payload_bytes"]
            # Each fold owns disjoint validation rows.
            prediction[va] = common._predict(model, check_x[np.ix_(va, cols)], per_fit)
            return size

        sizes = list(pool.map(fit_split, splits)) if workers > 1 else list(map(fit_split, splits))
        if max(sizes) > TREE_BUDGET:
            raise optuna.TrialPruned()
        prediction[~available] = -1
        prediction = prediction[unpack]
        scores, utility = score(prediction[len(validation) : boundary])
        rmse = float(
            np.sqrt(
                np.average((prediction[: len(validation)] - truth) ** 2, weights=validation_weight)
            )
        )
        for k, value in scores.items():
            trial.set_user_attr(k, value)
        trial.set_user_attr("rmse", rmse)
        trial.set_user_attr("tree_bytes", max(sizes))
        if timed:
            result = replay.measure(metrics.quantize(prediction[boundary:].reshape(-1, 3)))
            if trial.number == 0 and not lite:
                anchor = result
            if anchor is None:
                raise ValueError("Could not establish the V10 development baseline")
            trial.set_user_attr("timing", result)
            trial.set_user_attr("shortfall", timing.shortfall(result, anchor))
            return timing.objective(rmse, utility, scores["orientation"], result, anchor)
        return orientation.loss(rmse, utility, scores["orientation"])

    def callback(study, t):
        stage = "Optuna · file CV"
        if t.state == optuna.trial.TrialState.COMPLETE:
            best = study.best_trial
            pose = best.user_attrs["orientation"]
            stage += f" · best loss {best.value:.5f}"
            if timed:
                stage += f" · hold/release {best.user_attrs['timing']['score']:.2%}"
            if pose["score"] is not None:
                stage += f" · orientation {pose['score']:.2%} · gap {100 * pose['gap']:.2f} pp"
            else:
                stage += " · insufficient position coverage"
        progress(stage, t.number + 1, trials)
        print("V10.2" if lite else "V10.1" if timed else "V10" if binary else "V9.5", t.number + 1, t.value, t.user_attrs.get("orientation", {}).get("score"), flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    if lite:
        # Same settings with the expanded pool isolate the effect of adding the features.
        study.enqueue_trial(prior)
    if timed:
        timing.enqueue(study, lp.read_json(ROOT / "binary_reference" / "report.json")["chosen"]["params"])
    # Replay the V9.4 configuration under the new loss before exploring alternatives.
    for strength in (0.0, 1.0):
        study.enqueue_trial(dict(
            width=24,
            num_leaves=13,
            capacity=0.8540268585875721,
            learning_rate=0.1613595915196947,
            min_child_samples=170,
            reg_lambda=13.722261744284658,
            colsample_bytree=0.6541804599830732,
            weak_boost=1.9709807961628154,
            soft_mass=3.751878031335255,
            pose_balance=strength,
        ))
    # Seed one strong orientation candidate and one pooled candidate from development CV.
    study.enqueue_trial(dict(
        width=24,
        num_leaves=19,
        capacity=0.8451011394118912,
        learning_rate=0.15920367270673264,
        min_child_samples=104,
        reg_lambda=10.77921505558497,
        colsample_bytree=0.6585759414490553,
        weak_boost=1.0858854708914687,
        soft_mass=4.240206135789734,
        pose_balance=0.04473807397864652,
    ))
    study.enqueue_trial(dict(
        width=24,
        num_leaves=25,
        capacity=0.8842059591703674,
        learning_rate=0.14889073029308494,
        min_child_samples=116,
        reg_lambda=5.457203637494457,
        colsample_bytree=0.8382918510615549,
        weak_boost=1.153376610906134,
        soft_mass=3.2412642145598864,
        pose_balance=0.17495129227852313,
    ))
    study.enqueue_trial(
        dict(
            width=24,
            num_leaves=15,
            capacity=0.98,
            learning_rate=0.095,
            min_child_samples=48,
            reg_lambda=2.0,
            colsample_bytree=0.9,
            weak_boost=1.5,
            soft_mass=6.0,
        )
    )
    study.enqueue_trial(
        dict(
            width=64,
            num_leaves=7,
            capacity=0.805,
            learning_rate=0.142,
            min_child_samples=122,
            reg_lambda=0.10,
            colsample_bytree=0.95,
            weak_boost=1.32,
            soft_mass=4.0,
        )
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        study.optimize(objective, n_trials=trials, callbacks=[callback])
    completed = sorted(
        (
            dict(number=t.number + 1, loss=t.value, params=t.params, **t.user_attrs)
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ),
        key=lambda t: t["loss"],
    )
    if not completed:
        raise RuntimeError("No completed trial within the flash budget")
    result = dict(
        objective=LITE_OBJECTIVE if lite else TIMED_OBJECTIVE if timed else "binary-orientation-v10" if binary else "orientation-v9.5",
        trials=trials,
        completed=completed,
        search_rows=len(sample),
        cut=cut,
        reviewed=reviewed,
        sampling=sampling,
    )
    if lite:
        result["baseline"] = baseline
    lp.atomic_json(folder / "trials.json", result)
    return result


def matrix(x, cells, cols):
    return x.reshape(-1, x.shape[-1])[np.ix_(cells, cols)]


def predict(model, x, cols, idx, valid):
    cells = (3 * idx[:, None] + np.arange(3)).ravel()
    pred = common._predict(model, matrix(x, cells, cols), threads()).reshape(-1, 3)
    return np.where(valid[idx], pred, -1).astype("f4")


def refit(m, a, meta, x, v, plan, folder, study, progress, *, binary=False):
    # Freeze the best loss before touching fold 0. Repeat the fold fits to
    # recover full-resolution OOF scores and thresholds for the chosen trial.
    chosen = study["completed"][0]
    config = chosen["params"]
    width = config["width"]
    sample = soft.select(m, a, plan)
    y = plan["target"]
    folds = meta["fold"][sample // 3]
    fold_rfe = lp.read_json(folder / "fold_rfe.json")
    dev = np.flatnonzero((meta["fold"] > 0) & ~meta["stress"])
    oof = np.empty((len(dev), 3), "f4")
    for f in FOLDS:
        progress("Replay selected model · validation files", f, len(FOLDS))
        cols = fold_rfe[str(f)][str(width)]
        tr = sample[folds != f]
        va = np.flatnonzero((meta["fold"] == f) & ~meta["stress"])
        w = refit_weights(plan, meta, tr, config)
        model = common._fit(matrix(x, tr, cols), y[tr], w, threads(), fit_parameters(config, cols), binary=binary)
        oof[dev.searchsorted(va)] = predict(model, x, cols, va, v)
    progress("Final RFE on development files", 0, 1)
    base = weights(y[sample], meta["file"][sample // 3], plan, sample)
    final = common.eliminate(
        matrix(x, sample, np.arange(x.shape[-1])), y[sample], base, WIDTHS, threads(), binary=binary
    )
    inputs = final[width].tolist()
    lp.atomic_json(
        folder / "rfe_report.json",
        dict(
            feature_names=encoder.names(study["objective"] == LITE_OBJECTIVE),
            by_validation_fold=fold_rfe,
            final={str(k): v.tolist() for k, v in final.items()},
            selected=inputs,
        ),
    )
    tr = np.flatnonzero((y >= 0) & np.repeat(meta["fold"] > 0, 3))
    w = refit_weights(plan, meta, tr, config)
    progress("Fit LightGBM on all eligible development samples", 0, 1)
    model = common._fit(matrix(x, tr, inputs), y[tr], w, threads(), fit_parameters(config, inputs), binary=binary)
    return model, inputs, len(tr), dev, oof
