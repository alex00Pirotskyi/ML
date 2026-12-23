"""Subject-grouped search for a single, reusable embedded EMG level regressor."""
from __future__ import annotations

import json
import os

import joblib
from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import optuna

import export_plus as EX
from . import activity_psd as psd
from .activity_export import export_activity

THRESHOLD = .15  # fixed diagnostic only, never used to binarize the output
CODE_RESERVE = 6656
SEED = 137
HOLD_KINDS = ("MID_LONG_PRESS", "STRONG_LONG_PRESS", "LONG_PRESS", "DRAG_AND_DROP")


def candidates(cols):
    """Only generated PSD features, replicated across all three electrodes."""
    names = [name for name in psd.COLUMNS[:psd.COUNT]
             if all(name.replace("[CH1]", f"[CH{ch}]") in cols for ch in (1, 2, 3))]
    if not names:
        raise ValueError("No matching PSD features on all three channels")
    EX.validate_feature_schema_accessors(names)
    return names


def channel_matrix(base, cols, names, rows, channels):
    """One row per known electrode, no cross-channel imputation."""
    result = np.empty((len(rows), len(names)), np.float32)
    for ch in range(3):
        idx = np.flatnonzero(channels == ch)
        if len(idx):
            local = [n.replace("[CH1]", f"[CH{ch + 1}]") for n in names]
            result[idx] = base[np.ix_(rows[idx], [cols.index(n) for n in local])]
    if not np.isfinite(result).all():
        raise ValueError("Invalid firmware input")
    return result


def metrics(y, pred, w):
    if not len(y):
        return None
    d = pred - y
    return dict(samples=len(y), mae=float(np.average(abs(d), weights=w)),
                rmse=float(np.sqrt(np.average(d*d, weights=w))),
                mean_prediction=float(np.average(pred, weights=w)),
                mean_target=float(np.average(y, weights=w)),
                above_threshold=float(np.mean(pred >= THRESHOLD)))


def slices(y, pred, w, kinds):
    soft = kinds == "SOFT_LONG_PRESS"
    masks = dict(soft_recordings=soft, soft_active=soft & (y >= THRESHOLD),
                 weak=(y >= THRESHOLD) & (y < .40), rest=y <= .08,
                 connected=kinds == "CONNECTED", strong=y >= .60)
    return {key: metrics(y[m], pred[m], w[m]) for key, m in masks.items()}


def search_sample(kinds, limit=120000):
    """Reserve half the search slots for press protocols when available."""
    if len(kinds) <= limit:
        return np.arange(len(kinds))
    rng = np.random.default_rng(SEED)
    press = np.isin(kinds, (*HOLD_KINDS, "SOFT_LONG_PRESS"))
    n = max(min(limit // 2, int(press.sum())), limit - int((~press).sum()))
    return np.sort(np.r_[rng.choice(np.flatnonzero(press), n, replace=False),
                         rng.choice(np.flatnonzero(~press), limit - n, replace=False)])


def phase_masks(y, w, record, times, kinds):
    """Identify persistent activity and a recent return to rest before row sampling.

    These masks only affect training and validation. Never consume a pointer
    label, infer force from the prompt, or cross a masked electrode or gap.
    """
    valid = (y >= 0) & (w > 0)
    active = valid & (y >= THRESHOLD)
    sustained = np.zeros_like(active)
    falling = np.zeros_like(active)
    if times is None:
        return sustained, falling
    lp = np.isin(kinds[record], HOLD_KINDS)[:, None]
    # Five 40 ms bins. Contiguity must hold at every step for the same channel.
    dt = np.diff(times)
    adjacent = (record[1:] == record[:-1]) & (dt > 0) & (dt <= 80)
    linked, high = valid.copy(), active.copy()
    for lag in range(1, min(6, len(y))):
        linked[lag:] &= adjacent[:len(y) - lag, None] & valid[:-lag]
        high[lag:] &= active[:-lag]
        span = (times[lag:] - times[:-lag])[:, None]
        falling[lag:] |= linked[lag:] & active[:-lag] & (span <= 220) & (y[lag:] <= .08)
        if lag == 4:
            sustained[lag:] = linked[lag:] & high[lag:] & (span >= 120) & (span <= 240)
    return sustained & lp, falling & lp


def phase_score(y, pred, w, users, kinds, held, returned):
    """Penalize missed sustained samples and lingering response alongside sample error."""
    parts = [(.44, score(y, pred, w, users, kinds))]
    for mask, target, weight in [(held, True, .28), (returned, False, .28)]:
        if mask.any():
            rmse = np.sqrt(np.average((pred[mask]-y[mask])**2, weights=w[mask]))
            # Penalize a residual above the firmware quiet threshold even
            # when the usual 0.15 activity diagnostic would call it quiet.
            misses = np.mean(pred[mask] < THRESHOLD if target else pred[mask] >= .11)
            parts.append((weight, rmse + .15 * misses))
    return float(sum(k*v for k, v in parts) / sum(k for k, _ in parts))


def phase_weights(held, returned):
    # Train against the same emphasis in fold RFE, model search and refit.
    return 1. + 2. * held + 3. * returned


def fit_weights(y, w, users, kinds, weak_boost):
    # Dampen the influence of participants with hundreds of files and of
    # TAP/SWIPE, without letting a single short file dominate a whole fit.
    def balance(ids):
        _, group, count = np.unique(ids, return_inverse=True, return_counts=True)
        return np.clip(np.sqrt(np.median(count) / count[group]), .4, 2.5)
    weights = w * balance(users) * balance(kinds)
    weights[(y >= THRESHOLD) & (y < .4)] *= weak_boost
    return weights / weights.mean()


def score(y, pred, w, users, kinds):
    """Equal influence per participant plus explicit weak/soft and rest costs."""
    error = (pred-y)**2
    _, group = np.unique(users, return_inverse=True)
    by_user = np.sqrt(np.bincount(group, weights=w*error) / np.bincount(group, weights=w))
    parts = [(0.5, by_user.mean())]
    active = y >= THRESHOLD
    for weight, mask, target in [
        (.20, active & (y < .4), True),
        (.15, active & (kinds == "SOFT_LONG_PRESS"), True),
        (.15, y <= .08, False),
    ]:
        if mask.any():
            rmse = np.sqrt(np.average(error[mask], weights=w[mask]))
            # Penalize a residual above the firmware quiet threshold even
            # when the usual 0.15 activity diagnostic would call it quiet.
            misses = np.mean(pred[mask] < THRESHOLD if target else pred[mask] >= .11)
            parts.append((weight, rmse + .15 * misses))
    return float(sum(k*v for k, v in parts) / sum(k for k, _ in parts))


def _fit(x, y, w, threads, params, *, binary=False):
    estimator = LGBMClassifier if binary else LGBMRegressor
    model = estimator(objective="binary" if binary else "regression", n_jobs=threads, random_state=SEED,
                          deterministic=True, force_col_wise=True, verbosity=-1,
                          max_bin=127, **params)
    model.fit(x, y, sample_weight=w)
    return model


def _predict(model, x, threads):
    return np.clip(model.booster_.predict(x, num_threads=threads), 0., 1.)


def eliminate(x, y, w, sizes, threads, *, binary=False):
    """Recompute importance after removing features, on training rows alone."""
    pool = np.arange(x.shape[1])
    options = {}
    for width in sorted(sizes, reverse=True):
        if len(pool) > width:
            model = _fit(x[:, pool], y, w, threads, dict(n_estimators=48, num_leaves=15,
                         learning_rate=.10, min_child_samples=24, colsample_bytree=.85), binary=binary)
            gain = model.booster_.feature_importance(importance_type="gain")
            pool = np.sort(pool[np.argsort(-gain, kind="stable")[:width]])
        options[width] = pool
    return options


def _params(values, budget):
    # With at most 32 leaves, export_plus uses six bytes/node + a uint16 root.
    leaves = values["num_leaves"]
    cap = (budget - CODE_RESERVE) // (6 * (2 * leaves - 1) + 2)
    trees = max(1, int(min(200, cap) * values["capacity"]))
    return dict(n_estimators=trees, num_leaves=leaves, learning_rate=values["learning_rate"],
                min_child_samples=values["min_child_samples"], reg_lambda=values["reg_lambda"],
                colsample_bytree=values["colsample_bytree"])


def _search(x, y, w, users, kinds, folds, budget, trials, threads, progress, held, returned):
    sizes = sorted({min(x.shape[1], n) for n in (6, 12, 24)})
    splits, fold_rfe = [], {}
    for f in np.unique(folds):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        progress(stage="Select features within each training fold", current=len(splits), total=len(np.unique(folds)))
        wt = fit_weights(y[tr], w[tr] * phase_weights(held[tr], returned[tr]), users[tr], kinds[tr], 1.)
        options = eliminate(x[tr], y[tr], wt, sizes, threads)
        fold_rfe[str(f)] = {str(s): v.tolist() for s, v in options.items()}
        splits.append((tr, va, options, wt))

    def objective(trial):
        width = trial.suggest_categorical("width", sizes)
        trial.suggest_int("num_leaves", 7, 31)
        trial.suggest_float("capacity", .55, 1.)
        trial.suggest_float("learning_rate", .035, .18, log=True)
        trial.suggest_int("min_child_samples", 20, 200, log=True)
        trial.suggest_float("reg_lambda", .2, 20., log=True)
        trial.suggest_float("colsample_bytree", .65, 1.)
        boost = trial.suggest_float("weak_boost", 1., 2.5)
        params = _params(trial.params, budget)
        pred = np.empty(len(y), np.float32)
        sizes_used = []
        for tr, va, options, wt in splits:
            idx = options[width]
            weight = wt.copy()
            weight[(y[tr] >= THRESHOLD) & (y[tr] < .40)] *= boost
            model = _fit(x[np.ix_(tr, idx)], y[tr], weight / weight.mean(), threads, params)
            size = EX.estimate_compact_tree_payload(model)["total_static_data_bytes"]
            if size > budget - CODE_RESERVE:
                raise optuna.TrialPruned()
            sizes_used.append(size)
            pred[va] = _predict(model, x[np.ix_(va, idx)], threads)
        trial.set_user_attr("bytes", max(sizes_used))
        trial.set_user_attr("rmse", metrics(y, pred, w)["rmse"])
        trial.set_user_attr("slices", slices(y, pred, w, kinds))
        trial.set_user_attr("phases", {
            name: metrics(y[m], pred[m], w[m])
            for name, m in (("sustained", held), ("returned", returned))})
        return phase_score(y, pred, w, users, kinds, held, returned)

    def callback(study, trial):
        progress(stage="Compare activity models on unseen participants", current=trial.number+1, total=trials)
        print("LP_ACTIVITY trial", trial.number+1, "loss", trial.value, "bytes", trial.user_attrs.get("bytes"), flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(dict(width=min(12, x.shape[1]), num_leaves=15, capacity=.97,
                            learning_rate=.095, min_child_samples=60, reg_lambda=2.,
                            colsample_bytree=.90, weak_boost=1.5))
    study.optimize(objective, n_trials=trials, callbacks=[callback])
    valid = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not valid:
        raise RuntimeError("No activity model within the firmware budget")
    best = min(t.value for t in valid)
    # Prefer a smaller payload only for very similar validation losses.
    chosen = min((t for t in valid if t.value <= best+.0003),
                 key=lambda t: (t.user_attrs["bytes"], t.value))
    return chosen, sizes, fold_rfe


def train_activity(base, targets, weights, folds, record, cols, records, out,
                   output_names, budget, trials, progress, *, times=None):
    threads = max(1, int(os.environ.get("LP_ACTIVITY_THREADS", min(8, os.cpu_count() or 1))))
    out.mkdir(parents=True, exist_ok=True)
    if targets.shape != weights.shape or targets.shape != (len(base), 3):
        raise ValueError("Invalid activity target shape")
    if not all(np.isfinite(z).all() for z in (base, targets, weights)):
        raise ValueError("Nonfinite activity training data")
    if np.any(targets > 1) or np.any((targets < 0) & (weights > 0)):
        raise ValueError("Invalid activity label or missing channel mask")
    users = np.asarray([r["user"] for r in records])
    kinds = np.asarray([r["kind"] for r in records])
    if (not np.isin(folds, range(5)).all() or
            len(set(zip(users[record], folds))) != len(set(users[record]))):
        raise ValueError("Invalid fold assignment or participant leakage")
    names = candidates(cols)
    known = (targets >= 0) & (weights > 0)
    dev, channel = np.nonzero(known & (folds[:, None] != 0))
    y, w = targets[dev, channel], weights[dev, channel]
    if len(np.unique(folds[dev])) < 2 or not np.any(known[folds == 0]):
        raise ValueError("Need development folds and a reserved participant fold")
    if not np.any(y <= .08) or not np.any(y >= THRESHOLD):
        raise ValueError("Need both resting and active muscle examples for training")
    group, kind = users[record[dev]], kinds[record[dev]]
    # Derive context before subsampling. Reserved PSD targets never enter search.
    held_rows, returned_rows = phase_masks(targets, weights * (folds[:, None] != 0),
                                           record, times, kinds)
    held, returned = held_rows[dev, channel], returned_rows[dev, channel]
    fit_w = w * phase_weights(held, returned)
    # Tune on a deterministic, target-independent subsample. Refit the winner
    # on all confident development electrodes, including partial observations.
    sample = search_sample(kind)
    x = channel_matrix(base, cols, names, dev[sample], channel[sample])
    trial, sizes, split_rfe = _search(x, y[sample], w[sample], group[sample], kind[sample],
                                      folds[dev[sample]], budget, trials, threads, progress,
                                      held[sample], returned[sample])
    progress(stage="Refit on all development participants", current=0, total=1)
    pools = eliminate(x, y[sample], fit_weights(y[sample], fit_w[sample], group[sample], kind[sample], 1.),
                      sizes, threads)
    indices = pools[trial.params["width"]].tolist()
    selected = [names[i] for i in indices]
    params = _params(trial.params, budget)
    x = channel_matrix(base, cols, selected, dev, channel)
    model = _fit(x, y, fit_weights(y, fit_w, group, kind, trial.params["weak_boost"]), threads, params)
    del x
    info = dict(group_name="lp_activity", selected_indices=indices, preprocessing="none",
                model_family="lightgbm", shared_scalar=True, channel_placeholder="CH1",
                output_names=list(output_names), params=params, search_params=trial.params)
    artifact = dict(model=model, indices=indices, preprocessing="none", shared_scalar=True,
                    target_columns=list(output_names))
    joblib.dump(artifact, out / "model.pkl")
    for filename, value in [
        ("feature_schema.json", dict(feature_map=dict(enumerate(names)), output_names=list(output_names),
                                     channel_placeholder="CH1", array_input_order="channel-major",
                                     psd_feature_order=psd.NAMES)),
        ("model_info.json", info),
        ("rfe_report.json", dict(feature_names=names, by_validation_fold=split_rfe,
                                 final={str(k): v.tolist() for k, v in pools.items()}, selected=indices)),
    ]:
        (out / filename).write_text(json.dumps(value, indent=2, allow_nan=False))

    progress(stage="Compile firmware and check C predictions", current=0, total=1)
    check = np.unique(dev)
    check = check[np.linspace(0, len(check)-1, min(2048, len(check)), dtype=int)]
    check_x = channel_matrix(base, cols, selected, np.repeat(check, 3), np.tile(np.arange(3), len(check)))
    expected = _predict(model, check_x, threads).reshape(-1, 3)
    export, parity = export_activity(artifact, info, out, selected, check_x.reshape(len(check), 3, -1),
                                     expected, budget)
    footprint = parity.get("cortex_m4f_bytes") or parity.get("object_bytes")
    if not footprint or not export["total_static_data_bytes"] <= footprint <= budget:
        raise RuntimeError("Cannot verify the compiled model size. Install binutils and check the flash budget.")
    progress(stage="Evaluate reserved participants", current=0, total=1)
    test, electrode = np.nonzero(known & (folds[:, None] == 0))
    pred = _predict(model, channel_matrix(base, cols, selected, test, electrode), threads)
    truth, conf = targets[test, electrode], weights[test, electrode]
    baseline = np.full_like(truth, np.average(y, weights=w))
    held_users = users[record[test]]
    per_user = [metrics(truth[m], pred[m], conf[m]) for m in
                (held_users == u for u in np.unique(held_users))]
    return dict(model_bytes=export["total_static_data_bytes"], features=selected, n_candidates=len(names),
                selected_psd_features=[psd.NAMES[psd.COLUMNS.index(n)] for n in selected],
                training_rows=len(dev), search_rows=len(sample), learning_algorithm="shared LightGBM regression",
                development_recordings=len(np.unique(record[dev])), heldout_recordings=len(np.unique(record[test])),
                heldout_participants=len(per_user), threshold=THRESHOLD, preprocessing="none", parameters=params,
                cv_phases=trial.user_attrs["phases"], phase_rows=dict(
                    sustained=int(held.sum()), returned=int(returned.sum()),
                    drag_sustained=int((held & (kind == "DRAG_AND_DROP")).sum()),
                    drag_returned=int((returned & (kind == "DRAG_AND_DROP")).sum())),
                cv_rmse=trial.user_attrs["rmse"], cv_loss=trial.value, cv_slices=trial.user_attrs["slices"],
                holdout=metrics(truth, pred, conf), constant_baseline=metrics(truth, baseline, conf),
                holdout_slices=slices(truth, pred, conf, kinds[record[test]]),
                heldout_macro_rmse=float(np.mean([v["rmse"] for v in per_user])),
                heldout_worst_rmse=max(v["rmse"] for v in per_user),
                heldout_by_channel={str(c+1): metrics(truth[electrode == c], pred[electrode == c],
                                                     conf[electrode == c]) for c in range(3)},
                c_parity=parity, export=export)
