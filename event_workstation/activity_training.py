"""Subject-grouped search for a single, reusable embedded EMG level regressor."""
from __future__ import annotations

from itertools import combinations
import json
import os
import re

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import optuna

import export_plus as EX
from tap_f1_features import FeatureMaker
from .activity_export import export_activity

THRESHOLD = .15  # fixed diagnostic only, never used to binarize the output
CODE_RESERVE = 2560
SEED = 137
LOCAL = re.compile(
    r"p_core->(?:(?:wl|wl_head|wl_tail|cload_lite\.(?:rise10|fall10|range10|dev3|xm))"
    r"\[CH1\]|emg_psd\[(?:0|EMG_PSD_HISTORY_SIZE - 1)\]\[CH1\]\[[0-4]\])"
)


def candidates(cols):
    """Only fields available separately for each electrode. CH1 is a placeholder."""
    raw = [n for n in cols if LOCAL.fullmatch(n) and all(
        n.replace("[CH1]", f"[CH{i}]") in cols for i in (2, 3))]
    if not raw:
        raise ValueError("No matching firmware fields on all three channels")
    psd = [n for n in raw if "emg_psd" in n]
    names = list(raw)
    for a, b in combinations(psd, 2):
        # Within-frame spectrum shape and same-zone changes over time.
        if a.split("[CH1]")[0] == b.split("[CH1]")[0] or a[-3:] == b[-3:]:
            names.extend([f"p_core->diff({a}, {b})", f"p_core->ratio({a}, {b})"])
    EX.validate_feature_schema_accessors(names)
    return names


def channel_matrix(base, cols, names, rows, channels):
    """One row per known electrode, no cross-channel imputation."""
    result = np.empty((len(rows), len(names)), np.float32)
    for ch in range(3):
        idx = np.flatnonzero(channels == ch)
        if len(idx):
            local = [n.replace("[CH1]", f"[CH{ch + 1}]") for n in names]
            result[idx] = FeatureMaker(cols, local)(base[rows[idx]])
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
            misses = np.mean((pred[mask] >= THRESHOLD) != target)
            parts.append((weight, rmse + .15 * misses))
    return float(sum(k*v for k, v in parts) / sum(k for k, _ in parts))


def _fit(x, y, w, threads, params):
    model = LGBMRegressor(objective="regression", n_jobs=threads, random_state=SEED,
                          deterministic=True, force_col_wise=True, verbosity=-1,
                          max_bin=127, **params)
    model.fit(x, y, sample_weight=w)
    return model


def _predict(model, x, threads):
    return np.clip(model.booster_.predict(x, num_threads=threads), 0., 1.)


def eliminate(x, y, w, sizes, threads):
    """Recompute importance after removing features, on training rows alone."""
    pool = np.arange(x.shape[1])
    options = {}
    for width in sorted(sizes, reverse=True):
        if len(pool) > width:
            model = _fit(x[:, pool], y, w, threads, dict(n_estimators=48, num_leaves=15,
                         learning_rate=.10, min_child_samples=24, colsample_bytree=.85))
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


def _search(x, y, w, users, kinds, folds, budget, trials, threads, progress):
    sizes = sorted({min(x.shape[1], n) for n in (6, 12, 24)})
    splits, fold_rfe = [], {}
    for f in np.unique(folds):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        progress(stage="Select features within each training fold", current=len(splits), total=len(np.unique(folds)))
        wt = fit_weights(y[tr], w[tr], users[tr], kinds[tr], 1.)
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
        return score(y, pred, w, users, kinds)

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
                   output_names, budget, trials, progress):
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
    # Tune on a deterministic, target-independent subsample. Refit the winner
    # on all confident development electrodes, including partial observations.
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(y), min(120000, len(y)), replace=False))
    x = channel_matrix(base, cols, names, dev[sample], channel[sample])
    trial, sizes, split_rfe = _search(x, y[sample], w[sample], group[sample], kind[sample],
                                      folds[dev[sample]], budget, trials, threads, progress)
    progress(stage="Refit on all development participants", current=0, total=1)
    pools = eliminate(x, y[sample], fit_weights(y[sample], w[sample], group[sample], kind[sample], 1.),
                      sizes, threads)
    indices = pools[trial.params["width"]].tolist()
    selected = [names[i] for i in indices]
    params = _params(trial.params, budget)
    x = channel_matrix(base, cols, selected, dev, channel)
    model = _fit(x, y, fit_weights(y, w, group, kind, trial.params["weak_boost"]), threads, params)
    del x
    info = dict(group_name="lp_activity", selected_indices=indices, preprocessing="none",
                model_family="lightgbm", shared_scalar=True, channel_placeholder="CH1",
                output_names=list(output_names), params=params, search_params=trial.params)
    artifact = dict(model=model, indices=indices, preprocessing="none", shared_scalar=True,
                    target_columns=list(output_names))
    joblib.dump(artifact, out / "model.pkl")
    for filename, value in [
        ("feature_schema.json", dict(feature_map=dict(enumerate(names)), output_names=list(output_names),
                                     channel_placeholder="CH1", array_input_order="channel-major")),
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
                training_rows=len(dev), search_rows=len(sample), learning_algorithm="shared LightGBM regression",
                development_recordings=len(np.unique(record[dev])), heldout_recordings=len(np.unique(record[test])),
                heldout_participants=len(per_user), threshold=THRESHOLD, preprocessing="none", parameters=params,
                cv_rmse=trial.user_attrs["rmse"], cv_loss=trial.value, cv_slices=trial.user_attrs["slices"],
                holdout=metrics(truth, pred, conf), constant_baseline=metrics(truth, baseline, conf),
                holdout_slices=slices(truth, pred, conf, kinds[record[test]]),
                heldout_macro_rmse=float(np.mean([v["rmse"] for v in per_user])),
                heldout_worst_rmse=max(v["rmse"] for v in per_user),
                heldout_by_channel={str(c+1): metrics(truth[electrode == c], pred[electrode == c],
                                                     conf[electrode == c]) for c in range(3)},
                c_parity=parity, export=export)
