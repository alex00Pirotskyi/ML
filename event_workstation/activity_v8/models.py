"""Bounded comparisons. No gesture labels, channel ID or downstream decisions."""

from itertools import combinations

from lightgbm import LGBMClassifier
import numpy as np
from sklearn.linear_model import LogisticRegression

from . import SEED
from .labels import ACTIVE, REST, ARTIFACT

BASE = "local_logistic"
OLD = "legacy_targets"
SPECS = {
    "adaptive_logistic": [0, 1, 4, 5, 8, 10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
    BASE: [16, 17, 18, 19, 20, 21, 22, 23],
    OLD: list(range(16)),
    "local_labels": list(range(16)),
    "current": list(range(16, 26)),
    "history": list(range(16, 31)),
}
VARIANTS = dict(quality="history", filtered="history")
FOLDS = (1, 2, 3, 4)


def layout(m):
    people = sorted({r["user"] for r in m["records"]})
    kinds = sorted({r["kind"] for r in m["records"]})
    n = m["frames"]
    fields = {
        k: np.empty(n, d)
        for k, d in zip(("person", "protocol", "fold", "file"), ("i4", "i2", "i1", "i4"))
    }
    for i, r in enumerate(m["records"]):
        j = r["offset"]
        sl = slice(j, j + r["frames"])
        fields["person"][sl] = people.index(r["user"])
        fields["protocol"][sl] = kinds.index(r["kind"])
        fields["fold"][sl] = -1 if r["stress"] else r["fold"]
        fields["file"][sl] = i
    return dict(**fields, people=people, kinds=kinds)


def training_pool(m, a, old=False, manual_only=False):
    rng = np.random.default_rng(SEED)
    indices, labels, owners, weights = [], [], [], []
    for r in m["records"]:
        if not r["fold"] or r["stress"]:
            continue
        j = r["offset"]
        sl = slice(j, j + r["frames"])
        y = a["y"][sl].copy()
        if old:
            v = a["old"][sl]
            y[:] = np.where(v < 0, -1, (v >= 0.15).astype("i1"))
            if "manual" in a:
                use = a["manual"][sl]
                y[use] = a["y"][sl][use]
        if manual_only:
            y[~a["manual"][sl]] = -1
        y[y == ARTIFACT] = REST
        y[a["valid"][sl] == 0] = -1
        # Cap each contiguous event and then the recording, preserving short bursts.
        ids = []
        for c in range(3):
            v = y[:, c]
            starts = np.flatnonzero(a["gap"][sl] | np.r_[True, v[1:] != v[:-1]])
            ends = np.r_[starts[1:], len(v)]
            for group in (REST, ACTIVE):
                ok = v[starts] == group
                b, e = starts[ok], ends[ok]
                if len(b):
                    for k in range(3):
                        good = e - b > k
                        ids.extend(
                            (
                                (j + b[good] + ((e - b)[good] * rng.random(good.sum())).astype(int)) * 3
                                + c
                            ).tolist()
                        )
        ids = np.unique(ids)
        if not len(ids):
            continue
        if len(ids) > 96:
            ids = np.sort(rng.choice(ids, 96, replace=False))
        indices.extend(ids)
        labels.extend(y.ravel()[ids - 3 * j])
        owners.extend([r["user"]] * len(ids))
        weights.extend([1.0 / len(ids)] * len(ids))
    _, owner = np.unique(owners, return_inverse=True)
    return np.array(indices, int), np.array(labels, "i1"), owner, np.asarray(weights)


def score(margin):
    # Monotone bounded evidence, deliberately not a probability calibration.
    return np.float32(0.5) + np.float32(0.5) * margin / (np.float32(2) + np.abs(margin))


def fit(name, x, pool, folds, allowed):
    ix, y, owner, w = pool
    keep = np.isin(folds[ix // 3], allowed)
    xx = x[ix[keep]][:, SPECS[name]]
    yy = y[keep]
    if len(np.unique(yy)) != 2:
        raise ValueError("Both classes required within each training partition")
    w = w[keep]
    u = owner[keep]
    w = w / np.bincount(u, weights=w)[u]
    w = w / np.bincount(yy, weights=w)[yy]
    w = w / w.mean()
    if name in (BASE, "adaptive_logistic"):
        clf = LogisticRegression(max_iter=800, random_state=SEED).fit(xx, yy, sample_weight=w)
        return dict(
            kind="linear",
            inputs=SPECS[name],
            coef=clf.coef_[0].astype("f4").tolist(),
            bias=float(np.float32(clf.intercept_[0])),
        )
    clf = LGBMClassifier(
        n_estimators=32,
        num_leaves=12,
        max_depth=5,
        min_child_samples=80,
        learning_rate=0.14,
        random_state=SEED,
        deterministic=True,
        n_jobs=1,
        force_col_wise=True,
        verbosity=-1,
        max_bin=127,
    )
    clf.fit(xx, yy, sample_weight=w)
    nodes = []

    def add(node):
        i = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[i] = [float(np.float32(node["leaf_value"])), 255, 0]
        else:
            value = node["threshold"]
            threshold = np.float32(value)
            if threshold > value:
                threshold = np.nextafter(threshold, np.float32(-np.inf))
            add(node["left_child"])
            right = add(node["right_child"])
            nodes[i] = [float(threshold), SPECS[name][node["split_feature"]], right - i]
        return i

    for tree in clf.booster_.dump_model()["tree_info"]:
        add(tree["tree_structure"])
        nodes.append([0.0, 254, 0])
    # Exported scorer uses these float32 weights. Cross-check the original booster.
    artifact = dict(kind="trees", inputs=SPECS[name], nodes=nodes)
    expected = clf.booster_.predict(xx[:2048], raw_score=True, num_threads=1)
    err = np.max(abs(expected - predict(artifact, x[ix[keep][:2048]], raw=True)))
    if err > 1e-4:
        raise ValueError("Tree conversion mismatch")
    artifact["margin_error"] = float(err)
    return artifact


def predict(model, x, raw=False):
    if model["kind"] == "linear":
        y = np.full(len(x), model["bias"], "f4")
        for idx, w in zip(model["inputs"], model["coef"]):
            y += x[:, idx] * np.float32(w)
    else:
        # The native interpreter follows exactly the rounded embedded cut points.
        from .trees import evaluate

        y = evaluate(model["nodes"], x)
    return y if raw else score(y)


def crossfit(m, a, info, folder, progress=print, manual_only=False):
    """Each pair of omitted folds supplies two inner validations. Never access fold zero."""
    folder.mkdir(exist_ok=True, parents=True)
    x = a["x"].reshape(-1, 32)
    pools = {old: training_pool(m, a, old, manual_only) for old in (False, True)}
    combos = [(i,) for i in FOLDS] + list(combinations(FOLDS, 2))
    for k, omit in enumerate(combos):
        train = sorted(set(FOLDS) - set(omit))
        targets = np.flatnonzero(np.isin(info["fold"], omit))
        flat = (targets[:, None] * 3 + np.arange(3)).ravel()
        xval = x[flat]
        part = {}
        for name in SPECS:
            model = fit(name, x, pools[name == OLD], info["fold"], train)
            part[name] = predict(model, xval).reshape(-1, 3)
        np.savez(folder / ("".join(map(str, omit)) + ".npz"), index=targets, **part)
        progress("Grouped out-of-fold scores", k + 1, len(combos))
    return pools
