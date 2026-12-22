"""Grouped development fits. Targets are local intervals and every classifier shares weights across electrodes."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from .. import lp_activity as lp
from ..activity_v8.models import layout
from ..activity_v8.oracle import decode
from . import SEED, encoder
from .labels import ACTIVE, REST, ARTIFACT, spans

SPECS = {
    "existing": list(range(16)),
    "normalized": list(range(16, 24)),
    "dynamics": list(range(16, 32)),
    "augmented": list(range(16, 32)),
    "dual_reference": [0, 1, 4, 5, 8, 9, 10, 11] + list(range(16, 24)),
}
FOLDS = (1, 2, 3, 4)


def index(m, a):
    meta = layout(m)
    for key in ("quiet", "reverse", "counted"):
        meta[key] = np.zeros(len(a["t"]), bool)
    reset = meta["reset"] = np.zeros(len(a["t"]), bool)
    for r in m["records"]:
        i = r["offset"]
        sl = slice(i, i + r["frames"])
        meta["quiet"][sl] = r["quiet"]
        meta["reverse"][sl] = r["pose"] == "reverse"
        meta["counted"][sl] = r["clock"] != "changed PSD"
        dt = np.diff(a["t"][sl])
        reset[sl] = np.r_[True, (dt <= 0) | (dt > 150)] | (a["gap"][sl] & meta["counted"][sl])
    return meta


def pool(m, a, valid):
    rng = np.random.default_rng(SEED)
    ids = []
    labels = []
    mass = []
    for r in m["records"]:
        if r["fold"] == 0 or (r["stress"] and "manual" not in a):
            continue
        i = r["offset"]
        sl = slice(i, i + r["frames"])
        y = a["y"][sl].copy()
        if r["stress"]:
            y[y != ARTIFACT] = -1
        y[y == ARTIFACT] = REST
        y[valid[sl] == 0] = -1
        event_rows = []
        for c in range(3):
            for label in (REST, ACTIVE):
                for b, e in spans(y[:, c] == label, a["gap"][sl]):
                    # Keep both edges and all short bursts. Every event has equal total mass.
                    pos = np.unique(np.r_[b, e - 1, rng.integers(b, e, size=min(4, e - b))])
                    event_rows.append(((i + pos) * 3 + c, label))
        if not event_rows:
            continue
        for ix, label in event_rows:
            ids.extend(ix)
            labels.extend([label] * len(ix))
            mass.extend([1.0 / (len(ix) * len(event_rows))] * len(ix))
    return np.array(ids, int), np.array(labels, "i1"), np.asarray(mass)


def statistics(m, a):
    # Only local automatic or reviewed rest can set the perturbation limits.
    rows = []
    for k, r in enumerate(m["records"]):
        if not r["fold"] or r["stress"]:
            continue
        j = r["offset"]
        sl = slice(j, j + r["frames"])
        for c in range(3):
            rest = a["y"][sl, c] == REST
            if rest.sum() < 20:
                continue
            x = decode(a["raw"][sl, c, 1:][rest])
            center = np.median(x, axis=0)
            spread = 1.4826 * np.median(abs(x - center), axis=0)
            drift = abs(np.median(x[-10:]) - np.median(x[:10]))
            rows.append((k, c, r["user"], center, spread, drift))
    return rows


def limits(stats, records):
    grouped = {}
    noise = []
    drift = []
    for k, c, user, center, spread, d in stats:
        if k not in records:
            continue
        grouped.setdefault((user, c), []).append(center)
        noise.append(spread)
        drift.append(d)
    diffs = np.vstack([np.diff(x, axis=0) for x in grouped.values() if len(x) > 1])
    common = diffs.mean(1)
    return dict(
        gain=float(np.percentile(abs(common), 75)),
        band=float(np.percentile(abs(diffs - common[:, None]), 75)),
        noise=float(np.percentile(noise, 50)),
        drift=float(np.percentile(drift, 75)),
    )


def perturb(raw, centers, bounds, rng):
    db = decode(raw[:, :, 1:])
    rand = lambda shape: rng.uniform(-1, 1, shape).astype("f4")
    gain = rand((1, 3, 1)) * bounds["gain"]
    tilt = rand((1, 3, 4)) * bounds["band"]
    noise = rand(db.shape) * bounds["noise"]
    drift = rand((1, 3, 1)) * bounds["drift"] * np.linspace(0, 1, len(raw), dtype="f4")[:, None, None]
    # Attenuate the power above rest in one or more bands by at most the
    # measured inter-session variation, instead of shifting target labels.
    loss = rng.uniform(0, bounds["band"], size=(1, 3, 4)).astype("f4")
    contracted = centers + (db - centers) * np.power(10.0, -loss / 10.0)
    altered = contracted + gain + tilt + noise + drift
    out = raw.copy()
    out[:, :, 1:] = np.rint(10000 * np.log10(0.999 + 10 ** (altered / 10.0))).clip(0, 65535).astype("u2")
    valid = (raw.max(2) < 65535) & (db.mean(2) > -23)
    out[~valid] = raw[~valid]
    return out, (contracted + noise - centers).mean(2)


def augment(m, a, meta, stats, records, pool, bounds):
    ids, y, w = pool
    rng = np.random.default_rng(SEED)
    centers = {}
    for k, c, _, mu, _, _ in stats:
        if k in records:
            centers.setdefault(k, np.full((3, 4), np.nan, "f4"))[c] = mu
    xs = []
    ix = []
    for k, values in centers.items():
        r = m["records"][k]
        i = r["offset"]
        j = i + r["frames"]
        sl = slice(i, j)
        b, e = ids.searchsorted([3 * i, 3 * j])
        if b == e:
            continue
        raw, delta = perturb(a["raw"][sl], np.nan_to_num(values), bounds, rng)
        x, valid = encoder.encode(raw, meta["reset"][sl], meta["counted"][sl])
        ok = (valid > 0) & np.isfinite(values[:, 0])[None, :]
        at = ids[b:e] - 3 * i
        # Reject ambiguous attenuated responses, perturbed nonquiet negatives,
        # and invalid examples. Never perturb adjudicated artifacts as rest.
        dy = delta.ravel()[at]
        keep = ok.ravel()[at] & np.where(y[b:e] == 1, dy > 0.65, abs(dy) < 1.0)
        keep &= a["y"][sl].ravel()[at] != ARTIFACT
        if keep.any():
            ix.append(np.arange(b, e)[keep])
            xs.append(x.reshape(-1, 32)[at[keep]])
    if not ix:
        raise ValueError("Insufficient quiet references for perturbation")
    return np.concatenate(ix), np.vstack(xs)


def predict(model, x):
    z = np.full(len(x), model["bias"], "f4")
    for key, w in zip(model["inputs"], model["weights"]):
        z += np.float32(w) * x[:, key]
    return np.float32(0.5) + np.float32(0.5) * z / (np.float32(4.0) + np.abs(z))


def fit(x, pool, meta, use, features, extra=None):
    ids, y, w = pool
    keep = use[ids // 3]
    ix = np.flatnonzero(keep)
    xx = x.reshape(-1, 32)[ids[ix]][:, features]
    if extra is not None:
        add, aug = extra
        assert keep[add].all()
        xx = np.vstack((xx, aug[:, features]))
        ix = np.r_[ix, add]
    balance = w[ix] / np.bincount(ix, minlength=len(ids))[ix]
    owner = meta["person"][ids[ix] // 3]
    balance /= np.bincount(owner, weights=balance)[owner]
    balance /= np.bincount(y[ix], weights=balance)[y[ix]]
    clf = LogisticRegression(C=0.1, max_iter=600, random_state=SEED)
    clf.fit(xx, y[ix], sample_weight=balance / balance.mean())
    return dict(
        inputs=features,
        weights=clf.coef_[0].astype("f4").tolist(),
        bias=float(np.float32(clf.intercept_[0])),
        training_rows=len(ix),
    )


def fit_partition(m, a, meta, x, valid, training, stats, use, test, folder):
    allowed = set(np.unique(meta["file"][use]))
    bounds = limits(stats, allowed)
    extra = augment(m, a, meta, stats, allowed, training, bounds)
    if "manual" in a:
        # Adjudicated artifacts on the training wearers are hard negatives.
        # Do not expose held-out wearers or poses via the diagnostic set.
        artifacts = (meta["fold"] < 0) & (a["y"] == ARTIFACT).any(1)
        artifacts &= np.isin(meta["person"], np.unique(meta["person"][use]))
        if not meta["reverse"][use].any():
            artifacts &= ~meta["reverse"]
        use = use | artifacts
    models = {}
    values = {}
    xval = x[test].reshape(-1, 32)
    for name, features in SPECS.items():
        model = fit(x, training, meta, use, features, extra if name == "augmented" else None)
        models[name] = model
        values[name] = np.where(valid[test] > 0, predict(model, xval).reshape(-1, 3), -1.0)
    lp.atomic_json(folder.with_suffix(".json"), dict(bounds=bounds, models=models))
    np.savez(folder.with_suffix(".npz"), idx=np.flatnonzero(test), **values)


def prepare(m, a, folder, progress=print):
    folder.mkdir(exist_ok=True, parents=True)
    meta = index(m, a)
    x, valid = encoder.encode(a["raw"], meta["reset"], meta["counted"])
    training = pool(m, a, valid)
    order = training[0].argsort()
    training = tuple(arr[order] for arr in training)
    stats = statistics(m, a)
    dev = meta["fold"] > 0
    for f in FOLDS:
        progress("Wearer held out", f, 4)
        fit_partition(
            m,
            a,
            meta,
            x,
            valid,
            training,
            stats,
            dev & (meta["fold"] != f),
            meta["fold"] == f,
            folder / str(f),
        )
    return meta, x, valid, training, stats
