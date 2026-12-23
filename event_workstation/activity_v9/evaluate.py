"""Evaluate frozen development decisions on the same held-out spectra."""

from hashlib import sha256
import numpy as np
from ..activity_v8.oracle import decode
from . import metrics, train, encoder, orientation


def scores(raw, reset, counted, model):
    regressor, inputs = model
    if any(i >= encoder.DIM for i in inputs):
        x, v = encoder.encode(raw, reset, counted, lite=True)
    else:
        x, v = encoder.encode(raw, reset, counted)
    return metrics.quantize(train.predict(regressor, x, inputs, np.arange(len(v)), v))


def regression(y, pred):
    use = (y >= 0) & (pred >= 0)
    if not use.any():
        return dict(n=0, rmse=None, mae=None)
    residual = pred[use].astype("f8") - y[use]
    return dict(
        n=int(use.sum()),
        rmse=float(np.sqrt(np.mean(residual**2))),
        mae=float(np.mean(abs(residual))),
    )


def matched_quiet(local, q, cut):
    """Post-fit mean rates across 1–5% actual quiet occupancy. Do not select a threshold."""
    values = q.T.ravel()

    def curve(scores, weights=None):
        # Sweep 101 (disabled) down to 0. Unavailable scores (-1) stay in the denominator.
        bins = np.bincount(scores + 1, weights=weights, minlength=102)
        return np.r_[0, np.cumsum(bins[:0:-1])] / bins.sum()

    if local.rest_time <= 0:
        return {}
    x = curve(values[local.rest], local.dt[local.rest])
    if x[-1] < 0.05:
        return {}
    # Exact trapezoid integration of each clipped nonvertical segment.
    keep = (np.diff(x) > 0) & (x[1:] > 0.01) & (x[:-1] < 0.05)
    lo = np.maximum(0.01, x[:-1][keep])
    hi = np.minimum(0.05, x[1:][keep])
    fraction = ((lo + hi) * 0.5 - x[:-1][keep]) / np.diff(x)[keep]

    def mean(scores, weights=None):
        if not len(scores):
            return None
        y = curve(scores, weights)
        rates = y[:-1][keep] + fraction * np.diff(y)[keep]
        return float(np.average(rates, weights=hi - lo))

    peak = np.maximum.reduceat(np.where(local.pos, values, -1), local.b)
    weak = (local.strength <= cut) | local.faint
    owner = local.owner[weak]
    return dict(
        weak=mean(peak[weak], 1.0 / np.bincount(owner)[owner]),
        effort={k: mean(peak[mask]) for k, mask in local.effort.items()},
        motion_rest_high=mean(values[local.motion_rest]),
    )


def fixed_cutoffs(local, q, files):
    """Replay the same integer cutoff across exports, independent of budget selection."""
    values = q.T.ravel()
    peak = np.maximum.reduceat(np.where(local.pos, values, -1), local.b)

    def rates(scores, weights=None):
        # Unavailable (-1) observations remain in the denominator at every cutoff.
        hist = np.bincount(scores + 1, weights=weights, minlength=102)
        if not hist.sum():
            return [None] * 101
        return (np.cumsum(hist[:0:-1])[::-1] / hist.sum()).tolist()

    holds = {}
    for name, effort in local.effort.items():
        long = effort & (local.duration >= 500)
        mask = local.pos.copy()
        mask[local.pos] = np.repeat(long, local.length)
        holds[name] = rates(values[mask], local.dt[mask])

    # Presumed quiet files can have poor contact. Expose concentration without
    # removing high-scoring recordings or using their scores as contact labels.
    rest = local.rest & (local.dt > 0)
    file_ids, groups = np.unique(files[np.flatnonzero(rest) % local.n], return_inverse=True)
    bins = groups * 102 + values[rest] + 1
    hist = np.bincount(bins, weights=local.dt[rest], minlength=102 * len(file_ids))
    times = np.cumsum(hist.reshape(-1, 102)[:, :0:-1], axis=1)[:, ::-1]
    top = []
    for column in times.T:
        if not column.sum():
            top.append(None)
        else:
            i = column.argmax()
            top.append(dict(file=int(file_ids[i]), share=float(column[i] / column.sum())))
    return dict(
        quiet_files=len(file_ids),
        top_quiet=top,
        occupancy=rates(values[rest], local.dt[rest]),
        motion_rest_high=rates(values[local.motion_rest]),
        hits={name: rates(peak[mask]) for name, mask in local.effort.items()},
        coverage=holds,
    )


def table(a, meta, idx, q, selection, reviewed=False):
    local = metrics.Local(a, meta, idx, reviewed=reviewed)
    name = selection["winner"]
    cells, assess = orientation.prepare(local)
    rows = {
        p: local.report(q, row["threshold"], selection["cut"], detail=True)
        for p, row in selection["table"][name].items()
    }
    return dict(
        models={name: rows},
        orientation=assess(q.T.ravel()[cells]),
        fixed=fixed_cutoffs(local, q, meta["file"][idx]),
        matched_quiet=matched_quiet(local, q, selection["cut"]),
        frames=len(idx),
        files=len(np.unique(meta["file"][idx])),
        audit=local.audit,
        frame_sha256=sha256(idx.tobytes()).hexdigest(),
    )


def stress(a, meta, model, t):
    idx = np.flatnonzero(meta["stress"])
    if not len(idx):
        return {}
    v = scores(a["raw"][idx], meta["reset"][idx], meta["counted"][idx], model)
    result = {}
    for i in np.unique(meta["protocol"][idx]):
        q = v[meta["protocol"][idx] == i]
        files = idx[meta["protocol"][idx] == i]
        artifact = a["y"][files] == metrics.ARTIFACT
        held = artifact & (meta["fold"][files] == 0)[:, None]
        result[meta["kinds"][i]] = dict(
            samples=q.size,
            unavailable=int((q < 0).sum()),
            fraction=float((q >= t).mean()),
            reviewed_unseen_artifacts=int(held.sum()),
            artifact_response=metrics.fraction(((q >= t) & held).sum(), held.sum()),
        )
    return result


def change(raw, offset):
    db = decode(raw)
    codes = (
        np.rint(10000 * np.log10(0.999 + 10 ** ((db + offset) / 10.0))).clip(0, 65535).astype("u2")
    )
    good = (raw.max(-1) < 65535) & (db[..., 1:].mean(-1) > -23)
    codes[~good] = raw[~good]
    return codes


def challenge(a, meta, idx, model, bounds, selection):
    """Same historical event labels, synthetic offsets. Never used to choose a model."""
    bench = metrics.Local(a, meta, idx)
    raw = a["raw"][idx]
    reset = meta["reset"][idx]
    counted = meta["counted"][idx]
    n = len(idx)
    starts = np.maximum.accumulate(np.where(reset, np.arange(n), 0))
    end = np.minimum.accumulate(np.where(np.r_[reset[1:], True], np.arange(n), n)[::-1])[::-1]
    phase = ((np.arange(n) - starts) / np.maximum(1, end - starts)).astype("f4")[:, None, None]
    t = selection["table"][selection["winner"]]["3"]["threshold"]
    out = {}
    for key, offset in [
        ("gain", bounds["gain"]),
        ("drift", phase * bounds["drift"]),
        ("shift_up", (phase > 0.5) * bounds["gain"]),
        ("shift_down", (phase > 0.5) * (-bounds["gain"])),
    ]:
        q = scores(change(raw, offset), reset, counted, model)
        r = bench.report(q, t, selection["cut"])
        out[key] = dict(
            weak_macro=r["weak"]["macro"],
            occupancy=r["occupancy"],
            invalid_seconds=r["invalid_seconds"],
        )
    # Bounded engineering stimulus on each held-out quiet source. Remove
    # the artificial elevation, give time to recover, then add it again.
    quiet = np.flatnonzero(meta["quiet"][idx] & reset)
    samples = [raw[j : j + 96] for j in quiet if j + 96 <= n and not reset[j + 1 : j + 96].any()]
    if samples:
        data = np.array(samples)
        profiles = {}
        for active in [False, True]:
            seq = np.tile(data, (1, 6, 1, 1))
            seq[:, 96:384] = change(seq[:, 96:384], bounds["gain"])
            seq[:, 480:] = change(seq[:, 480:], bounds["gain"])
            if active:
                seq[:, :96] = change(data, bounds["gain"])
            replay = seq.reshape(-1, 3, 5)
            q = scores(replay, np.arange(len(replay)) % 576 == 0, True, model).reshape(
                len(data), 576, 3
            )
            profiles["active" if active else "quiet"] = dict(
                sequences=len(data),
                fractions=[float((q[:, j + 32 : j + 96] >= t).mean()) for j in range(0, 576, 96)],
            )
        out["startup"] = profiles
    return out
