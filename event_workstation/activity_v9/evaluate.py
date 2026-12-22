"""Evaluate frozen development decisions on the same held-out spectra."""

from hashlib import sha256
import numpy as np
from .. import lp_activity as lp
from ..activity_v8.oracle import decode
from . import metrics, train, encoder


def scores(raw, reset, counted, model):
    x, v = encoder.encode(raw, reset, counted)
    return metrics.quantize(np.where(v, train.predict(model, x.reshape(-1, 32)).reshape(v.shape), -1.0))


def stress(a, meta, model, t):
    idx = np.flatnonzero(meta["fold"] < 0)
    if not len(idx):
        return {}
    v = scores(a["raw"][idx], meta["reset"][idx], meta["counted"][idx], model)
    result = {}
    for i in np.unique(meta["protocol"][idx]):
        q = v[meta["protocol"][idx] == i]
        files = idx[meta["protocol"][idx] == i]
        artifact = a["y"][files] == metrics.ARTIFACT
        held = (
            artifact
            & ~np.isin(meta["person"][files], np.unique(meta["person"][meta["fold"] > 0]))[:, None]
        )
        result[meta["kinds"][i]] = dict(
            samples=q.size,
            unavailable=int((q < 0).sum()),
            fraction=float((q >= t).mean()),
            reviewed_unseen_artifacts=int(held.sum()),
            artifact_response=metrics.fraction(((q >= t) & held).sum(), held.sum()),
        )
    return result


def table(a, meta, cv, key, selection, reviewed=False):
    with np.load(cv / (key + ".npz")) as data:
        idx = data["idx"]
        local = metrics.Local(a, meta, idx, reviewed=reviewed)
        out = {}
        for name, rows in selection["table"].items():
            q = metrics.quantize(data[name])
            out[name] = {
                p: local.report(
                    q, row["threshold"], selection["cut"], detail=name == selection["winner"]
                )
                for p, row in rows.items()
            }
        return dict(
            models=out,
            frames=len(idx),
            people=len(set(meta["person"][idx].tolist())),
            audit=local.audit,
            frame_sha256=sha256(idx.tobytes()).hexdigest(),
        )


def change(raw, offset):
    db = decode(raw)
    codes = np.rint(10000 * np.log10(0.999 + 10 ** ((db + offset) / 10.0))).clip(0, 65535).astype("u2")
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
            weak_macro=r["weak"]["macro"], occupancy=r["occupancy"], invalid_seconds=r["invalid_seconds"]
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
            q = scores(replay, np.arange(len(replay)) % 576 == 0, True, model).reshape(len(data), 576, 3)
            profiles["active" if active else "quiet"] = dict(
                sequences=len(data),
                fractions=[float((q[:, j + 32 : j + 96] >= t).mean()) for j in range(0, 576, 96)],
            )
        out["startup"] = profiles
    return out
