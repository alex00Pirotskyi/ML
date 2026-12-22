"""Independent offline proposals and a deterministic, blinded review sample."""

from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .. import lp_activity as lp, activity_labels as old
from . import SCHEMA, FEATURES, TEACHER, SEED
from .encoder import encode, breaks, NAMES
from .inventory import fingerprint

ACTIVE, REST, UNCERTAIN, INVALID, ARTIFACT = 1, 0, -1, -2, -3
CODES = dict(ACTIVE=ACTIVE, REST=REST, ARTIFACT=ARTIFACT, INVALID=INVALID, UNCERTAIN=UNCERTAIN)
FIELDS = dict(
    t=("f8", ()),
    raw=("u2", (3, 5)),
    gap=("?", ()),
    x=("f4", (3, len(NAMES))),
    valid=("u1", (3,)),
    y=("i1", (3,)),
    z=("f4", (3,)),
    rise=("f4", (3,)),
    old=("f4", (3,)),
)


def spans(mask, gap):
    a = np.flatnonzero(mask & (gap | np.r_[True, ~mask[:-1]]))
    b = np.flatnonzero(mask & np.r_[~mask[1:] | gap[1:], True]) + 1
    return zip(a, b)


def propose(raw, t, gap, reviewed=None):
    """Use reviewed quiet intervals only in training records. Fall back to low-volatility windows."""
    db = old.spectral_db(raw)
    band = 10 * np.log10(0.001 + np.expm1(raw[:, :, 1:] * (np.log(10.0) / 10000.0)))
    good = (db > -23) & (raw.max(2) < 65535)
    v7, _, _ = old.intensity_targets(db, good, t)
    y = np.where(good, UNCERTAIN, INVALID).astype("i1")
    rise = np.zeros_like(db, "f4")
    z = np.zeros_like(rise)
    for c in range(3):
        # Select full quiet stretches. Samples adjacent to gaps never vote for the floor.
        ref = np.zeros(len(t), bool)
        runs = list(spans(good[:, c], gap))
        for a, b in runs:
            if b - a < 12:
                continue
            signal = db[a:b, c]
            avg = uniform_filter1d(signal, 9, mode="nearest")
            stable = uniform_filter1d(abs(signal - avg), 9, mode="nearest") < 1.6
            ref[a + 4 : b - 4] = stable[4:-4]
        if reviewed is not None and (reviewed[:, c] & good[:, c]).sum() >= 20:
            ref = reviewed[:, c] & good[:, c]
        elif ref.sum() >= 24:
            center = median_filter(db[:, c], size=7, mode="nearest")
            ref &= center <= np.percentile(center[ref], 35)
        if ref.sum() < 12:
            continue
        rest = band[ref, c]
        floor = np.median(rest, axis=0)
        scale = np.maximum(0.8, 1.4826 * np.median(abs(rest - floor), axis=0))
        local = (band[:, c] - floor) / scale
        power = local.mean(1)
        rise[:, c] = db[:, c] - np.median(db[ref, c])
        z[:, c] = power
        # Compare sustained excursions with local quiet windows of the same length.
        noise = (
            np.concatenate(
                [
                    power[a : b - 2] + power[a + 1 : b - 1] + power[a + 2 : b]
                    for a, b in spans(ref, gap)
                    if b - a >= 3
                ]
                or [np.zeros(1)]
            )
            / 3
        )
        cutoff = max(1.65, float(np.percentile(noise, 99)) + 0.35)
        for a, b in runs:
            q = power[a:b]
            coherent = (local[a:b] > 1.0).sum(1) >= 2
            smooth = median_filter(q, 3, mode="nearest")
            active = coherent & (((smooth > cutoff) & (q > 1.1)) | (q > 3.4))
            quiet = (abs(smooth) < 0.65) & (abs(q) < 1.0) & (np.max(abs(local[a:b]), 1) < 3.0)
            y[a:b, c][quiet] = REST
            y[a:b, c][active] = ACTIVE
    return dict(y=y, z=z, rise=rise, old=v7)


def tasks(rng, r, t, gap, q):
    """Sample without consulting model predictions or errors."""
    y, z, rise = q["y"], q["z"], q["rise"]
    samples = []
    for c in range(3):
        pos = y[:, c] == ACTIVE
        choices = dict(
            random=np.ones(len(t), bool),
            weak=pos & (rise[:, c] < 3.5),
            borderline=(y[:, c] == UNCERTAIN) & (z[:, c] > 1),
            isolated=pos & ((y == ACTIVE).sum(1) == 1),
            clear=pos & (rise[:, c] >= 3.5),
            fade=np.r_[False, pos[:-1] & ~pos[1:]] & ~gap,
            invalid=y[:, c] == INVALID,
            disagreement=pos & (q["old"][:, c] == 0),
        )
        if r["kind"] in ("DRAG_AND_DROP", "WRIST", "ARM", "SWIPE"):
            choices["moving"] = choices["random"]
        if r["kind"] == "CONNECTED" or r["stress"]:
            choices["quality" if r["stress"] else "rest"] = choices["random"]
        for reason, m in choices.items():
            if not m.any():
                continue
            at = int(rng.choice(np.flatnonzero(m)))
            whole = reason in ("rest", "quality")
            samples.append(
                dict(
                    sha=r["sha"],
                    channel=c,
                    reason=reason,
                    fold=r["fold"],
                    start=0.0 if whole else max(0.0, float(t[at] - 1400)),
                    end=float(t[-1]) if whole else min(float(t[-1]), float(t[at] + 1400)),
                )
            )
    return samples


def open_cache(root):
    root = Path(root)
    m = lp.read_json(root / "manifest.json", {})
    if (m.get("schema"), m.get("teacher"), m.get("features")) != (SCHEMA, TEACHER, FEATURES):
        raise ValueError("Build a V8 detection snapshot first. Legacy intensity targets cannot be used.")
    a = {name: np.load(root / (name + ".npy"), mmap_mode="r") for name in FIELDS}
    for name, (dtype, shape) in FIELDS.items():
        if a[name].dtype != np.dtype(dtype) or a[name].shape != (m["frames"], *shape):
            raise ValueError("Incompatible V8 cache array " + name)
    if fingerprint(lp.read_json(root / "queue.json")) != m["queue_id"]:
        raise ValueError("Review queue and snapshot disagree")
    return m, a


def prepare(root, progress=lambda *a: None):
    root = Path(root)
    inv = lp.read_json(root / "inventory.json")
    if (inv.get("schema"), inv.get("teacher"), inv.get("features")) != (SCHEMA, TEACHER, FEATURES):
        raise ValueError("Incompatible inventory")
    records = inv["records"]
    n = sum(r["frames"] for r in records)
    arrays = {
        k: np.lib.format.open_memmap(root / (k + ".npy"), mode="w+", dtype=d, shape=(n, *shape))
        for k, (d, shape) in FIELDS.items()
    }
    offset = 0
    queue = {}
    rng = np.random.default_rng(SEED)
    for i, r in enumerate(records):
        if i % 50 == 0:
            progress("Build local labels and blind review", i, len(records))
        with np.load(root / (r["sha"] + ".npz")) as data:
            t, raw = data["t"], data["raw"]
            gap = breaks(t, data["gap"])
        x, valid = encode(raw, gap)
        q = propose(raw, t, gap)
        if r["stress"]:
            q["y"][q["y"] != INVALID] = UNCERTAIN
        r["offset"] = offset
        for key, value in dict(t=t, raw=raw, gap=gap, x=x, valid=valid, **q).items():
            arrays[key][offset : offset + len(t)] = value
        offset += len(t)
        for task in tasks(rng, r, t, gap, q):
            queue.setdefault((task["reason"], r["fold"]), []).append(task)
    chosen = []
    for (reason, fold), rows in sorted(queue.items()):
        rng.shuffle(rows)
        chosen += rows if reason == "rest" else rows[:8]
    rng.shuffle(chosen)
    for k, row in enumerate(chosen):
        row["id"] = fingerprint([inv["id"], k, row])[:20]
    for a in arrays.values():
        a.flush()
    lp.atomic_json(root / "queue.json", chosen)
    inv.update(queue_id=fingerprint(chosen), queue_size=len(chosen), frames=n)
    lp.atomic_json(root / "manifest.json", inv)
    return inv
