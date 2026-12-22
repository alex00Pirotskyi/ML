"""Offline local teacher, immutable evaluation clips and versioned review overrides."""

from pathlib import Path
from ..activity_v8 import review
import numpy as np
from scipy.ndimage import uniform_filter1d
from ..activity_v8 import labels as base
from ..activity_v8.labels import ACTIVE, REST, UNCERTAIN, INVALID, ARTIFACT, spans, CODES
from ..activity_v8.inventory import fingerprint
from ..activity_v8.encoder import breaks
from .. import lp_activity as lp
from . import SCHEMA, FEATURES, TEACHER, SEED, data as sources

FIELDS = {name: spec for name, spec in base.FIELDS.items() if name not in ("x", "valid")}
VERSION = (SCHEMA, TEACHER, FEATURES)


def propose(raw, t, gap, reviewed=None):
    # Use local quiet medians and MADs. This offline reference may see future observations.
    result = base.propose(raw, t, gap, reviewed)
    y = result["y"]
    z = result["z"]
    for c in range(3):
        rest = y[:, c] == REST
        if reviewed is not None and reviewed[:, c].sum() >= 20:
            rest = reviewed[:, c]
        # A coherent faint elevation sustained for five frames can be credible
        # even if no single observation passes the short excursion criterion.
        windows = [
            np.convolve(z[j:k, c], np.ones(5) / 5, "valid") for j, k in spans(rest, gap) if k - j >= 5
        ]
        if not windows:
            continue
        threshold = max(1.05, float(np.percentile(np.concatenate(windows), 99.5)) + 0.35)
        for j, k in spans(y[:, c] != INVALID, gap):
            if k - j < 5:
                continue
            v = z[j:k, c]
            stable = uniform_filter1d(v, 5, mode="nearest") > threshold
            nearby = uniform_filter1d((v > 0.70).astype(float), 5, mode="nearest") > 0.79
            mask = stable & nearby & (v > 0.8) & (y[j:k, c] == UNCERTAIN)
            mask[:2] = False
            mask[-2:] = False
            y[j:k, c][mask] = ACTIVE
    return result


def check(m):
    if tuple(m.get(k) for k in ("schema", "teacher", "features")) != VERSION:
        raise ValueError("Incompatible labels. Build a V9 snapshot.")


def load(folder):
    folder = Path(folder)
    m = lp.read_json(folder / "manifest.json", {})
    check(m)
    if fingerprint(lp.read_json(folder / "queue.json")) != m["queue_id"]:
        raise ValueError("Review queue changed")
    a = {k: np.load(folder / (k + ".npy"), mmap_mode="r") for k in FIELDS}
    for k, (dtype, dims) in FIELDS.items():
        if a[k].shape != (m["frames"], *dims) or a[k].dtype != np.dtype(dtype):
            raise ValueError("Incompatible V9 array " + k)
    return sources.partition(m), a


def prepare(folder, progress=print):
    m = lp.read_json(folder / "inventory.json", {})
    check(m)
    m = sources.partition(m)
    records = m["records"]
    n = sum(r["frames"] for r in records)
    a = {
        name: np.lib.format.open_memmap(folder / (name + ".npy"), mode="w+", dtype=d, shape=(n, *dims))
        for name, (d, dims) in FIELDS.items()
    }
    rng = np.random.default_rng(SEED)
    bank = {}
    j = 0
    for i, r in enumerate(records):
        if i % 100 == 0:
            progress("Propose local intervals", i, len(records))
        with np.load(folder / (r["sha"] + ".npz")) as data:
            t = data["t"]
            raw = data["raw"]
            gap = breaks(t, data["gap"])
        q = propose(raw, t, gap)
        y = q["y"]
        if r["stress"] or r["quiet"]:
            y[y != INVALID] = UNCERTAIN
        r["offset"] = j
        for name, v in dict(t=t, raw=raw, gap=gap, **q).items():
            a[name][j : j + len(t)] = v
        j += len(t)
        for task in base.tasks(rng, r, t, gap, q):
            reason = task["reason"]
            if r["quiet"] and reason != "rest":
                continue
            if r["stress"] and reason != "quality":
                continue
            bank.setdefault((reason, r["fold"]), []).append(task)
        for c in range(3):
            for b, e in spans((y[:, c] == ACTIVE) & (q["rise"][:, c] < 3.5), gap):
                if e - b < 8:
                    continue
                task = dict(
                    sha=r["sha"],
                    channel=c,
                    fold=r["fold"],
                    reason="faint sustained",
                    start=max(0.0, float(t[b] - 500)),
                    end=min(float(t[-1]), float(t[e - 1] + 550)),
                )
                bank.setdefault(("faint sustained", r["fold"]), []).append(task)
                break
    chosen = []
    for (reason, _), group in sorted(bank.items()):
        rng.shuffle(group)
        quota = 16 if reason in ("weak", "disagreement", "isolated", "faint sustained") else 6
        chosen.extend(group if reason == "rest" else group[:quota])
    rng.shuffle(chosen)
    for k, r in enumerate(chosen):
        r["id"] = fingerprint([m["id"], k, r])[:20]
    for arr in a.values():
        arr.flush()
    m.update(frames=n, queue_id=fingerprint(chosen), queue_size=len(chosen))
    lp.atomic_json(folder / "queue.json", chosen)
    lp.atomic_json(folder / "manifest.json", m)
    return m


def adjudicate(m, a, rows):
    if not rows:
        return a
    a = review.apply(m, a, rows, schema=SCHEMA, proposal_fn=propose)
    records = {r["sha"]: r for r in m["records"]}
    faint = np.zeros_like(a["manual"])
    for row in review.current(rows):
        if not (row.get("faint") and row["label"] == "ACTIVE"):
            continue
        r = records[row["sha"]]
        i = r["offset"]
        sl = slice(i, i + r["frames"])
        t = a["t"][sl]
        faint[sl, row["channel"]] |= (t >= row["start"]) & (t <= row["end"])
    return dict(a, faint=faint & (a["y"] == ACTIVE))
