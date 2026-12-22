"""Training-only weak activity evidence. Evaluation retains the V9.2 proposals."""

from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from .labels import ACTIVE, REST, UNCERTAIN
from . import SEED

SOFT = "SOFT_LONG_PRESS"
HOLDS = (SOFT, "MID_LONG_PRESS", "STRONG_LONG_PRESS", "LONG_PRESS")
MOVING = ("ARM", "WRIST", "SWIPE", "DRAG_AND_DROP")
CAPS = {SOFT: 384, **{k: 96 for k in HOLDS[1:]}}
FILE_MASS = {SOFT: 8, **{k: 2 for k in HOLDS[1:]}}


def after_activity(t, gap, labels):
    """Definite REST samples within 160 ms of same-electrode activity."""
    # A gap, invalid or artifact ends the association. Never infer REST from a fade.
    reset = gap[:, None] | (labels < UNCERTAIN)
    last = np.maximum.accumulate(
        np.where((labels == ACTIVE) | reset, np.arange(len(t))[:, None], -1), axis=0
    )
    channel = np.arange(labels.shape[1])
    return (
        (labels == REST)
        & (last >= 0)
        & (labels[last, channel] == ACTIVE)
        & (t[:, None] - t[last] <= 160)
    )


def evidence(raw, t, gap, counted, y, z, usable, manual):
    """Offline, one recording at a time. Never overwrite a human decision."""
    sustained = np.zeros_like(y, bool)
    bridge = np.zeros_like(y, bool)
    segments = np.cumsum(gap)
    for c in range(3):
        ref = y[:, c] == REST
        if ref.sum() < 20:
            continue
        if (ref & manual[:, c]).sum() >= 20:
            ref &= manual[:, c]
        # Use zones 1–4. Require a second elevated band so one noisy bin
        # alone cannot rescue an uncertain sample.
        bands = 10 * np.log10(0.001 + np.expm1(raw[:, c, 1:] * (np.log(10.0) / 10000)))
        center = np.median(bands[ref], axis=0)
        spread = np.maximum(0.8, 1.4826 * np.median(abs(bands[ref] - center), axis=0))
        support = ((bands - center) > 0.5 * spread).sum(axis=1) >= 2
        # With no hardware counter a change on a neighbor is not a new observation.
        fresh = np.ones(len(t), bool)
        if not counted:
            fresh[1:] = (raw[1:, c] != raw[:-1, c]).any(axis=1)
        good = usable[:, c] & fresh & ~manual[:, c] & np.isin(y[:, c], (ACTIVE, UNCERTAIN))
        power = z[:, c]
        # Seven contiguous observations, at least six coherent elevations.
        # This symmetric window is for target construction only.
        if len(t) >= 7:
            ok = minimum_filter1d(good, 7, mode="constant")
            ok[3:-3] &= (t[6:] - t[:-6] >= 60) & (t[6:] - t[:-6] <= 240)
            ok[3:-3] &= segments[6:] == segments[:-6]
            many = uniform_filter1d((support & (power > 0.60)).astype(float), 7) > 0.84
            level = uniform_filter1d(power.clip(0, 1.8), 7)
            sustained[:, c] = ok & many & support & (power > 0.65) & (level >= 0.90)
        # Fill one or two uncertain samples only when both sides still
        # show activity. A definite rest, gap, or trailing dip is never filled.
        active = good & (y[:, c] == ACTIVE)
        dip = good & (y[:, c] == UNCERTAIN) & (power >= 0.45) & support
        for width in (1, 2):
            n = 4 + width
            if len(t) < n:
                continue
            ok = active[: -n + 1] & active[1 : -n + 2] & active[n - 2 : -1] & active[n - 1 :]
            ok &= (t[n - 2 : -1] - t[1 : -n + 2]) <= 75
            ok &= segments[n - 1 :] == segments[: -n + 1]
            for j in range(2, width + 2):
                ok &= dip[j : j + len(ok)]
            for j in range(2, width + 2):
                bridge[j : j + len(ok), c] |= ok
    return sustained, bridge & ~sustained


def prepare(m, a, valid, original):
    """Return training targets and selection masks separately from the scoring labels."""
    target = original.copy().reshape(-1, 3)
    release = np.zeros_like(target, bool)
    recovered = np.zeros_like(release)
    bridges = supported = 0
    mass = []
    soft_file = []
    for r in m["records"]:
        mass.append(FILE_MASS.get(r["kind"], 1))
        soft_file.append(r["kind"] == SOFT)
        if not r["fold"] or r["quiet"] or r["stress"]:
            continue
        sl = slice(r["offset"], r["offset"] + r["frames"])
        y, z = a["y"][sl], a["z"][sl]
        t, gap = a["t"][sl], a["gap"][sl]
        manual = a["manual"][sl] if "manual" in a else np.zeros_like(y, bool)
        sustained, bridge = evidence(
            a["raw"][sl], t, gap, r["clock"] != "changed PSD", y, z, valid[sl].astype(bool), manual
        )
        recovered[sl] = (sustained | bridge) & (y == UNCERTAIN)
        # A bounded persistence contribution to the continuous target.
        # No floor is applied to the model's prediction.
        value = -np.expm1(-0.5 * np.maximum(z, 0))
        target[sl][sustained] = (value + 0.15 * (1 - value) * np.clip((0.85 - value) / 0.35, 0, 1))[
            sustained
        ]
        target[sl][bridge] = value[bridge]
        bridges += int(bridge.sum())
        supported += int(sustained.sum())
        release[sl] = after_activity(t, gap, y) & valid[sl].astype(bool)
    weak = (target > 0) & (a["z"] < 1.85)
    if "faint" in a:
        weak |= a["faint"] & (target > 0)
    return dict(
        target=target.ravel(),
        weak=weak.ravel(),
        release=release.ravel(),
        recovered=recovered.ravel(),
        mass=np.asarray(mass),
        soft_file=np.asarray(soft_file),
        bridges=bridges,
        supported=supported,
    )


def select(m, a, plan):
    """Reserve rows for weak activity and the return to rest. Backfill without replacement."""
    selected = []
    for r in m["records"]:
        if not r["fold"]:
            continue
        start = 3 * r["offset"]
        sl = slice(start, start + 3 * r["frames"])
        eligible = plan["target"][sl] >= 0
        if "manual" in a:
            manual = a["manual"].ravel()[sl]
            selected.append(start + np.flatnonzero(eligible & manual))
            eligible &= ~manual
        cap = CAPS.get(r["kind"], 48)
        if eligible.sum() <= cap:
            selected.append(start + np.flatnonzero(eligible))
            continue
        rng = np.random.default_rng([SEED, int(r["sha"][:16], 16)])
        # Sample the same file identically even if an unrelated file changes.
        used = 0
        for mask, quota in (
            (plan["weak"][sl], cap // 3),
            (plan["release"][sl], cap // 6),
            (plan["target"][sl] == 0, cap // 6),
            (eligible, cap),
        ):
            ids = np.flatnonzero(eligible & mask)
            take = min(len(ids), quota, cap - used)
            picked = rng.choice(ids, take, replace=False)
            selected.append(start + picked)
            eligible[picked] = False
            used += take
    if not selected:
        raise ValueError("No development files")
    return np.sort(np.concatenate(selected))


def audit(m, plan, sample):
    files = np.repeat(np.arange(len(m["records"])), [r["frames"] * 3 for r in m["records"]])
    development = np.array([r["fold"] > 0 for r in m["records"]])[files]
    selected = files[sample]
    soft = plan["soft_file"][selected]
    return dict(
        soft_files=int(len(np.unique(selected[soft]))),
        soft_rows=int(soft.sum()),
        soft_positive_rows=int((soft & (plan["target"][sample] > 0)).sum()),
        search_rows=len(sample),
        weak_rows=int(plan["weak"][sample].sum()),
        recovery_rows=int(plan["release"][sample].sum()),
        recovered_rows=int(plan["recovered"].sum()),
        bridged_rows=plan["bridges"],
        sustained_rows=plan["supported"],
        caps=dict(other=48, **CAPS),
        file_mass=FILE_MASS,
        training_sha256=sha256(plan["target"][development].tobytes()).hexdigest(),
        selection_sha256=sha256(sample.astype("<i8").tobytes()).hexdigest(),
    )


# Stable clip IDs preserve prior human votes. Cache by root and source queue.
@lru_cache(maxsize=4)
def priority_review(root, queue_digest):
    """Blind clips from development files only, generated without predictions."""
    from .. import lp_activity as lp
    from .data import partition, fingerprint

    m = partition(lp.read_json(root / "manifest.json"))
    records = [
        r
        for r in m["records"]
        if r["fold"] and r.get("kind") in (SOFT, *MOVING) and not r["stress"] and not r["quiet"]
    ]
    if not records:
        return []
    t_all, y_all, z_all, gap_all = [
        np.load(root / (k + ".npy"), mmap_mode="r") for k in ("t", "y", "z", "gap")
    ]
    tasks = []
    motion = {}
    for r in records:
        sl = slice(r["offset"], r["offset"] + r["frames"])
        t, y, z, gap = t_all[sl], y_all[sl], z_all[sl], gap_all[sl]
        rng = np.random.default_rng([SEED, int(r["sha"][:16], 16)])
        if r["kind"] == SOFT:
            windows = [
                ("faint activation", (y == ACTIVE) & (z < 1.85)),
                ("borderline elevation", (y == UNCERTAIN) & (z > 0.6) & (z < 1.85)),
                ("return to rest", after_activity(t, gap, y)),
            ]
        else:
            windows = [("moving return to rest", after_activity(t, gap, y))]
        for reason, mask in windows:
            candidates = np.argwhere(mask)
            if not len(candidates):
                continue
            i, c = rng.choice(candidates)
            clip = dict(
                sha=r["sha"],
                channel=int(c),
                fold=r["fold"],
                reason=reason,
                start=max(0.0, float(t[i] - 1400)),
                end=min(float(t[-1]), float(t[i] + 1400)),
                priority=True,
            )
            clip["id"] = fingerprint(["v9.3", clip])[:20]
            if r["kind"] == SOFT:
                tasks.append(clip)
            else:
                motion.setdefault((r["kind"], r["fold"]), []).append(clip)
    for group in motion.values():
        tasks.extend(sorted(group, key=lambda t: t["id"])[:3])
    return sorted(tasks, key=lambda t: t["id"])
