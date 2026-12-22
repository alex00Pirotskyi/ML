"""Blind interval review. The append-only journal is separate from automatic targets."""

from collections import defaultdict
import time

import numpy as np

from .. import lp_activity as lp
from ..activity_labels import spectral_db
from .labels import CODES, UNCERTAIN, REST, propose
from . import SCHEMA


def current(rows):
    # A reviewer can revise their own event. Retain other people's votes.
    return list({(r["sha"], r["channel"], r["event"], r["reviewer"]): r for r in rows}.values())


def validate(row, task, rows, *, schema=SCHEMA):
    if row["id"] != task["id"] or row["label"] not in CODES or row["channel"] not in (0, 1, 2):
        raise ValueError("Choose a clip, channel and label")
    for name in ("reviewer", "event", "reason"):
        row[name] = row[name].strip()
    if not row["reviewer"] or not row["event"] or (row["label"] == "ARTIFACT" and not row["reason"]):
        raise ValueError("Reviewer, event and artifact reason are required")
    lo, start, end, hi = (row[k] for k in ("onset_min", "start", "end", "offset_max"))
    if not task["start"] <= lo <= start < end <= hi <= task["end"]:
        raise ValueError("Use ordered times within this clip (ms)")
    if row["source"] not in ("human", "external") or row["confidence"] not in ("high", "medium", "low"):
        raise ValueError("Missing label provenance")
    return dict(row, sha=task["sha"], schema=schema, revision=len(rows) + 1, saved=time.time())


def apply(m, a, rows, *, schema=SCHEMA, proposal_fn=propose):
    if not rows:
        return a
    by_file = defaultdict(list)
    for r in current(rows):
        if r["schema"] != schema:
            raise ValueError("Mismatched review schema")
        by_file[r["sha"]].append(r)
    y = a["y"].copy()
    manual = np.zeros_like(y, bool)
    conflict = np.zeros_like(manual)
    boundary = np.zeros_like(manual)
    z = a["z"].copy()
    rise = a["rise"].copy()
    for r in m["records"]:
        votes = by_file.get(r["sha"])
        if not votes:
            continue
        j = r["offset"]
        sl = slice(j, j + r["frames"])
        t = a["t"][sl]
        for v in votes:
            c = v["channel"]
            outer = (t >= v["onset_min"]) & (t <= v["offset_max"])
            inside = (t >= v["start"]) & (t <= v["end"])
            label = CODES[v["label"]] if v["confidence"] != "low" else UNCERTAIN
            target = np.where(inside, label, UNCERTAIN)
            if label == CODES["ACTIVE"]:
                boundary[sl, c] |= outer & ~inside
            disagree = manual[sl, c] & outer & (y[sl, c] != target)
            conflict[sl, c] |= disagree
            y[sl, c][outer] = target[outer]
            y[sl, c][conflict[sl, c]] = UNCERTAIN
            manual[sl, c] |= outer
        ref = manual[sl] & (y[sl] == REST)
        if ref.any():
            proposal = proposal_fn(a["raw"][sl], t, a["gap"][sl], ref)
            z[sl] = proposal["z"]
            rise[sl] = proposal["rise"]
            if r["fold"] and not r["stress"] and not r.get("quiet", False):
                y[sl] = np.where(manual[sl], y[sl], proposal["y"])
    return dict(a, y=y, z=z, rise=rise, manual=manual, conflict=conflict, boundary=boundary & ~conflict)


def trace(m, a, task):
    r = next(r for r in m["records"] if r["sha"] == task["sha"])
    j = r["offset"]
    t = a["t"][j : j + r["frames"]]
    left, right = np.searchsorted(t, [task["start"] - 650, task["end"] + 651])
    sl = slice(j + left, j + right)
    x = a["raw"][sl]
    db = spectral_db(x)
    # Display relative to the visible clip median. Do not reveal the teacher's reference.
    return dict(
        **{k: task[k] for k in ("id", "start", "end", "channel")},
        sha=r["sha"],
        t=a["t"][sl].tolist(),
        raw=x.tolist(),
        gap=a["gap"][sl].tolist(),
        relative=(db - np.median(db, axis=0)).round(2).tolist()
    )
