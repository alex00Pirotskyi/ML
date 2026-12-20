"""Read-only diagnostics for a completed binary TAP cycle. No training required."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from . import engine as E, selflearn as M, selflearn_review as H, tap_contacts as C


class ReadOnlyState:
    """Read the current review overlay without running State's setup or migrations."""

    def __init__(self, path):
        self.path = Path(path).resolve()

    def connect(self):
        db = sqlite3.connect((self.path / "events.sqlite3").as_uri()+"?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return closing(db)


def extra_rows(t, original, predicted, locked=False, near_ms=40):
    """Partition V10 false-positive samples by their predicted run.

    The whole run is considered together. Rows in a run that touches a
    V10 TAP are overhangs. A detached run is compared with the nearest
    V10 sample in the same uninterrupted segment. No interpolation.
    """
    t = np.asarray(t, float)
    seed = np.asarray(original) == 1
    above = np.asarray(predicted, bool)
    if t.ndim != 1 or seed.shape != t.shape or above.shape != t.shape or not np.isfinite(t).all():
        raise ValueError("Unaligned or invalid TAP traces")
    extra = above & ~seed
    counts = Counter()
    if locked:
        counts["locked_negative"] = int(extra.sum())
        return counts
    if not extra.any():
        return counts
    dt = np.diff(t)
    breaks = np.flatnonzero((dt < 0) | (dt >= C.GAP_MS))+1
    for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(t)]):
        ref = t[a:b][seed[a:b]]
        for start, end in M.runs(above[a:b]):
            lo, hi = int(a+start), int(a+end)
            n = int(extra[lo:hi+1].sum())
            if not n:
                continue
            if seed[lo:hi+1].any():
                counts["overhang"] += n
            elif len(ref) and np.any((ref >= t[lo]-near_ms) & (ref <= t[hi]+near_ms)):
                counts["detached_near"] += n
            else:
                counts["detached_far"] += n
    return counts


def validation(report):
    """Use recorded fold 4 metrics only. Never reopen holdout recordings."""
    out = {}
    for name in ("v10", "selflearn"):
        metrics = report["validation"][name]
        out[name] = dict(
            row_f1=metrics["rows"]["f1"],
            event_proxy_recall={k: v.get("recall") for k, v in metrics["v10_event_proxy"].items()},
            negative_clicks={k: v["clicks"] for k, v in metrics["negative"].items()},
        )
    return out


def summarize(path, near_ms=40):
    st = ReadOnlyState(path)
    status = M.status(st)
    latest, folder, rows = M.completed_round(st, status["latest"])
    if latest.get("contacts") != C.POLICY:
        raise ValueError("Select the state directory from the binary --tap-only workstation")
    revision, history = H.snapshot(st, latest["run"])
    counts, extra, review = Counter(), Counter(), Counter()
    for row in rows:
        if row["fold"] not in E.DEV:
            continue
        sha = row["sha"]
        with np.load(folder / "labels" / (sha+".npz"), allow_pickle=False) as data:
            original, t, p = data["original"], data["t"], data["ml_prob"]
            if p.shape != original.shape or not np.isfinite(p).all():
                raise ValueError("Invalid stored probability trace")
            predicted = p >= M.S.FIRE
            extra.update(extra_rows(t, original, predicted, row["kind"] in E.NEG, near_ms))
            counts["samples"] += len(t)
            counts["v10_positive"] += int((original == 1).sum())
            counts["model_positive"] += int(predicted.sum())
            counts["extra_vs_v10"] += int((predicted & (original == 0)).sum())
            counts["missed_vs_v10"] += int((~predicted & (original == 1)).sum())
            counts["unknown_at_input"] += int((data["input_state"] < 0).sum())
            counts["ever_flagged"] += int(data["disagreed"].sum())
            counts["unknown_at_save"] += int((data["state"] < 0).sum())
            if row["kind"] not in E.POS:
                continue
            state = M.automatic_labels(folder, row, data)
            meta = C.metadata(data)
            if meta is None:
                raise ValueError("Missing contact proposals")
            view = C.project(state, history.get(sha, []), meta)
            review["excluded_samples"] += int((view.state < 0).sum())
            review["edge_samples"] += int(view.ignored.sum())
            review["pending_contacts"] += len(view.pending)
            for event in view.events:
                if event["source"] != "human":
                    continue
                if event["label"] == 1:
                    review["tap"] += 1
                    review["tap_centers_above_threshold"] += int(predicted[event["left"]:event["right"]+1].any())
                elif event["label"] == 0:
                    review["not_tap"] += 1
                    review["not_tap_above_threshold"] += int(predicted[event["lo"]:event["hi"]+1].any())
                else:
                    review["same_tap" if event["reason"] == "edge" else "unsure"] += 1
    if sum(extra.values()) != counts["extra_vs_v10"]:
        raise ValueError("The disagreement breakdown does not reconcile with the saved traces")
    progress = status.get("progress") or {}
    previous = None
    parent = latest.get("parent_run")
    if parent and re.fullmatch(r"\d{8}-\d{6}-\d+", parent):
        previous_report = folder.parent / parent / "report.json"
        if previous_report.is_file():
            old = json.loads(previous_report.read_text())
            if old["run"] == parent and old.get("v10_signature") == latest.get("v10_signature"):
                previous = dict(cycle=old["cycle"], revision_at_fit=old["selflearn_review_revision"],
                                fold4=validation(old))
    return dict(cycle=latest["cycle"], run=latest["run"],
                newer_job_stage=progress.get("stage") if progress.get("run") != latest["run"] else None,
                threshold=M.S.FIRE, near_ms=near_ms, development=counts,
                extra_samples={k: extra[k] for k in ("overhang","detached_near","detached_far","locked_negative")},
                revision_at_fit=latest["selflearn_review_revision"], current_revision=revision,
                current_review={k: review[k] for k in ("tap","not_tap","same_tap","unsure",
                    "tap_centers_above_threshold","not_tap_above_threshold",
                    "pending_contacts","edge_samples","excluded_samples")},
                fold4=validation(latest), previous_cycle=previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=E.ROOT/"event_workstation"/"tap_v10_state")
    parser.add_argument("--near-ms", type=int, default=40, help="Distance for reporting only")
    args = parser.parse_args()
    if args.near_ms < 0:
        parser.error("--near-ms must be nonnegative")
    try:
        result = summarize(args.state, args.near_ms)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as exc:
        parser.exit(1, f"Could not read the completed TAP cycle. {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
