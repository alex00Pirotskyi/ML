"""Run the V10 magnitude/SWIPE audit over development folds only.

This prepares temporary review artifacts. It does not train a student, modify
source CSVs, open fold 4 validation or fold 0 final holdout, or make human
decisions.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import engine as E
from . import magnitude_audit as MA
from . import v10_check as VC


def seed_development_inventory(st):
    """Build the temporary checked inventory from folds 1-3 only."""
    root = E.ROOT / "DATA"
    roadmap = root / "fold_roadmap_files.json"
    client = E.load_roadmap(roadmap, root)
    if client.plan != E.FILE_PLAN or client.n_folds != 5:
        raise RuntimeError("Expected the five-fold gesture-aware recording roadmap")
    contact = E.ContactModel()
    rows = []
    seen = {}
    for rec in client.get_records("DATA_TAP"):
        if rec.fold_id not in E.DEV or rec.category not in E.POS:
            continue
        path = rec.path.resolve()
        df, sha = E.read_df(path)
        info = client.get_file_info(path, "DATA_TAP")
        if info.organized_content_sha256 and sha != info.organized_content_sha256:
            raise RuntimeError("Roadmap content hash mismatch: " + path.name)
        identity = (int(rec.fold_id), str(rec.category))
        if sha in seen:
            if seen[sha] != identity:
                raise RuntimeError("Duplicate crosses development folds or TAP/SWIPE category")
            continue
        seen[sha] = identity
        if E.contact_quality(df, contact) != "checked":
            continue
        rel = str(path.relative_to(root))
        duration = float(df["Timestamp"].iloc[-1] - df["Timestamp"].iloc[0]) / 1000.0
        rows.append((sha, rel, int(rec.fold_id), str(rec.category),
                     E.subtype(rec.category, path.name), "checked", duration,
                     "offline magnitude audit; development folds only"))
        if len(rows) % 50 == 0:
            print("DEVELOPMENT INVENTORY", len(rows), "checked positive recordings", flush=True)
    with st.connect() as c:
        c.executemany(
            "INSERT OR REPLACE INTO rec(sha,path,fold,kind,subtype,quality,duration,detail) VALUES(?,?,?,?,?,?,?,?)",
            rows,
        )
    st.set("scan_complete", True)
    st.set("roadmap", E.digest(roadmap.read_bytes()))
    return len(rows)


def _quantiles(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a):
        return None
    q = np.percentile(a, [25, 50, 75])
    return {"p25": float(q[0]), "median": float(q[1]), "p75": float(q[2])}


def build_report(meta, events, status, inventory_count):
    recordings = meta.get("recordings", [])
    positive_groups = {"v10_clear", "v10_borderline", "swipe_motion_audit"}
    rows = []
    for kind in ("TAP", "SWIPE"):
        for magnitude in (*MA.MAGNITUDES, "unspecified"):
            recs = [r for r in recordings if r["kind"] == kind and r.get("magnitude") == magnitude]
            evs = [e for e in events if e["kind"] == kind and e.get("magnitude") == magnitude]
            accepted = [e for e in evs if e.get("group") in positive_groups]
            swipe_flagged = [e for e in accepted if e.get("group") == "swipe_motion_audit"]
            dom = [e["dominant_rest_score"] for e in accepted if e.get("dominant_rest_score") is not None]
            total = [e["total_rest_score"] for e in accepted if e.get("total_rest_score") is not None]
            fold_files = Counter(int(r["fold"]) for r in recs)
            fold_events = Counter(int(e["fold"]) for e in accepted)
            if not recs and not evs:
                continue
            rows.append({
                "kind": kind,
                "magnitude": magnitude,
                "recordings": len(recs),
                "recording_rows": int(sum(int(r.get("rows", 0)) for r in recs)),
                "candidate_events": len(evs),
                "accepted_tap_events": len(accepted),
                "clear": sum(e.get("group") == "v10_clear" for e in accepted),
                "borderline": sum(e.get("group") == "v10_borderline" for e in accepted),
                "swipe_motion_audit": len(swipe_flagged),
                "swipe_motion_audit_share": len(swipe_flagged) / len(accepted) if accepted else None,
                "dominant_rest_score": _quantiles(dom),
                "total_rest_score": _quantiles(total),
                "recordings_by_fold": dict(sorted(fold_files.items())),
                "accepted_events_by_fold": dict(sorted(fold_events.items())),
            })
    reasons = Counter()
    for e in events:
        if e.get("group") == "swipe_motion_audit":
            reasons.update(str(reason).split(":", 1)[0] for reason in e.get("swipe_audit_reasons", []))
    return {
        "policy": meta.get("policy"),
        "v10_version": meta.get("v10_version"),
        "duration_seconds": float(meta.get("duration_s", 0)),
        "development_recordings": len(recordings),
        "contact_checked_development_recordings": int(inventory_count),
        "candidate_events": len(events),
        "folds_used": [1, 2, 3],
        "final_holdout_fold_0_opened": False,
        "validation_fold_4_opened": False,
        "human_review_performed": False,
        "magnitude_groups": rows,
        "swipe_audit_reason_counts": dict(sorted(reasons.items())),
        "review_status": {
            "swipe_motion_audit_events": int(status.get("swipe_motion_audit_events", 0)),
            "magnitude_mismatch_events": int(status.get("magnitude_mismatch_events", 0)),
        },
        "notes": [
            "Only development folds 1-3 were loaded and labeled; fold 4 validation and fold 0 final holdout were not opened.",
            "STRONG/MID/SOFT are filename metadata, not inferred physical-force labels.",
            "Dominant/total rest scores are baseline-normalized diagnostics, not calibrated force units.",
            "The additional SWIPE profile only prioritizes human review; it never auto-rejects a V10-positive event.",
            "This report is pre-human-review. Training must still wait for the workstation review gate.",
        ],
    }


def markdown(report):
    lines = [
        "# TAP magnitude and SWIPE artifact audit",
        "",
        f"- V10 version: `{report['v10_version']}`",
        f"- Contact-checked development recordings: **{report['contact_checked_development_recordings']}**",
        f"- V10 development recordings processed: **{report['development_recordings']}**",
        f"- Candidate events: **{report['candidate_events']}**",
        "- Folds used: **1, 2, 3**; fold 4 validation and fold 0 final holdout were not opened.",
        "- Human review: **not performed** (this is the pre-review diagnostic).",
        "",
        "| Kind | Expected magnitude | Files | Candidate events | Accepted TAP events | Clear | Borderline | SWIPE audit flags | Median dominant-rest score (P25–P75) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["magnitude_groups"]:
        q = r["dominant_rest_score"]
        score = "—" if q is None else f"{q['median']:.2f} ({q['p25']:.2f}–{q['p75']:.2f})"
        lines.append(
            f"| {r['kind']} | {r['magnitude'].upper()} | {r['recordings']} | {r['candidate_events']} | "
            f"{r['accepted_tap_events']} | {r['clear']} | {r['borderline']} | {r['swipe_motion_audit']} | {score} |"
        )
    lines += ["", "## Additional SWIPE audit reasons", ""]
    if report["swipe_audit_reason_counts"]:
        for reason, count in report["swipe_audit_reason_counts"].items():
            lines.append(f"- {reason}: {count}")
    else:
        lines.append("- No accepted SWIPE candidates triggered the additional audit profile.")
    lines += ["", "## Interpretation", ""]
    lines.extend(f"- {note}" for note in report["notes"])
    lines += ["", f"V10 preparation runtime: **{report['duration_seconds']:.1f} s**.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    st = E.State(args.state)
    inventory_count = seed_development_inventory(st)
    meta = VC.prepare(st)
    events = VC.events(st)
    status = VC.status(st)
    report = build_report(meta, events, status, inventory_count)
    (args.output / "magnitude_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "magnitude_audit.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
