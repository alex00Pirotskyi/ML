"""V10 CHECK: the deterministic V10 labels, checked by random samples, then the standard
continuous regression trainer. One page, no sessions, no teacher model, no binary labels.

1. Prepare: run the V10 labeler (claude_labeling/unified_tap_labeler_deterministic.py, unchanged)
   on every checked development TAP/SWIPE recording (folds 1-3). Keep its continuous `regression`
   profile and `tap_id`, its report for every pointer press, and the ACC impacts it measures
   outside press cycles.
2. Check: every candidate event is in one group, per category (TAP / SWIPE):
     v10_clear        V10 TAP, every acceptance gate passed by >= 25%        V10 target: TAP profile
     v10_borderline   V10 TAP, some gate passed by less than 25%             V10 target: TAP profile
     press_no_tap     pointer press where V10 accepted no impact            V10 target: 0
     impact_no_press  V10-strength ACC impact outside every press cycle      V10 target: 0
   Each group is shuffled once with a fixed random key and checked page by page (12 events): the
   answered events are always a simple random sample of the group. A group is
     kept      95% sure at most 5% of its V10 targets are wrong: unanswered events keep V10
     left out  95% sure more than 5% are wrong: unanswered events get weight 0 in training
     decided by its estimate after 8 pages, so the work is bounded (8 groups x 8 pages at most).
   NOT TAP / UNSURE count as wrong for a V10 TAP; TAP / UNSURE count as wrong for a V10 zero.
3. Train: V10 targets corrected by the answers (continuous_tap.build: YES = TAP profile at the
   event, NO = zero, UNSURE = weight 0) and with left-out groups at weight 0, through the standard
   continuous regression trainer (feature extraction, RFE, Optuna trials, export).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import engine as E, magnitude_audit as MA

POLICY = "v10-check-magnitude-audit-v2"
ROOT_NAME = "v10_check"
PAGE = 12              # events per check page
TOLERANCE = 0.05       # a group is kept when <= 5% of its V10 targets are wrong
MAX_PAGES = 8          # after 8 pages (96 checks) the estimate decides
MIN_CHECKS = PAGE      # no group is decided on less than one page
CLEAR_MARGIN = 1.25    # every V10 gate passed by at least 25%
WARMUP_MS = 1100.0     # rows the trainer never uses (feature history warm-up)
IMPACT_SPACING_MS = 100.0
IMPACT_GUARD_ROWS = 8  # an impact this close to a press search window belongs to the press
MASK_MS = 60.0         # weight-0 half window around an impact without press when it is left out or UNSURE
WINDOW_MS = 1500.0     # wider human-review context: +/- 1.5 s
DRAWS = 4000

GROUPS = (
    ("v10_clear", "V10 TAP, clear impact", 1),
    ("v10_borderline", "V10 TAP, borderline impact", 1),
    ("swipe_motion_audit", "SWIPE, stricter motion-artifact audit", 1),
    ("press_no_tap", "Press, V10 found no tap", 0),
    ("impact_no_press", "Impact without press", 0),
)
GROUP_NAME = {g: name for g, name, _ in GROUPS}
V10_TARGET = {g: v for g, _, v in GROUPS}

SCHEMA = """
CREATE TABLE IF NOT EXISTS decision(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,
 key TEXT NOT NULL,
 sha TEXT NOT NULL,
 anchor INTEGER NOT NULL,
 lo INTEGER NOT NULL,
 hi INTEGER NOT NULL,
 decision INTEGER NOT NULL CHECK(decision IN(-1,0,1)),
 request TEXT NOT NULL UNIQUE,
 created REAL NOT NULL,
 undone REAL
);
CREATE INDEX IF NOT EXISTS v10_check_decision_key ON decision(key,undone,seq);
"""


def root(st):
    path = st.path / ROOT_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def connect(st):
    c = sqlite3.connect(root(st) / "decisions.sqlite3", timeout=60)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    # Existing workstation states get a non-destructive additive migration.
    columns = {row[1] for row in c.execute("PRAGMA table_info(decision)")}
    if "magnitude_mismatch" not in columns:
        c.execute("ALTER TABLE decision ADD COLUMN magnitude_mismatch INTEGER NOT NULL DEFAULT 0")
        c.commit()
    return c


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _order(key):
    """Fixed uniform random number for an event: the order in which it is checked."""
    return int(hashlib.sha256((POLICY + ":" + key).encode()).hexdigest()[:13], 16) / 16 ** 13


# ------------------------------------------------------------------ prepare (job)
def _v10():
    import sys
    lab = str(E.ROOT / "claude_labeling")
    if lab not in sys.path:
        sys.path.insert(0, lab)
    import unified_tap_labeler_deterministic as V10
    return V10


def margin(ev):
    """Smallest ratio of an accepted V10 event's measurement to its acceptance gate (>= 1)."""
    V10 = _v10()
    pairs = ((ev.get("dominant_rest_ratio"), V10.MINIMUM_DOMINANT_AXIS_REST_RATIO),
             (ev.get("dominant_rest_score"), V10.MINIMUM_DOMINANT_AXIS_REST_SCORE),
             (ev.get("total_rest_ratio"), V10.MINIMUM_TOTAL_POWER_REST_RATIO),
             (ev.get("total_rest_score"), V10.MINIMUM_TOTAL_POWER_REST_SCORE),
             (ev.get("dominance_over_second_axis"), V10.MINIMUM_DOMINANCE_OVER_SECOND_AXIS),
             (ev.get("dominant_score_share"), V10.MINIMUM_DOMINANT_SCORE_SHARE),
             (ev.get("local_prominence_sigma"), V10.MINIMUM_LOCAL_PROMINENCE_SIGMA))
    vals = [v / g for v, g in pairs if v is not None and np.isfinite(v) and g > 0]
    return float(min(vals)) if vals else 1.0


def impacts_outside_presses(t, df, reports):
    """ACC impacts with V10's total-power strength (score >= 5, ratio >= 1.2) outside press cycles."""
    V10 = _v10()
    if "label_total_rest_score" not in df.columns or "label_total_power_rest_ratio" not in df.columns:
        return []
    score = np.nan_to_num(df["label_total_rest_score"].to_numpy(np.float64), nan=0.0)
    ratio = np.nan_to_num(df["label_total_power_rest_ratio"].to_numpy(np.float64), nan=0.0)
    hot = (score >= V10.MINIMUM_TOTAL_POWER_REST_SCORE) & (ratio >= V10.MINIMUM_TOTAL_POWER_REST_RATIO) & (t >= WARMUP_MS)
    for r in reports:
        a = max(0, int(r["search_start"]) - IMPACT_GUARD_ROWS)
        b = min(len(t), int(max(r["search_end"], r["release_index"])) + IMPACT_GUARD_ROWS + 1)
        hot[a:b] = False
    peaks = [k for k in np.flatnonzero(hot)
             if (k == 0 or score[k] >= score[k - 1]) and (k == len(t) - 1 or score[k] > score[k + 1])]
    kept = []
    for k in sorted(peaks, key=lambda k: -score[k]):
        if all(abs(t[k] - t[j]) >= IMPACT_SPACING_MS for j in kept):
            kept.append(int(k))
    return sorted(kept)


def swipe_motion_audit_reasons(ev, magnitude):
    """Stricter SWIPE diagnostics used only to prioritize human review.

    These checks never rewrite V10's accepted target. Soft SWIPEs use a
    deliberately more permissive diagnostic profile so real soft contacts
    are not automatically discarded as motion artifacts.
    """
    profiles = {
        "strong": dict(ratio=1.95, score=9.0, total_ratio=1.40, dominance=1.40,
                       prominence=4.75, width=10, support=3, dominant_rows=0.60),
        "mid": dict(ratio=1.90, score=8.75, total_ratio=1.35, dominance=1.35,
                    prominence=4.50, width=10, support=3, dominant_rows=0.60),
        "soft": dict(ratio=1.80, score=8.25, total_ratio=1.32, dominance=1.28,
                     prominence=4.10, width=12, support=2, dominant_rows=0.50),
        "unspecified": dict(ratio=1.90, score=8.75, total_ratio=1.35, dominance=1.35,
                            prominence=4.50, width=10, support=3, dominant_rows=0.60),
    }
    gate = profiles.get(magnitude, profiles["unspecified"])
    checks = (
        ("dominant_rest_ratio", gate["ratio"], "min"),
        ("dominant_rest_score", gate["score"], "min"),
        ("total_rest_ratio", gate["total_ratio"], "min"),
        ("dominance_over_second_axis", gate["dominance"], "min"),
        ("local_prominence_sigma", gate["prominence"], "min"),
        ("impact_width_samples", gate["width"], "max"),
        ("support_samples", gate["support"], "min"),
        ("dominant_rows_fraction", gate["dominant_rows"], "min"),
    )
    reasons = []
    for field, threshold, mode in checks:
        value = ev.get(field)
        if value is None or not np.isfinite(value):
            reasons.append(field + ":missing")
        elif (mode == "min" and value < threshold) or (mode == "max" and value > threshold):
            reasons.append(f"{field}:{value:.3g}<{threshold:g}" if mode == "min"
                           else f"{field}:{value:.3g}>{threshold:g}")
    return reasons


def recording(df, path, kind):
    """V10 targets, signals for the thumbnails and the candidate events of one recording."""
    V10 = _v10()
    path = Path(path)
    magnitude = MA.expected_magnitude(kind, path.name)
    _, reports, _, out = V10.process_positive_file(path, path.parent.parent, path, 1, strict_motion=kind == "SWIPE")
    if not np.array_equal(df["Timestamp"].to_numpy(), out["Timestamp"].to_numpy()):
        raise RuntimeError("V10 changed row alignment: " + path.name)
    timestamp = df["Timestamp"].to_numpy(np.int64)
    t = (timestamp - timestamp[0]).astype(np.float64)
    seed = out["regression"].to_numpy(np.float32)
    ids = out["tap_id"].to_numpy(np.int64)
    acc_cols = [c for c in df.columns if c.startswith("p_core->acc_psd[0]") and not c.endswith("[0]")]
    emg_cols = [c for c in df.columns if c.startswith("p_core->emg_psd[0]")]
    acc = np.log1p(np.maximum(df[acc_cols].to_numpy(np.float64), 0).sum(1)).astype(np.float32)
    emg = np.log1p(np.maximum(df[emg_cols].to_numpy(np.float64), 0)).mean(1).astype(np.float32)
    pointer = (np.nan_to_num(df["PointerState"].to_numpy(np.float64)) > 0).astype(np.int8) \
        if "PointerState" in df.columns else np.zeros(len(df), np.int8)
    reports = [asdict(r) for r in reports]
    events = []
    for r in reports:
        if r["accepted"]:
            k = int(r["peak_index"])
            if t[k] < WARMUP_MS:
                continue
            m = margin(r)
            audit_reasons = swipe_motion_audit_reasons(r, magnitude) if kind == "SWIPE" else []
            group = "swipe_motion_audit" if audit_reasons else (
                "v10_clear" if m >= CLEAR_MARGIN else "v10_borderline")
            events.append(dict(group=group, anchor=k,
                               lo=int(r["label_start"]), hi=int(r["label_end"]), margin=round(m, 3),
                               magnitude=magnitude,
                               dominant_rest_score=float(r["dominant_rest_score"]),
                               total_rest_score=float(r["total_rest_score"]),
                               swipe_audit_reasons=audit_reasons,
                               reason="accepted" if not audit_reasons else "accepted; stricter SWIPE audit flagged",
                               key=f"tap:{int(round(t[k]))}"))
        else:
            lo = int(r["search_start"]) if r["search_start"] is not None else int(r["press_index"])
            hi = int(min(len(t) - 1, r["search_end"])) if r["search_end"] is not None else \
                min(len(t) - 1, int(r["press_index"]) + 2 * int(V10.EXPECTED_PEAK_OFFSET_FROM_PRESS))
            if r["peak_index"] is not None:
                k = int(r["peak_index"])                      # V10's candidate peak, rejected by a gate
            else:                                             # no candidate: the strongest ACC impact
                k = lo + int(np.argmax(acc[lo:hi + 1])) if hi >= lo else \
                    min(len(t) - 1, int(r["press_index"]) + int(V10.EXPECTED_PEAK_OFFSET_FROM_PRESS))
            if t[k] < WARMUP_MS:
                continue
            events.append(dict(group="press_no_tap", anchor=k, lo=min(lo, k), hi=max(hi, k), margin=None,
                               magnitude=magnitude,
                               dominant_rest_score=r.get("dominant_rest_score"),
                               total_rest_score=r.get("total_rest_score"),
                               swipe_audit_reasons=[],
                               reason=str(r["reason"])[:120],
                               key=f"press:{int(round(t[int(r['press_index'])]))}"))
    for k in impacts_outside_presses(t, out, reports):
        ix = np.flatnonzero(np.abs(t - t[k]) <= MASK_MS)
        events.append(dict(group="impact_no_press", anchor=k, lo=int(ix[0]), hi=int(ix[-1]), margin=None,
                           magnitude=magnitude, dominant_rest_score=None, total_rest_score=None,
                           swipe_audit_reasons=[], reason="no press",
                           key=f"impact:{int(round(t[k]))}"))
    for e in events:
        e["t"] = float(t[e["anchor"]])
    arrays = dict(t=t, timestamp=timestamp, seed=seed, ids=ids, acc=acc, emg=emg, pointer=pointer)
    return arrays, events


def prepare(st):
    """Job: V10 targets and candidate events for every checked development TAP/SWIPE recording."""
    from . import selflearn as M
    rows = [r for r in M._records(st) if r["fold"] in E.DEV and r["kind"] in E.POS]
    if not rows:
        raise RuntimeError("No checked development TAP/SWIPE recordings")
    folder = root(st) / "rec"
    folder.mkdir(exist_ok=True)
    V10 = _v10()
    events, records = [], []
    started = time.time()
    for i, row in enumerate(rows, 1):
        path = E.data_path(row["path"])
        df, _ = E.read_df(path, row["sha"])
        arrays, found = recording(df, path, row["kind"])
        tmp = folder / (row["sha"] + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(folder / (row["sha"] + ".npz"))
        for e in found:
            key = row["sha"] + ":" + e["key"]
            e.update(key=key, order=_order(key), sha=row["sha"], kind=row["kind"], subtype=row.get("subtype", ""),
                     magnitude=MA.expected_magnitude(row["kind"], Path(row["path"]).name),
                     path=row["path"], rows=len(arrays["t"]), fold=row["fold"])
            events.append(e)
        records.append(dict(sha=row["sha"], path=row["path"], fold=row["fold"], kind=row["kind"],
                            subtype=row.get("subtype", ""),
                            magnitude=MA.expected_magnitude(row["kind"], Path(row["path"]).name),
                            rows=len(arrays["t"])))
        if i % 25 == 0 or i == len(rows):
            E.atomic_json(root(st) / "progress.json", dict(status="running", stage="v10", current=i,
                                                          total=len(rows), file=row["path"]))
    counts = Counter((e["kind"], e["group"]) for e in events)
    meta = dict(policy=POLICY, v10_version=V10.SCRIPT_VERSION, created=time.time(), duration_s=time.time() - started,
                recordings=records, events=len(events),
                groups={f"{k}:{g}": n for (k, g), n in sorted(counts.items())})
    E.atomic_json(root(st) / "events.json", dict(policy=POLICY, events=events))
    E.atomic_json(root(st) / "meta.json", meta)
    E.atomic_json(root(st) / "progress.json", dict(status="complete", stage="complete", current=len(rows),
                                                  total=len(rows)))
    print("V10 CHECK PREPARED", json.dumps(meta["groups"]), flush=True)
    return meta


_EVENTS = {}


def events(st):
    path = root(st) / "events.json"
    try:
        stamp = path.stat()
        stamp = (stamp.st_mtime_ns, stamp.st_size)
    except FileNotFoundError:
        raise RuntimeError("Prepare the V10 labels first") from None
    hit = _EVENTS.get(str(path))
    if hit and hit[0] == stamp:
        return hit[1]
    data = read_json(path)
    if not data or data.get("policy") != POLICY:
        raise RuntimeError("Prepare the V10 labels first")
    _EVENTS[str(path)] = (stamp, data["events"])
    return data["events"]


def arrays(st, sha):
    with np.load(root(st) / "rec" / (sha + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ decisions
def answers(st):
    """Latest active TAP / NOT TAP / UNSURE decision per event key."""
    with connect(st) as c:
        rows = c.execute("SELECT key,decision FROM decision WHERE undone IS NULL ORDER BY seq").fetchall()
    return {r["key"]: int(r["decision"]) for r in rows}


def mismatch_answers(st):
    """Human-confirmed strength-label mismatches, separate from TAP truth."""
    with connect(st) as c:
        rows = c.execute("SELECT key,magnitude_mismatch FROM decision WHERE undone IS NULL ORDER BY seq").fetchall()
    return {r["key"]: bool(r["magnitude_mismatch"]) for r in rows}


def save(st, items):
    """Save a page of answers: [{key, decision (1 TAP / 0 NOT TAP / -1 UNSURE), request}]."""
    if not isinstance(items, list) or not 1 <= len(items) <= 24:
        raise ValueError("Send 1-24 answers")
    by_key = {e["key"]: e for e in events(st)}
    now = time.time()
    with connect(st) as c:
        c.execute("BEGIN IMMEDIATE")
        for it in items:
            e = by_key.get(it.get("key"))
            if e is None:
                raise ValueError("Unknown event: " + str(it.get("key")))
            d = it.get("decision")
            if isinstance(d, bool) or d not in (-1, 0, 1):
                raise ValueError("Decision must be 1 (TAP), 0 (NOT TAP) or -1 (UNSURE)")
            mismatch = it.get("magnitude_mismatch", False)
            if not isinstance(mismatch, bool):
                raise ValueError("Magnitude mismatch must be true or false")
            if mismatch and (d != 1 or e.get("magnitude") not in MA.MAGNITUDES or
                             V10_TARGET.get(e.get("group"), 0) != 1):
                raise ValueError("A magnitude mismatch requires a confirmed TAP in a STRONG/MID/SOFT recording")
            request = str(it.get("request") or "")
            if not 8 <= len(request) <= 128:
                raise ValueError("Invalid request ID")
            old = c.execute("SELECT key,decision,magnitude_mismatch FROM decision WHERE request=?", (request,)).fetchone()
            if old:
                if (old["key"] != e["key"] or int(old["decision"]) != d or
                        bool(old["magnitude_mismatch"]) != mismatch):
                    raise ValueError("Request ID was already used")
                continue
            c.execute("UPDATE decision SET undone=? WHERE key=? AND undone IS NULL", (now, e["key"]))
            c.execute("INSERT INTO decision(key,sha,anchor,lo,hi,decision,request,created,magnitude_mismatch) VALUES(?,?,?,?,?,?,?,?,?)",
                      (e["key"], e["sha"], int(e["anchor"]), int(e["lo"]), int(e["hi"]), d, request, now,
                       int(mismatch)))
    return dict(saved=len(items))


def undo(st):
    """Undo the last saved page (every answer saved together). Its events become unanswered and
    come back first in their group."""
    with connect(st) as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT created FROM decision WHERE undone IS NULL ORDER BY seq DESC LIMIT 1").fetchone()
        if row is None:
            return dict(undone=False, count=0)
        keys = [r["key"] for r in c.execute("SELECT key FROM decision WHERE undone IS NULL AND created=? ORDER BY seq",
                                            (row["created"],))]
        c.execute("UPDATE decision SET undone=? WHERE undone IS NULL AND created=?", (time.time(), row["created"]))
    first = next((e for e in events(st) if e["key"] == keys[0]), None)
    return dict(undone=True, count=len(keys), keys=keys,
                kind=first and first["kind"], group=first and first["group"])


# ------------------------------------------------------------------ estimates
def _beta(q, k, e):
    from scipy.stats import beta
    return float(beta.ppf(q, e + 0.5, k - e + 0.5))


def _verdict(k, wrong, unchecked):
    if unchecked == 0:
        return "done"
    if k < MIN_CHECKS:
        return "checking"
    if _beta(0.95, k, wrong) <= TOLERANCE:
        return "kept"
    if _beta(0.05, k, wrong) > TOLERANCE:
        return "left out"
    if k >= MAX_PAGES * PAGE:
        return "kept" if wrong / k <= TOLERANCE else "left out"
    return "checking"


def summarize(evs, ans, kinds=("TAP", "SWIPE"), mismatches=None):
    groups = []
    by_subtype = defaultdict(Counter)
    mismatches = mismatches or {}
    rng = np.random.default_rng(20261216)
    for kind in kinds:
        for g, name, v10 in GROUPS:
            ev = sorted((e for e in evs if e["kind"] == kind and e["group"] == g), key=lambda e: e["order"])
            if not ev:
                continue
            decided = [ans.get(e["key"]) for e in ev]
            k = 0
            while k < len(ev) and decided[k] is not None:
                k += 1
            sample = decided[:k]
            yes = sum(d == 1 for d in sample); no = sum(d == 0 for d in sample); unsure = sum(d == -1 for d in sample)
            wrong = (no if v10 == 1 else yes) + unsure
            for e, d in zip(ev[:k], sample):
                c = by_subtype[(kind, e.get("subtype", ""))]
                c["checked"] += 1; c["wrong"] += int((d != 1) if v10 == 1 else (d != 0))
            answered = sum(d is not None for d in decided)
            unchecked = len(ev) - answered
            mismatch_count = sum(bool(mismatches.get(e["key"], False)) for e in ev[:k])
            item = dict(kind=kind, group=g, name=name, v10_target="TAP" if v10 else "0", events=len(ev), checked=k,
                        answered=answered, unchecked=unchecked, yes=yes, no=no, unsure=unsure, wrong=wrong,
                        magnitude_mismatches=mismatch_count,
                        wrong_rate=wrong / k if k else None,
                        wrong_lower=_beta(0.05, k, wrong) if k else 0.0,
                        wrong_upper=_beta(0.95, k, wrong) if k else 1.0,
                        status=_verdict(k, wrong, unchecked),
                        next_keys=[e["key"] for e, d in zip(ev, decided) if d is None][:PAGE])
            item["_draw"] = rng.beta(wrong + 0.5, k - wrong + 0.5, DRAWS) if k else rng.uniform(0, 1, DRAWS)
            groups.append(item)
    kept = [g for g in groups if g["status"] != "left out"]
    wrong_draws = sum((g["unchecked"] * g["_draw"] for g in kept), np.zeros(DRAWS))
    for g in groups:
        g.pop("_draw")
    verified = all(g["status"] in ("kept", "left out", "done") for g in groups)
    ready = all(g["checked"] >= MIN_CHECKS or g["status"] == "done" for g in groups)
    trusted = sum(g["unchecked"] for g in kept) + sum(g["answered"] for g in groups)
    open_groups = [g for g in groups if g["status"] == "checking" and g["next_keys"]]
    nxt = None
    if open_groups:
        fresh = [g for g in open_groups if g["checked"] < MIN_CHECKS]
        g = max(fresh, key=lambda g: g["unchecked"]) if fresh else \
            max(open_groups, key=lambda g: g["unchecked"] * (g["wrong_upper"] - g["wrong_lower"]))
        nxt = dict(kind=g["kind"], group=g["group"])
    magnitude_audit = []
    positive_groups = {g for g, _, target in GROUPS if target == 1}
    for kind in kinds:
        for level in MA.MAGNITUDES:
            subset = [e for e in evs if e["kind"] == kind and e.get("magnitude") == level
                      and e.get("group") in positive_groups]
            if not subset:
                continue
            checked_rows = [e for e in subset if e["key"] in ans]
            confirmed = sum(ans[e["key"]] == 1 for e in checked_rows)
            flagged = sum(bool(mismatches.get(e["key"], False)) for e in checked_rows)
            scores = [float(e["dominant_rest_score"]) for e in subset
                      if e.get("dominant_rest_score") is not None and np.isfinite(e["dominant_rest_score"])]
            magnitude_audit.append(dict(
                kind=kind, magnitude=level, events=len(subset), checked=len(checked_rows),
                confirmed_taps=confirmed, mismatches=flagged,
                mismatch_rate=flagged / confirmed if confirmed else None,
                median_dominant_rest_score=float(np.median(scores)) if scores else None,
            ))
    return dict(policy=POLICY, groups=groups, verified=bool(verified), estimate_ready=bool(ready),
                checks_done=int(sum(g["answered"] for g in groups)),
                pages_left=int(sum(max(1, MAX_PAGES - g["checked"] // PAGE) for g in groups if g["status"] == "checking")),
                trusted_events=int(trusted), events=len(evs),
                left_out_events=int(sum(g["unchecked"] for g in groups if g["status"] == "left out")),
                wrong_expected=float(np.mean(wrong_draws)), wrong_upper=float(np.quantile(wrong_draws, 0.95)),
                magnitude_audit=magnitude_audit,
                magnitude_mismatch_events=int(sum(row["mismatches"] for row in magnitude_audit)),
                swipe_motion_audit_events=int(sum(e["kind"] == "SWIPE" and e.get("group") == "swipe_motion_audit" for e in evs)),
                subtypes=[dict(kind=k, subtype=s, checked=int(c["checked"]), wrong=int(c["wrong"]))
                          for (k, s), c in sorted(by_subtype.items())],
                tolerance=TOLERANCE, max_pages=MAX_PAGES, next_group=nxt)


def status(st):
    meta = read_json(root(st) / "meta.json")
    progress = read_json(root(st) / "progress.json", {})
    if not meta or meta.get("policy") != POLICY:
        return dict(prepared=False, progress=progress)
    out = summarize(events(st), answers(st), mismatches=mismatch_answers(st))
    for g in out["groups"]:
        g.pop("next_keys")
    out.update(prepared=True, progress=progress, v10_version=meta.get("v10_version"),
               recordings=len(meta.get("recordings", [])))
    return out


def page(st, mode="verify", kind=None, group=None, size=PAGE):
    evs = events(st)
    s = summarize(evs, answers(st), mismatches=mismatch_answers(st))
    pick = dict(kind=kind, group=group) if group else s["next_group"]
    if not pick:
        return dict(items=[], group=None, verified=s["verified"])
    target = next((g for g in s["groups"] if g["kind"] == pick["kind"] and g["group"] == pick["group"]), None)
    if target is None:
        raise ValueError("Unknown check group")
    by_key = {e["key"]: e for e in evs}
    mismatch = mismatch_answers(st)
    items = [_item(st, by_key[k]) for k in target["next_keys"][:max(1, min(int(size), 24))]]
    for item in items:
        item["magnitude_mismatch"] = bool(mismatch.get(item["key"], False))
    return dict(items=items, kind=pick["kind"], group=pick["group"], name=GROUP_NAME[pick["group"]],
                verified=s["verified"])


def _item(st, e):
    a = arrays(st, e["sha"])
    t = a["t"]
    m = np.flatnonzero(np.abs(t - e["t"]) <= WINDOW_MS)
    return dict(key=e["key"], kind=e["kind"], subtype=e["subtype"], recording=Path(e["path"]).name,
                magnitude=e.get("magnitude", "unspecified"),
                positive_candidate=bool(V10_TARGET.get(e.get("group"), 0)),
                impact_dominant_score=e.get("dominant_rest_score"),
                swipe_audit_reasons=e.get("swipe_audit_reasons", []),
                t_anchor=round(e["t"], 1), t=np.round(t[m] - e["t"], 1).tolist(),
                acc=np.round(a["acc"][m], 3).tolist(), emg=np.round(a["emg"][m], 3).tolist(),
                pointer=a["pointer"][m].astype(int).tolist())


# ------------------------------------------------------------------ training input
def training_annotations(st):
    """Per recording: the answers and the left-out masks as continuous_tap.build reviews.

    YES / NO are anchored at the event peak. UNSURE and left-out events get weight 0 over their
    region: the V10 label span, the press search window, or +-MASK_MS around an impact (never over
    another V10 event). Kept groups and unanswered V10 events stay exactly as V10 made them."""
    evs = events(st)
    ans = answers(st)
    mismatches = mismatch_answers(st)
    s = summarize(evs, ans, mismatches=mismatches)
    out_groups = {(g["kind"], g["group"]) for g in s["groups"] if g["status"] == "left out"}
    by_sha = defaultdict(list)
    seq = 0
    ids_of = {}
    for e in evs:
        d = ans.get(e["key"])
        magnitude_mismatch = bool(mismatches.get(e["key"], False))
        left = d is None and (e["kind"], e["group"]) in out_groups
        if d is None and not left:
            continue
        seq += 1
        k = int(e["anchor"])
        lo, hi = k, k
        if d == -1 or left:
            lo, hi = int(e["lo"]), int(e["hi"])
            if V10_TARGET[e["group"]] == 0:            # do not mask a neighbouring V10 event
                if e["sha"] not in ids_of:
                    ids_of[e["sha"]] = arrays(st, e["sha"])["ids"]
                ids = ids_of[e["sha"]]
                if left and ids[k] > 0:                # inside another V10 TAP: nothing to leave out
                    seq -= 1
                    continue
                a = b = k
                while a > lo and ids[a - 1] == 0:
                    a -= 1
                while b < hi and ids[b + 1] == 0:
                    b += 1
                lo, hi = a, b
        by_sha[e["sha"]].append(dict(seq=seq, sha=e["sha"], lo=lo, hi=hi, decision=-1 if left else int(d),
                                     reason="LEFT_OUT" if left else {1: "TAP", 0: "OTHER", -1: "UNCERTAIN"}[int(d)],
                                     positive=[k, k] if d == 1 else [], source="human" if not left else "left_out",
                                     magnitude_mismatch=bool(magnitude_mismatch and not left)))
    summary = {k: s[k] for k in ("verified", "checks_done", "trusted_events", "left_out_events", "wrong_expected",
                                 "wrong_upper", "tolerance", "max_pages")}
    summary.update(policy=POLICY, groups=[{k: g[k] for k in ("kind", "group", "events", "checked", "wrong", "status")}
                                          for g in s["groups"]],
                   human_yes=sum(d == 1 for d in ans.values()), human_no=sum(d == 0 for d in ans.values()),
                   human_unsure=sum(d == -1 for d in ans.values()),
                   magnitude_mismatch_events=int(sum(bool(mismatches.get(e["key"], False)) for e in evs)))
    return dict(by_sha), summary


def kinds(st):
    """Effective category and subtype of every prepared recording (TapOnMotion counts as SWIPE)."""
    meta = read_json(root(st) / "meta.json") or {}
    return {r["sha"]: r for r in meta.get("recordings", [])}


def impact_score(df):
    """A teacher-free score for picking hard-negative rows in locked negative recordings: the ACC
    impact envelope, scaled to 0..1 per recording."""
    cols = [c for c in df.columns if c.startswith("p_core->acc_psd[0]") and not c.endswith("[0]")]
    e = np.log1p(np.maximum(df[cols].to_numpy(np.float64), 0).sum(1))
    lo, hi = np.percentile(e, 5), float(np.max(e))
    return np.clip((e - lo) / max(hi - lo, 1e-9), 0, 1)
