"""Smart label check for TAP SCORE V2.

The operator cannot look at every automatic label, so this module checks them the
way a quality inspector checks a production lot: by random samples per group.

1. Every candidate event in the development TAP/SWIPE recordings is put in one group:
   its category (TAP or SWIPE) x what the labels say about it
     auto_agree      V10 event, cross-fitted teacher support >= 0.85
     auto_unsure     V10 event, support 0.50-0.85
     auto_disagree   V10 event, support < 0.50
     missed_strong   no V10 event, teacher peak >= 0.85   (masked until reviewed)
     missed_weak     no V10 event, teacher peak 0.50-0.85 (masked until reviewed)
2. Each group is shuffled once with a fixed random key. A check page shows the next
   unanswered events of one group in that order, so the answered events of a group are
   always a simple random sample of it.
3. Each auto_* group is checked page by page until it is decided (95% Jeffreys bounds on
   the share of its automatic TAP labels that a human does not confirm):
     kept      upper bound <= TOLERANCE (5%)
     left out  lower bound >  TOLERANCE: at training time its unanswered events become
               UNCERTAIN (no loss). Nothing is ever promoted to TAP without a human YES.
     after MAX_PAGES pages the estimate decides, so no group takes more than 96 checks.
   The labels are verified when every auto_* group is decided. The page also reports the
   expected number of wrong TAP labels left in training, with a 95% upper bound.

The next page comes from the undecided group with the most unchecked events times the
width of its uncertainty, so big unclear groups are settled first.

The groups of a review session are fixed by the score run current at its first check:
regenerated scores move events between groups, and a sample only describes the group it
was drawn from. Answers are still saved against the latest scores, like any V2 review.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import engine as E, tap_score_v2 as V2, continuous_tap as CT

POLICY = "smart-check-v1"
AGREE = 0.85        # teacher support where V10 and the teacher agree (the firmware fires at 17/20)
MODEL_MIN = 0.50    # teacher-only peaks from here on are candidates (they are masked in training)
PAGE = 12           # events per check page
TOLERANCE = 0.05    # a group is kept when <= 5% of its automatic TAP labels are wrong
MAX_PAGES = 8       # per group: after 8 pages (96 checks) the estimate decides, so the work is bounded
MIN_CHECKS = PAGE   # no group is decided on less than one page
MATCH_MS = 20.0     # a review belongs to an event when it is this close to the event anchor
WINDOW_MS = 600.0   # thumbnail half width
DRAWS = 4000        # Monte Carlo draws for the 95% bound

GROUPS = (
    ("auto_agree", "Auto TAP, model agrees", True),
    ("auto_unsure", "Auto TAP, model unsure", True),
    ("auto_disagree", "Auto TAP, model disagrees", True),
    ("missed_strong", "Possible missed TAP, model sure", False),
    ("missed_weak", "Possible missed TAP, model unsure", False),
)
GROUP_NAME = {k: name for k, name, _ in GROUPS}


# ------------------------------------------------------------------ candidate events
def _order(key):
    """Fixed uniform random number for an event: the order in which it is checked."""
    return int(hashlib.sha256((POLICY + ":" + key).encode()).hexdigest()[:13], 16) / 16 ** 13


def _group(v10, support):
    if v10:
        return "auto_agree" if support >= AGREE else "auto_unsure" if support >= MODEL_MIN else "auto_disagree"
    return "missed_strong" if support >= AGREE else "missed_weak"


def recording_events(t, seed, ids, score):
    """Candidate events of one recording, from the arrays of a V2 score file.

    V10 events keep their exact V10 identity (anchor = V10 peak, support = teacher maximum
    within two rows, as in continuous_tap.build). Teacher-only events are the local score
    maxima >= MODEL_MIN that continuous_tap.build masks because no V10 event is near.
    """
    t = np.asarray(t, np.float64); seed = np.asarray(seed, np.float32)
    ids = np.asarray(ids, np.int64); score = np.asarray(score, np.float32)
    n = len(t); out = []
    spans = CT.event_spans(ids)
    for a, b in spans:
        k = a + int(np.argmax(seed[a:b]))
        if t[k] < CT.WARMUP:
            continue
        support = float(np.max(score[max(0, k - 2):min(n, k + 3)]))
        out.append(dict(v10=True, anchor=k, lo=a, hi=b - 1, support=support, key=f"v:{int(round(t[k]))}"))
    known = ids > 0
    near = known.copy()
    for offset in range(1, 5):
        near[offset:] |= known[:-offset]; near[:-offset] |= known[offset:]
    hot = (score >= MODEL_MIN) & ~near & (t >= CT.WARMUP)
    i = 0
    while i < n:
        if not hot[i]:
            i += 1; continue
        a = i
        while i + 1 < n and hot[i + 1]:
            i += 1
        b = i; i += 1
        seg = score[a:b + 1]
        peaks = [a + j for j in range(len(seg))
                 if seg[j] >= MODEL_MIN and (j == 0 or seg[j] >= seg[j - 1]) and (j == len(seg) - 1 or seg[j] > seg[j + 1])]
        kept = []
        for p in sorted(peaks, key=lambda p: -score[p]):          # strongest first, then 8-row spacing
            if all(abs(p - q) > 8 for q in kept):
                kept.append(p)
        for p in sorted(kept):
            out.append(dict(v10=False, anchor=int(p), lo=int(p), hi=int(p), support=float(score[p]),
                            key=f"m:{int(p)}"))
    for e in out:
        e["t"] = float(t[e["anchor"]])
        e["group"] = _group(e["v10"], e["support"])
    return out


def candidates(st, run):
    """All candidate events of a score run, cached next to the run (scores never change)."""
    folder = V2._run_folder(st, run)
    cache = folder / "smart_events.json"
    data = V2.read_json(cache)
    if data and data.get("policy") == POLICY and data.get("run") == run:
        return data["events"]
    manifest = V2.manifest(st, run)
    if manifest.get("score_target_policy") != CT.POLICY:
        raise RuntimeError("Smart check needs continuous V10 scores. Regenerate cross-fitted scores once.")
    events = []
    for row in manifest["recordings"]:
        if row["fold"] not in E.DEV or row["kind"] not in E.POS:
            continue
        with np.load(folder / "scores" / (row["sha"] + ".npz"), allow_pickle=False) as z:
            found = recording_events(z["t"], z["baseline"], z["tap_id"], z["score"])
        for e in found:
            key = row["sha"] + ":" + e["key"]
            e.update(key=key, order=_order(key), sha=row["sha"], kind=row["kind"],
                     subtype=row.get("subtype", ""), path=row["path"], rows=int(row["rows"]))
            events.append(e)
    E.atomic_json(cache, dict(policy=POLICY, run=run, events=events))
    return events


def campaign(st, sid, fix=False):
    """The score run whose groups this session is checked against.

    Fixed by the first saved check of a session (fix=True): regenerated scores move events
    between groups, and a group's random sample is only valid for the group it was drawn from.
    Until then the latest scores are used."""
    key = "smart_check_run:" + sid
    with V2.connect(st) as c:
        V2._session(c, sid)
        row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    run = row["value"] if row else None
    if run and (V2.root(st) / "runs" / run / "manifest.json").is_file():
        return run
    data = V2.manifest(st)
    if data is None or data.get("session_id") != sid:
        raise ValueError("Generate cross-fitted TAP scores for this review session first")
    if fix:
        with V2.connect(st) as c:
            c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, data["run"]))
    return data["run"]


def _events(st, sid, fix=False):
    run = campaign(st, sid, fix)
    events = candidates(st, run)
    for e in events:
        e["_run"] = run
    return run, events


# ------------------------------------------------------------------ answers
def _answers(st, sid, events):
    """Latest human decision for every event (any review page counts), by anchor distance."""
    by_sha = defaultdict(list)
    for r in V2._all_reviews(st, sid):
        by_sha[r["sha"]].append(r)
    out = {}
    for e in events:
        reviews = by_sha.get(e["sha"])
        if not reviews:
            continue
        t = _times(st, e)
        best = None
        for r in reviews:
            lo, hi = int(r["lo"]), int(r["hi"])
            if hi >= len(t):
                continue
            overlap = lo <= e["hi"] + 2 and hi >= e["lo"] - 2
            close = min(abs(t[lo] - e["t"]), abs(t[hi] - e["t"])) <= MATCH_MS
            if overlap or close:
                if best is None or r["seq"] > best["seq"]:
                    best = r
        if best is not None:
            out[e["key"]] = int(best["decision"])
    return out


_TIMES = {}


def _times(st, e):
    """Row times of a recording (score files never change within a run, so they are cached)."""
    run = e.get("_run") or (V2._latest(st) or {}).get("run")
    key = (str(st.path), run, e["sha"])
    if key not in _TIMES:
        if len(_TIMES) > 3000:
            _TIMES.clear()
        with np.load(V2._run_folder(st, run) / "scores" / (e["sha"] + ".npz"), allow_pickle=False) as z:
            _TIMES[key] = z["t"].astype(np.float32)
    return _TIMES[key]


# ------------------------------------------------------------------ estimates
def _beta_upper(k, e, q=0.95):
    """Upper q-quantile of the Jeffreys posterior Beta(e+.5, k-e+.5) of a wrong share."""
    from scipy.stats import beta
    return float(beta.ppf(q, e + 0.5, k - e + 0.5)) if k else 1.0


def _beta_lower(k, e, q=0.95):
    from scipy.stats import beta
    return float(beta.ppf(1 - q, e + 0.5, k - e + 0.5)) if k else 0.0


def _verdict(k, wrong, unchecked):
    if unchecked == 0:
        return "done"                       # every event has a human answer
    if k < MIN_CHECKS:
        return "checking"
    if _beta_upper(k, wrong) <= TOLERANCE:
        return "kept"
    if _beta_lower(k, wrong) > TOLERANCE:
        return "left out"
    if k >= MAX_PAGES * PAGE:
        return "kept" if wrong / k <= TOLERANCE else "left out"
    return "checking"


def summarize(events, answers, kinds=("TAP", "SWIPE")):
    """Per-group counts and verdicts, the expected wrong TAP labels in training and the next group to check."""
    groups = []
    by_subtype = defaultdict(Counter)
    rng = np.random.default_rng(20261216)
    for kind in kinds:
        for g, name, auto in GROUPS:
            ev = sorted((e for e in events if e["kind"] == kind and e["group"] == g), key=lambda e: e["order"])
            if not ev:
                continue
            decided = [answers.get(e["key"]) for e in ev]
            prefix = 0
            while prefix < len(ev) and decided[prefix] is not None:
                prefix += 1
            sample = decided[:prefix]
            if auto:
                for e, d in zip(ev[:prefix], sample):
                    sub = by_subtype[(kind, e.get("subtype", ""))]
                    sub["checked"] += 1; sub["not_tap"] += d == 0; sub["unsure"] += d == -1
            yes = sum(d == 1 for d in sample); no = sum(d == 0 for d in sample); unsure = sum(d == -1 for d in sample)
            answered_all = sum(d is not None for d in decided)
            item = dict(kind=kind, group=g, name=name, auto=auto, events=len(ev), checked=prefix,
                        answered=answered_all, yes=yes, no=no, unsure=unsure,
                        unchecked=len(ev) - answered_all, next_keys=[e["key"] for e, d in zip(ev, decided) if d is None][:PAGE])
            if auto:
                wrong = no + unsure          # an automatic TAP that a human cannot confirm counts as wrong
                item.update(wrong=wrong, wrong_rate=wrong / prefix if prefix else None,
                            wrong_upper=_beta_upper(prefix, wrong), wrong_lower=_beta_lower(prefix, wrong),
                            status=_verdict(prefix, wrong, item["unchecked"]))
                item["_draw"] = rng.beta(wrong + 0.5, prefix - wrong + 0.5, DRAWS) if prefix else rng.uniform(0, 1, DRAWS)
            else:
                item.update(tap_rate=yes / prefix if prefix else None, status="optional")
            groups.append(item)
    kept = [g for g in groups if g["auto"] and g["status"] != "left out"]
    human_yes = sum(answers.get(e["key"]) == 1 for e in events)
    training_taps = sum(g["unchecked"] for g in kept) + human_yes
    if kept:
        wrong_draws = sum(g["unchecked"] * g["_draw"] for g in kept)
        expected = float(np.mean(wrong_draws)); upper = float(np.quantile(wrong_draws, 0.95))
    else:
        expected = upper = 0.0
    for g in groups:
        g.pop("_draw", None)
    verified = all(g["status"] in ("kept", "left out", "done") for g in groups if g["auto"])
    checks_done = sum(g["answered"] for g in groups)
    ready = all(g["checked"] >= MIN_CHECKS or g["status"] == "done" for g in groups if g["auto"])
    subtypes = [dict(kind=k, subtype=sub, checked=int(c["checked"]), not_tap=int(c["not_tap"]), unsure=int(c["unsure"]))
                for (k, sub), c in sorted(by_subtype.items())]
    return dict(policy=POLICY, groups=groups, subtypes=subtypes, estimate_ready=bool(ready),
                training_tap_labels=int(training_taps), human_yes=int(human_yes),
                wrong_expected=expected, wrong_upper=upper,
                wrong_upper_share=upper / training_taps if training_taps else 0.0,
                tolerance=TOLERANCE, max_pages=MAX_PAGES, verified=bool(verified), checks_done=int(checks_done),
                pages_left=int(sum(_pages_left(g) for g in groups if g["auto"] and g["status"] == "checking")),
                next_group=None if verified else _next_group(groups))


def _pages_left(g):
    """At most this many more pages until the group is decided."""
    return max(1, MAX_PAGES - g["checked"] // PAGE) if g["unchecked"] else 0


def _next_group(groups):
    """First one page for every undecided auto group (largest first), then the undecided group with the most
    unchecked events times the width of its 95% range."""
    open_auto = [g for g in groups if g["auto"] and g["status"] == "checking" and g["next_keys"]]
    if not open_auto:
        return None
    fresh = [g for g in open_auto if g["checked"] < MIN_CHECKS]
    if fresh:
        g = max(fresh, key=lambda g: g["unchecked"])
    else:
        g = max(open_auto, key=lambda g: g["unchecked"] * (g["wrong_upper"] - g["wrong_lower"]))
    return dict(kind=g["kind"], group=g["group"])


# ------------------------------------------------------------------ public API
def status(st, sid):
    data = V2.manifest(st)
    if data is None:
        return dict(error="Generate cross-fitted TAP scores first.")
    if data.get("session_id") != sid:
        return dict(error="Open the review session that generated the latest scores.")
    grouping, events = _events(st, sid)
    answers = _answers(st, sid, events)
    out = summarize(events, answers)
    out.update(run=data["run"], grouping_run=grouping,
               scores_stale=V2.review_revision(st, sid) != int(data.get("review_revision", 0)),
               events=len(events))
    for g in out["groups"]:
        g.pop("next_keys", None)
    return out


_STATUS = {}


def cached_status(st, sid):
    """status(), recomputed only when the session's answers or the scores change (for polling pages)."""
    latest = (V2._latest(st) or {}).get("run")
    key = (str(st.path), sid, V2.review_revision(st, sid), latest)
    if key not in _STATUS:
        if len(_STATUS) > 32:
            _STATUS.clear()
        _STATUS[key] = status(st, sid)
    return _STATUS[key]


def training_blocker(st, sid):
    """None when the labels are verified, else the sentence the training button shows."""
    try:
        s = cached_status(st, sid)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        return "Label check unavailable: " + str(exc)
    if s.get("error"):
        return "Label check: " + s["error"]
    if s["verified"]:
        return None
    open_groups = sum(g["status"] == "checking" for g in s["groups"] if g["auto"])
    return (f"Label check not finished: {open_groups} label group(s) still undecided, at most "
            f"{s['pages_left']} more page(s) of {PAGE}. Open LABEL CHECK ({s['checks_done']} checks so far).")


def page(st, sid, mode="verify", kind=None, group=None, size=PAGE):
    """The next events to check, with the signal windows the thumbnails need."""
    data = V2.manifest(st)
    if data is None or data.get("session_id") != sid:
        raise ValueError("Open the review session that generated the latest scores")
    run = data["run"]                    # answers are saved against the latest scores ...
    grouping, events = _events(st, sid)  # ... and counted in the groups of the session's first scores
    answers = _answers(st, sid, events)
    summary = summarize(events, answers)
    pick = None
    if group:
        pick = dict(kind=kind, group=group)
    elif mode == "missed":
        for g in ("missed_strong", "missed_weak"):
            options = [x for x in summary["groups"] if x["group"] == g and x["next_keys"]]
            if options:
                best = max(options, key=lambda x: x["unchecked"])
                pick = dict(kind=best["kind"], group=g); break
    else:
        pick = summary["next_group"]
    if not pick:
        return dict(run=run, items=[], group=None, verified=summary["verified"])
    target = next((g for g in summary["groups"] if g["kind"] == pick["kind"] and g["group"] == pick["group"]), None)
    if target is None:
        raise ValueError("Unknown check group")
    keys = target["next_keys"][:max(1, min(int(size), 24))]
    by_key = {e["key"]: e for e in events}
    items = [_item(st, grouping, by_key[k]) for k in keys]
    return dict(run=run, items=items, kind=pick["kind"], group=pick["group"], name=GROUP_NAME[pick["group"]],
                verified=summary["verified"])


def _item(st, run, e):
    with np.load(V2._run_folder(st, run) / "scores" / (e["sha"] + ".npz"), allow_pickle=False) as z:
        t = z["t"].astype(np.float64); acc = z["acc"]; emg = z["emg"]
    m = np.flatnonzero(np.abs(t - e["t"]) <= WINDOW_MS)
    pointer = _pointer(e)
    item = dict(key=e["key"], sha=e["sha"], kind=e["kind"], subtype=e["subtype"],
                recording=Path(e["path"]).name, anchor=int(e["anchor"]), rows=int(e["rows"]),
                t_anchor=round(e["t"], 1), group=e["group"],
                t=np.round(t[m] - e["t"], 1).tolist(),
                acc=np.round(acc[:, m].sum(0), 3).tolist(),
                emg=np.round(emg[:, m].mean(0), 3).tolist())
    if pointer is not None and len(pointer) == len(t):
        item["pointer"] = pointer[m].astype(int).tolist()
    return item


_POINTER_CACHE = {}


def _pointer(e):
    """PointerState of the source recording (evidence for the human, never a label)."""
    if e["sha"] in _POINTER_CACHE:
        return _POINTER_CACHE[e["sha"]]
    try:
        df, _ = E.read_df(E.data_path(e["path"]), e["sha"])
        p = (np.nan_to_num(df["PointerState"].to_numpy(np.float64)) > 0).astype(np.int8) \
            if "PointerState" in df.columns else None
    except Exception:  # noqa: BLE001 - a thumbnail without pointer is still reviewable
        p = None
    if len(_POINTER_CACHE) > 64:
        _POINTER_CACHE.clear()
    _POINTER_CACHE[e["sha"]] = p
    return p


def answer(st, sid, run, items):
    """Save a page of answers as ordinary V2 reviews (one exact anchor each)."""
    if not isinstance(items, list) or not 1 <= len(items) <= 24:
        raise ValueError("Send 1-24 answers")
    events = {e["key"]: e for e in _events(st, sid, fix=True)[1]}
    saved = 0
    for it in items:
        e = events.get(it.get("key"))
        if e is None:
            raise ValueError("Unknown event: " + str(it.get("key")))
        d = it.get("decision")
        if isinstance(d, bool) or d not in (-1, 0, 1):
            raise ValueError("Decision must be 1 (TAP), 0 (NOT TAP) or -1 (UNSURE)")
        request = str(it.get("request") or "")
        k = int(e["anchor"])
        reason = "TAP" if d == 1 else "UNCERTAIN" if d == -1 else "OTHER"
        V2.save_review(st, sid, run, e["sha"], int(e["rows"]), k, k, d, [k, k] if d == 1 else None, request, reason)
        saved += 1
    return dict(saved=saved)


def policy_reviews(st, sid, run):
    """UNCERTAIN annotations for the unanswered events of groups that were left out.

    Used only by the temporal-regression trainer. The cross-fitted teacher keeps using
    the human reviews alone, and no automatic YES is ever created."""
    grouping, events = _events(st, sid)
    answers = _answers(st, sid, events)
    summary = summarize(events, answers)
    out = {g["kind"] + ":" + g["group"] for g in summary["groups"] if g["auto"] and g["status"] == "left out"}
    reviews = defaultdict(list); n = 0
    for e in events:
        if e["kind"] + ":" + e["group"] in out and e["key"] not in answers:
            n += 1
            reviews[e["sha"]].append(dict(seq=-n, session_id=sid, run=run, sha=e["sha"], lo=int(e["lo"]),
                                          hi=int(e["hi"]), decision=-1, positive=[], reason="UNCERTAIN",
                                          created=0.0, source=POLICY))
    report = {k: summary[k] for k in ("training_tap_labels", "wrong_expected", "wrong_upper", "wrong_upper_share",
                                      "verified", "checks_done", "tolerance", "max_pages")}
    report.update(left_out_groups=sorted(out), left_out_events=n, created=time.time(), run=run, grouping_run=grouping,
                  groups=[{k: g.get(k) for k in ("kind", "group", "events", "checked", "wrong", "unsure", "status",
                                                 "wrong_rate", "wrong_upper")} for g in summary["groups"]])
    return dict(reviews=dict(reviews), summary=report)
