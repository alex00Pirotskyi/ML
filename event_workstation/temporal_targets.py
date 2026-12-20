"""V2 TAP readiness targets, not measured contact durations.

Only explicit human decisions and corroborated silver event hypotheses may
create positive targets. Cross-fitted scores alone never authorize a TAP.
Keep all source labels, review rows and score artifacts immutable.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from . import log_cadence as LC

POLICY = "v2-cadence-aware-readiness-v3"
ROBUST_POLICY = "v2-evidence-aware-readiness-v4"
CORE = 4
MAX_GAP = 1.5 * (1000.0 / 225.0)
WARMUP_MS = 1100.0
POS = {"TAP", "SWIPE"}
NEG = {"FINGER", "WRIST", "ARM", "BAND", "NOTHING"}


def _runs(mask):
    ix = np.flatnonzero(mask)
    return [a for a in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1) if len(a)]


def _valid_core(t, k):
    if k < 0 or k + CORE > len(t) or t[k] < WARMUP_MS:
        return False
    dt = np.diff(t[k:k + CORE])
    return bool(np.all(dt > 0) and np.all(dt <= MAX_GAP))


def _best(score, lo, hi):
    return int(lo + np.argmax(score[lo:hi + 1]))


def evidence_core(t,k,cadence,baseline,score,blocked):
    """Find a contiguous supported window containing the exact anchor.

    Only move the start earlier when the preceding observations already
    have contact evidence. Never cross a negative review or a large gap.
    Keep the causal variant available for comparison.
    """
    candidates=[]
    for start in range(max(0,k-cadence.window+1),k+1):
        ix=LC.core_indices(t,start,cadence)
        if not len(ix):continue
        bad=np.flatnonzero(blocked[ix])
        if len(bad):ix=ix[:bad[0]]
        if k not in ix:continue
        preceding=ix[ix<k]
        if np.any((baseline[preceding]!=1)&(score[preceding]<.60)):
            continue
        evidence=.55*score[ix]+.45*(baseline[ix]==1)
        candidates.append(((len(ix),float(evidence.mean())-.015*(k-start),start),ix))
    if candidates:return max(candidates,key=lambda x:x[0])[1]
    return np.empty(0,dtype=int)


def build(t, baseline, score, reviews, kind, signals, prepared, events=(), wide=False, robust=False):
    """Return readiness, weights, diagnostics and counts for one recording.

    Core begins at the confirmed score anchor (causal). The number of
    supervised observed rows reflects the estimated logging cadence, not
    a claim that the host log contains every firmware run. No ACC-width gate.
    An unverified disagreement is unknown, never automatically a negative.
    """
    t = np.asarray(t, dtype=np.float64)
    baseline = np.asarray(baseline)
    score = np.asarray(score, dtype=np.float64)
    n = len(t)
    if baseline.shape != (n,) or score.shape != (n,) or not np.isin(baseline, [0, 1]).all():
        raise ValueError("Invalid V2 score/baseline alignment")
    if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid V2 scores")
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Invalid V2 timestamps")
    if kind in NEG:
        return np.zeros(n, np.float32), np.ones(n, np.float32), [], {"locked_negative_rows": n}
    if kind not in POS:
        raise ValueError("Unknown TAP recording category: " + str(kind))

    cadence = LC.estimate(t)
    y = np.full(n, -1., np.float32)
    w = np.zeros(n, np.float32)
    human_no = np.zeros(n, bool)
    human_unknown = np.zeros(n, bool)
    explicit_unknown = np.zeros(n, bool)
    review_guard = np.zeros(n, bool)
    candidates = []
    trace = []
    stats = Counter({"recordings": 1, "cadence_period_ms_sum": cadence.period_ms,
                     f"cadence_window:{cadence.window}": 1})
    if cadence.period_ms > 2*LC.RUN_MS:
        stats["cadence_sparser_than_half_rate"] = 1

    def offer(k, provenance, identity, support):
        candidates.append(dict(k=int(k), provenance=provenance, id=str(identity),
                               score=float(support)))

    for r in reviews:
        lo, hi, d = int(r["lo"]), int(r["hi"]), int(r["decision"])
        if not 0 <= lo <= hi < n or d not in (-1, 0, 1):
            raise ValueError("Invalid saved V2 decision")
        review_guard[max(0, lo - 4):min(n, hi + 5)] = True
        if d == 1:
            # Old interval decisions remain valid; choose the best point
            # *inside* the reviewed region, never move a single-point YES.
            k = _best(score, lo, hi)
            offer(k, "human_v2", r["seq"], score[k])
        elif d == 0:
            human_no[lo:hi + 1] = True
        else:
            explicit_unknown[lo:hi + 1] = True
            human_unknown[max(0, lo - 3):min(n, hi + 4)] = True
        stats[{1: "human_yes", 0: "human_no", -1: "human_uncertain"}[d]] += 1

    # Keep the existing V10/OOF agreement thresholds. They are silver
    # supervision, not independent physical truth or calibrated probabilities.
    threshold = .98 if kind == "SWIPE" else .95
    protected = (baseline == 1) | (score >= .50) | review_guard
    for run in _runs(baseline == 1):
        lo, hi = int(run[0]), int(run[-1])
        k = _best(score, lo, hi)
        if review_guard[k] or np.any(review_guard[lo:hi + 1]):
            stats["silver_review_override"] += 1
            continue
        if score[k] >= threshold:
            offer(k, "v10_oof_agreement", f"v10:{lo}:{hi}", score[k])
        else:
            stats["v10_disagreement_unresolved"] += 1

    # Legacy confirmed contacts or teacher-positive events corroborated by
    # strong out-of-fold evidence supplement the V10 seeds (including missed
    # soft events). Never promote a model-only peak or a protected audit.
    for r in events:
        if r.get("kind", kind) not in POS or r.get("audit"):
            continue
        human = r.get("human")
        at = r.get("human_at") if r.get("human_at") is not None else r.get("at")
        if at is None or not np.isfinite(at) or not n:
            continue
        k = int(np.argmin(np.abs(t - float(at))))
        protected[max(0, k - 4):min(n, k + 5)] = True
        if review_guard[k]:
            continue
        d = human if human is not None else (r.get("seed", -1) if r.get("seed", -1) != -1 else r.get("auto", -1))
        if d != 1:
            continue
        if human == 1:
            offer(k, "human_legacy", r.get("id", k), score[k])
        elif r.get("anchor"):
            # Align only silver events, locally. Moderate OOF support is
            # allowed only with both a positive teacher and a nearby V10 seed.
            lo, hi = max(0, k - 3), min(n - 1, k + 3)
            best = _best(score, lo, hi)
            if not review_guard[best] and (score[best] >= threshold or
                    (r.get("seed") == 1 and np.any(baseline[lo:hi + 1] == 1) and score[best] >= .50)):
                offer(best, "teacher_oof_agreement", r.get("id", k), score[best])
            else:
                stats["teacher_disagreement_unresolved"] += 1
        else:
            stats["teacher_disagreement_unresolved"] += 1

    # Human anchors win over silver ones. A close duplicate hypothesis
    # cannot erase the same event's core. Distinct anchors are kept separate.
    priority = {"human_v2": 3, "human_legacy": 2,
                "v10_oof_agreement": 1, "teacher_oof_agreement": 0}
    candidates.sort(key=lambda r: (-priority[r["provenance"]], -r["score"], r["k"], r["id"]))
    accepted = []
    duplicates = []
    def record(r, usable, reason, core_rows=0, full=False):
        trace.append(dict(id=r["id"], provenance=r["provenance"], peak=int(r["k"]),
                          at=float(t[r["k"]]), score=r["score"], usable=bool(usable),
                          reason=reason, core_rows=int(core_rows),
                          full_proxy_core=bool(full), expected_rows=cadence.window,
                          period_ms=cadence.period_ms))
    def connected(a, b):
        lo,hi=sorted((int(a),int(b)))
        return bool(np.all(np.diff(t[lo:hi+1]) <= cadence.gap_ms))
    for r in candidates:
        k = r["k"]
        human = r["provenance"].startswith("human")
        unknown_mask = explicit_unknown if human else human_unknown
        ix = (evidence_core(t,k,cadence,baseline,score,human_no|unknown_mask)
              if robust and wide else LC.core_indices(t,k,cadence))
        if not len(ix):
            record(r, False, "warmup" if t[k] < WARMUP_MS else "no_observed_anchor")
            continue
        unknown_mask = explicit_unknown if human else human_unknown
        conflicts = np.flatnonzero(human_no[ix] | unknown_mask[ix])
        if len(conflicts):
            ix = ix[:conflicts[0]]
        if not len(ix):
            record(r, False, "explicit_review_conflict")
            continue
        # Preserve an observed verified anchor even if an actual large gap
        # or explicit neighboring decision truncates its desired plateau.
        # Partial supervision is counted separately, not as a full core.
        r["start"] = int(ix[0])
        r["end"] = int(ix[-1])+1
        near = next((a for a in accepted if abs(k - a["k"]) < cadence.window
                     and connected(k,a["k"])), None)
        if near is not None:
            # A low valley between two human anchors may mean genuinely
            # distinct contacts rather than redundant review clicks.
            if human and near["provenance"].startswith("human") and abs(k-near["k"])>1:
                lo,hi=sorted((k,near["k"]))
                if np.min(score[lo+1:hi]) < .30:
                    accepted.append(r)
                    continue
            duplicates.append((r, near))
            continue
        close = next((a for a in accepted
                      if abs(k-a["k"]) < cadence.window+cadence.rearm_rows
                      and connected(k,a["k"])), None)
        if close is not None and (not human or
                (r["provenance"] == "human_legacy" and close["provenance"] == "human_v2")):
            # A nearby weaker silver hypothesis is not grounds for
            # throwing away a confirmed or stronger event.
            record(r, False, "silver_too_close_to_stronger_anchor")
            continue
        accepted.append(r)

    accepted.sort(key=lambda r: r["k"])
    # For two distinct events, four high rows plus at least three low rows
    # are needed to rearm the four-run state machine. Do not silently teach
    # a merged plateau. Conflicts between distinct anchors stay unknown.
    conflicting = set()
    for a, b in zip(accepted, accepted[1:]):
        if (b["start"]-a["end"] < cadence.rearm_rows
                and connected(a["k"],b["k"])):
            conflicting.update((a["k"], b["k"]))
    valid = []
    for r in accepted:
        if r["k"] in conflicting:
            record(r, False, "distinct_events_too_close_to_rearm")
        else:
            valid.append(r)

    # Negatives in TAP/SWIPE need both baseline and score agreement and
    # quiet sensor evidence. Protect all proposed events, including unknowns.
    # O(n) guard dilation, including the recording edges.
    guarded = protected.copy()
    for offset in range(1, 7):
        guarded[offset:] |= protected[:-offset]
        if offset <= 4:
            guarded[:-offset] |= protected[offset:]
    quiet = (np.asarray(prepared["ex"]).max(1) < .10)
    quiet &= (np.asarray(prepared["exE"]).mean(2).max(1) < 1.)
    quiet &= np.asarray(signals["ptr"]) == 0
    neg = (baseline == 0) & (score < .10) & quiet & ~guarded
    y[neg] = 0.; w[neg] = .75
    y[human_no] = 0.; w[human_no] = 3.
    y[human_unknown & ~human_no] = -1.; w[human_unknown & ~human_no] = 0.

    # Build nonoverlapping cores before shoulders. A target is a desired
    # score sequence, not a claim the raw impact lasts four samples.
    core_mask = np.zeros(n, bool)
    for r in valid:
        k = r["k"]
        ix = slice(r["start"], r["end"])
        y[ix] = 1.
        w[ix] = 3. if r["provenance"].startswith("human") else 1.
        if robust:
            # A reviewed peak is real evidence; its neighboring 1.0 rows
            # are a designed readiness target, not equally certain labels.
            # Give strong contact evidence full weight and unsupported
            # shoulders lower weight rather than force them to dominate.
            supported=(baseline[ix]==1)|(score[ix]>=.60)
            w[ix]*=np.where(supported,1.,.35)
            w[k]=3. if r["provenance"].startswith("human") else 1.
        core_mask[ix] = True

    # A reviewed NO at an event peak also supplies a short causal
    # negative readiness core when it does not intersect accepted positive
    # cores or uncertain rows. Never extend through another positive source.
    for r in reviews:
        if int(r["decision"]) != 0:
            continue
        k = _best(score, int(r["lo"]), int(r["hi"]))
        observed = LC.core_indices(t,k,cadence)
        if len(observed):
            end = int(observed[-1])+1
            ix = slice(k,end)
            # A rejected V10 peak is precisely a reason to train a local
            # zero. Only a separate seed run (not the reviewed run) blocks
            # that extension. Unresolved positive candidates also block it.
            foreign_seed = any(int(run[0]) < end and int(run[-1]) >= k
                               and (int(run[-1]) < int(r["lo"]) or
                                    int(run[0]) > int(r["hi"]))
                               for run in _runs(baseline == 1))
            other_positive = any(k <= a["k"] < end for a in candidates)
            if not (core_mask[ix].any() or explicit_unknown[ix].any() or
                    foreign_seed or other_positive):
                y[ix] = 0.; w[ix] = 3.
                human_no[ix] = True

    # Short causal release shoulders, bounded by the next event. Explicit
    # uncertain / negative rows are never overwritten. Two low-score rows
    # cannot satisfy rearm (<.5), so leave at least three rows below .5
    # before a distinct subsequent accepted event.
    for i, r in enumerate(valid):
        k = r["k"]
        end = r["end"]
        next_k = min((a["k"] for a in candidates if a["k"] >= end), default=n)
        tail = (.40, .20, .10) if wide else (.30, .10, 0.)
        tail = tail[:cadence.rearm_rows]
        for j, target in enumerate(tail, end):
            if j >= n or j >= next_k or not 0 <= t[j] - t[j - 1] <= cadence.gap_ms:
                break
            if core_mask[j] or human_no[j] or human_unknown[j]:
                continue
            # Teach release even when the old score stays high after the
            # same peak. A new rising score after a valley is a separate
            # unverified hypothesis, so stop rather than erase it.
            if score[j] >= .50 and score[j-1] < .30:
                break
            y[j] = max(float(y[j]), target)
            w[j] = max(float(w[j]), .6 if r["provenance"].startswith("human") else .35)
        core_rows = end-r["start"]
        full = core_rows==cadence.window
        record(r, True, "cadence_full_readiness" if full else "partial_observed_readiness",
               core_rows, full)
    for r, representative in duplicates:
        # Count a duplicate as covered only if its own anchor is supervised.
        # A manually confirmed adjacent row can supply a real partial target,
        # but never manufacture missing samples or a separate full plateau.
        k=r["k"]
        covered = representative["k"] not in conflicting and bool(y[k]==1.)
        full = covered and representative["end"]-representative["start"]==cadence.window
        if (not covered and representative["k"] not in conflicting
                and r["provenance"]=="human_v2"
                and not human_no[k] and not explicit_unknown[k]):
            y[k]=1.; w[k]=3.; core_mask[k]=True
            record(r,True,"duplicate_anchor_only",1,False)
        else:
            record(r, covered, "duplicate_covered" if covered else "duplicate_conflict", 0,full)

    # Mark all explicit unknown rows; valid cores already checked for conflict.
    y[(human_unknown & ~core_mask & ~human_no) | explicit_unknown] = -1.; w[y < 0] = 0.
    y[t < WARMUP_MS] = -1.; w[t < WARMUP_MS] = 0.
    stats["unique_trainable_events"] = len(valid)
    stats["candidate_events"] = len(candidates)
    stats["untrainable_events"] = sum(not r["usable"] for r in trace)
    stats["duplicate_covered"] = sum(r["reason"] == "duplicate_covered" for r in trace)
    stats["human_v2_usable"] = sum(r["usable"] and r["provenance"] == "human_v2" for r in trace)
    stats["human_v2_full_proxy_core"] = sum(r["usable"] and r["full_proxy_core"] and
                                           r["provenance"]=="human_v2" for r in trace)
    stats["human_v2_partial"] = stats["human_v2_usable"]-stats["human_v2_full_proxy_core"]
    stats["full_proxy_events"] = sum(r["reason"]=="cadence_full_readiness" for r in trace)
    stats["partial_proxy_events"] = sum(r["reason"]=="partial_observed_readiness" for r in trace)
    stats["core_rows"] = int(np.count_nonzero(y == 1))
    stats["positive_rows"] = int(np.count_nonzero(y > 0))
    stats["negative_rows"] = int(np.count_nonzero(y == 0))
    stats["unknown_rows"] = int(np.count_nonzero(y < 0))
    for row in trace:
        stats["reason:" + row["reason"]] += 1
        stats["source:" + row["provenance"] + (":usable" if row["usable"] else ":rejected")] += 1
        if not row["usable"] and row["provenance"]=="human_v2":
            stats["human_v2_rejected:"+row["reason"]] += 1
    return y, w, trace, dict(stats)
