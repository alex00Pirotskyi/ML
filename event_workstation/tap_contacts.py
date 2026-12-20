"""Partition a V10 disagreement into contacts before asking for a label.

The two scores are from different rounds of the same held-out fold. Neither
is an independent annotation. Times only break gaps, never create samples.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
from scipy.signal import find_peaks

from . import selflearn_review as H

MAX_CORE = 9
GAP_MS = 60
POLICY = "v10-binary-contacts-1"


def _runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in zip(bounds[::2], bounds[1::2])]


def signals(raw):
    # Identical bins to the V10 inspection plot. Never used as model inputs.
    return dict(contact_acc=np.log1p(raw["acc"][:, :, 1:6].sum(2)).T.astype(np.float32),
                contact_emg=np.log1p(np.abs(raw["emg"]).sum(2)).T.astype(np.float32),
                contact_pointer=raw["ptr"])


def _cuts(a, b, power, seed):
    """Cut at a trough, retaining the entire rise on the second side.

    Peaks in either model can protect a weak second contact. An offset
    between two unimodal models alone is insufficient evidence for a split.
    """
    cuts = set()
    high = np.maximum(a, b)
    for curve in (high, a, b):
        peaks = find_peaks(np.r_[0., curve, 0.], height=.50, prominence=.20)[0] - 1
        for p, q in zip(peaks, peaks[1:]):
            valley = p + int(np.argmin(curve[p:q+1]))
            # A single jittery tree vote frequently rebounds *inside* a
            # smooth impact. Require independent support for the trough,
            # or two sustained score lobes separated by a deep joint low.
            depth = min(power[p], power[q]) - power[p:q+1].min()
            joint = min(a[p], b[p], a[q], b[q]) - high[valley]
            sustained = (np.count_nonzero(curve[:valley] >= .5) >= 2 and
                         np.count_nonzero(curve[valley+1:] >= .5) >= 2)
            separate = (depth >= .25 or joint >= .40 or
                        (curve is not high and sustained and high[valley] <= .10))
            if separate and min(curve[p], curve[q]) - curve[valley] >= .20:
                cuts.add(int(valley))
    # Two V10 seeds, or two distinct impacts with supporting score evidence,
    # also split a wide model plateau. Ignore tiny motion ripples.
    seeds = _runs(seed)
    for (_, end), (start, _) in zip(seeds, seeds[1:]):
        cuts.add(end + int(np.argmin(high[end:start])))
    peaks = find_peaks(np.r_[0., power, 0.], prominence=.65)[0] - 1
    peaks = [i for i in peaks if high[i] >= .5 or seed[i]]
    for p, q in zip(peaks, peaks[1:]):
        k = p + int(np.argmin(power[p:q+1]))
        if min(power[p], power[q]) - power[k] >= .65 and high[k] < .5:
            cuts.add(int(k))
    # Several detectors may mark different rows in the same trough.
    # A new cut must have a fresh high point between it and the last cut.
    keep = []
    for k in sorted(cuts):
        if not 0 < k < len(a)-1:
            continue
        if keep and not (seed[keep[-1]+1:k].any() or
                         np.any(high[keep[-1]+1:k] >= max(.5, min(high[k], high[keep[-1]])+.15))):
            if high[k] < high[keep[-1]]:
                keep[-1] = k
        else:
            keep.append(k)
    return keep


def _core(allowed, peak, support):
    """One connected, measured block containing peak. No synthetic padding."""
    left = right = int(peak)
    while right - left + 1 < MAX_CORE:
        before = left > 0 and allowed[left-1]
        after = right+1 < len(allowed) and allowed[right+1]
        if not (before or after):
            break
        if before and (not after or support[left-1] > support[right+1] or
                       (support[left-1] == support[right+1] and peak-left <= right-peak)):
            left -= 1
        else:
            right += 1
    return left, right


def plan(automatic, original, teacher, learned, t, power, *, strict=False):
    """Create immutable proposals, their binary targets and explicit abstentions."""
    y = np.asarray(automatic, np.int8)
    seed = np.asarray(original) == 1
    a, b, t, power = (np.asarray(v, float) for v in (teacher, learned, t, power))
    if y.ndim != 1 or any(x.shape != y.shape for x in (a, b, seed, t, power)):
        raise ValueError("Contact traces must align with V10 labels")
    if (not np.isin(y, [-1, 0, 1]).all() or not np.isin(original, [0, 1]).all()
            or not np.isfinite([a, b, t, power]).all()
            or np.any((a < 0) | (a > 1) | (b < 0) | (b > 1))):
        raise ValueError("Invalid contact evidence")
    out = y.copy()
    promoted = np.zeros(len(y), bool)
    events = []
    high, low = np.maximum(a, b), np.minimum(a, b)
    connected = (np.diff(t) >= 0) & (np.diff(t) < GAP_MS)
    active = (high >= .15) | (y != 0) | seed
    # Join an isolated score dropout only through a measured impact.
    active[1:-1] |= (active[:-2] & active[2:] & connected[:-1] & connected[1:]
                     & (power[1:-1] >= np.minimum(power[:-2], power[2:])-.35))
    breaks = np.flatnonzero(~connected)+1
    for start, stop in _runs(active):
        if not ((y[start:stop] != 0) | seed[start:stop]).any():
            continue
        ends = [start, *breaks[(breaks > start) & (breaks < stop)].tolist(), stop]
        for begin, end in zip(ends, ends[1:]):
            section = slice(begin, end)
            cuts = [begin+k for k in _cuts(a[section], b[section], power[section], seed[section])]
            # A separator stays outside both answers. Preserve resting zeros.
            for k in cuts:
                if y[k] != 0 or high[k] >= .15:
                    out[k] = -1
            for lo, stop_at in zip([begin, *(k+1 for k in cuts)], [*cuts, end]):
                s = slice(lo, stop_at)
                existing = y[s] == 1
                seeded = seed[s].any()
                if not (seeded or (y[s] != 0).any() or (cuts and high[s].max() >= .5)):
                    continue
                # Both OOF traces must support the same contact, even if their
                # maxima occur on different samples. Motion needs stronger support.
                agreement = min(a[s].max(), b[s].max())
                supported = existing.any() and (agreement >= (.85 if strict else .5)
                                                 or (not strict and high[s].max() >= .85))
                # Two learners trained on similar labels are not independent
                # witnesses. Only the surviving V10 core can be accepted.
                # A separate, model-only impact needs a reviewer.
                core = existing & seed[s]
                accept = bool(supported and core.any())
                strength = .5*(a[s]+b[s]) + .25*seed[s] + .25*existing
                # Relative ACC is a tie-breaker. Raw motion alone cannot approve a TAP.
                strength += .35*np.exp(np.minimum(0, power[s]-power[s].max()))
                choices = core if accept else ((y[s] != 0) | seed[s] | (high[s] >= .5))
                peak = int(np.argmax(np.where(choices, strength, -np.inf)))
                if accept:
                    allowed = core
                else:
                    # A reviewer may confirm a missed soft contact even when the
                    # models disagree. Suggest only its connected high-power center.
                    allowed = (existing | seed[s] | (low[s] >= .5) |
                               ((power[s] >= power[lo+peak]-.69) & (high[s] >= .35)))
                left, right = _core(allowed, peak, strength)
                left += lo
                right += lo
                peak += lo
                out[s] = -1
                if accept:
                    out[left:right+1] = 1
                reason = ("confirmed" if accept else "neighbor" if cuts else
                          "weak_seed" if seeded else "motion" if strict else "missed")
                # Spend review effort first on a possible second contact or
                # a sharp disagreement. File order is deterministic on ties.
                priority = float(2*bool(cuts) + np.max(high[s]-low[s]) +
                                 1-abs(2*agreement-1) + .25*strict)
                events.append(dict(lo=lo, hi=stop_at-1, row=peak, left=left, right=right,
                                   label=1 if accept else -1, reason=reason, priority=priority))
    return out, {"contact_events": np.array(json.dumps(events)), "contact_promoted": promoted}


@dataclass
class Projection:
    state: np.ndarray
    human: np.ndarray
    ignored: np.ndarray
    promoted: np.ndarray
    events: list
    pending: list
    separators: list


def metadata(data):
    if "contact_events" not in data:
        return None
    events = json.loads(str(data["contact_events"]))
    # Older runs could extend a core or auto-accept a detached peak.
    # Reinterpret these on read, retaining the immutable files and history.
    return events, data["contact_promoted"], data["original"] if "original" in data else None


def conservative_core(automatic, meta):
    proposals, promoted, original = meta
    state = automatic.copy()
    if original is None:
        return state, proposals
    keep = (original == 1) & (state == 1) & ~promoted
    revised = []
    for e in proposals:
        if e["label"] == 1:
            a, b = e["left"], e["right"] + 1
            valid = np.flatnonzero(keep[a:b]) + a
            state[a:b] = -1
            if len(valid):
                peak = int(valid[np.argmin(abs(valid - e["row"]))])
                left, right = _core(keep[a:b], peak-a, keep[a:b])
                state[a+left:a+right+1] = 1
                e = dict(e, row=peak, left=a+left, right=a+right)
            else:
                e = dict(e, label=-1, reason="missed")
        revised.append(e)
    return state, revised


def split_at(view, lo, hi, at, power):
    """A user identified two peaks. Neither side has a binary answer yet."""
    current = next((e for e in view.events if (lo, hi) == (e["lo"], e["hi"])), None)
    if not current or current["source"] != "automatic" or not lo < at < hi:
        raise ValueError("Select a valley inside an unreviewed contact")
    parts = []
    for a, b in ((lo, at-1), (at+1, hi)):
        p = power[a:b+1]
        k = int(np.argmax(p))
        left, right = _core(p >= p[k]-.69, k, p)
        parts.append(dict(lo=a, hi=b, row=a+k, left=a+left, right=a+right,
                          label=-1, priority=5., reason="split"))
    return parts


def _replace(proposals, lo, hi, parts):
    # After a new learning round a model peak outside the edited interval
    # may have grown a shoulder into it. Keep that independent peak.
    result = list(parts)
    for e in proposals:
        k = e["row"]
        if k < lo:
            result.append(dict(e, hi=min(e["hi"], lo-1), right=min(e["right"], lo-1)))
        elif k > hi:
            result.append(dict(e, lo=max(e["lo"], hi+1), left=max(e["left"], hi+1)))
    return result


def project(automatic, history, meta):
    """One interpretation for queue, plot, next learning round and F1 snapshot."""
    automatic, proposals = conservative_core(automatic, meta)
    state, human = H.apply(automatic, history)
    separators = []
    for edit in history:
        if edit.get("split_data"):
            proposals = _replace(proposals, edit["lo"], edit["hi"], json.loads(edit["split_data"]))
            separators.append(edit["contact_peak"])
    if separators:
        # A split protects the disputed interval during learning, but its
        # two sides still need independent answers in the review queue.
        history = [r for r in history if not r.get("split_data")]
        _, human = H.apply(automatic, history)
    events = []
    ignored = state < 0
    for event in proposals:
        lo, hi = event["lo"], event["hi"]
        if human[lo:hi+1].any():
            # A changed model can shift a lobe over an old human answer.
            # Show a remaining independent peak, never expand into protected rows.
            k = event["row"]
            if human[k]:
                continue
            before = np.flatnonzero(human[lo:k])
            after = np.flatnonzero(human[k+1:hi+1])
            if len(before):
                lo += int(before[-1])+1
            if len(after):
                hi = k+int(after[0])
            event = dict(event, lo=lo, hi=hi, left=max(lo, event["left"]), right=min(hi, event["right"]))
        # Keep split decisions first, then distinct impacts ahead of weak
        # seed disputes. Derive priority here for old and new sessions alike.
        priority = event["priority"]
        if event["label"] < 0 and event["reason"] in ("missed", "motion"):
            priority = 2 + min(priority, 2)
        events.append(dict(event, source="automatic", priority=priority))
        if event["label"] < 0:
            ignored[event["lo"]:event["hi"]+1] = False
    seen = np.zeros(len(state), bool)
    for review in reversed(history):
        lo, hi = review["lo"], review["hi"]
        if seen[lo:hi+1].any():
            continue
        seen[lo:hi+1] = True
        k = review.get("contact_peak")
        k = int(k if k is not None else (lo+hi)//2)
        left, right = (review["positive"] or [[k, k]])[0]
        if not review["positive"]:
            for e in proposals:
                if e["lo"] == lo and e["hi"] == hi and e["left"] <= k <= e["right"]:
                    left, right = e["left"], e["right"]
                    break
        anchor = review.get("edge_anchor")
        linked = anchor is not None and state[anchor] == 1
        if review["decision"] < 0 and not linked:
            ignored[lo:hi+1] = False
        events.append(dict(lo=lo, hi=hi, row=k,
                           left=left, right=right, label=review["decision"], source="human",
                           priority=0., edge_anchor=anchor, reason="edge" if linked else
                           "deferred" if review["decision"] < 0 else "reviewed"))
    events.sort(key=lambda e: e["row"])
    pending = sorted((e for e in events if e["label"] < 0 and e["source"] == "automatic"),
                     key=lambda e: (-e["priority"], e["row"]))
    return Projection(state, human, ignored, np.zeros_like(human), events, pending, separators)


def adjacent_tap(view, event, t):
    """Offer Same TAP only next to an actual labeled contact across a short valley."""
    if event["label"] != -1 or event["reason"] in ("edge", "split"):
        return None
    i = view.events.index(event)
    eligible = []
    for j in (i-1, i+1):
        if not 0 <= j < len(view.events):
            continue
        other = view.events[j]
        if other["label"] != 1:
            continue
        left, right = (event, other) if j > i else (other, event)
        if right["lo"] - left["hi"] > 2:
            continue
        delta = np.diff(t[left["hi"]:right["lo"]+1])
        if np.any((delta < 0) | (delta >= GAP_MS)):
            continue
        if any(left["hi"] < k < right["lo"] for k in view.separators):
            continue
        eligible.append(other["row"])
    return eligible[0] if len(eligible) == 1 else None


def check_answer(view, t, lo, hi, peak, decision, positive):
    """Reject a stale or over-wide edit before it can overwrite another tap."""
    if not 0 <= lo <= peak <= hi < len(t):
        raise ValueError("Choose a peak inside the recording")
    if any(lo <= k <= hi for k in view.separators):
        raise ValueError("This sample separates two contacts. Undo the split to change it.")
    delta = np.diff(t[lo:hi+1])
    if np.any((delta < 0) | (delta >= GAP_MS)):
        raise ValueError("Review the two sides of the recording gap separately")
    overlaps = [e for e in view.events if e["lo"] <= hi and e["hi"] >= lo]
    if overlaps:
        if len(overlaps) != 1 or (lo, hi) != (overlaps[0]["lo"], overlaps[0]["hi"]):
            raise ValueError("Select one current contact. Refresh if the proposal changed.")
    elif hi-lo+1 > MAX_CORE:
        raise ValueError("Mark up to nine measured samples for a missed peak")
    if decision == 1:
        if len(positive) != 1:
            raise ValueError("Choose the TAP center")
        left, right = positive[0]
        if not lo <= left <= peak <= right <= hi or right-left+1 > MAX_CORE:
            raise ValueError("The TAP center must include the peak and at most nine samples")
