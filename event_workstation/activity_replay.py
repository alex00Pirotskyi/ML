"""Read-only check of the exported C model on reserved LP protocol recordings.

Run python -m event_workstation.activity_replay path/to/LP_ACTIVITY.h from
the repository root. This diagnostic has no role in fitting or selection.
"""
import argparse
from collections import defaultdict
import ctypes
import hashlib
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import export_tap_bundle as firmware
from . import activity_events, activity_labels as labels, activity_psd as psd, lp_activity as activity
from .activity_export import _compile
from .activity_training import THRESHOLD

KINDS = ("CONNECTED", "SOFT_LONG_PRESS", "MID_LONG_PRESS", "STRONG_LONG_PRESS", "DRAG_AND_DROP")

HARNESS = """
#include "LP_ACTIVITY.h"
void replay(unsigned n, const uint16_t *raw, float *out) {
    t_core core = {0};
    lp_activity_reset();
    for (unsigned i=0; i<n; i++) {
        for (unsigned c=0; c<3; c++)
            for (unsigned z=0; z<5; z++) core.emg_psd[0][c][z] = *raw++;
        lp_activity_predict_activity(&core, out + 3*i);
    }
}
"""


def compile_replay(header, build):
    firmware.stand_ins(build, firmware.core_dims(psd.RAW))
    shutil.copyfile(header, build / "LP_ACTIVITY.h")
    (build / "replay.c").write_text(HARNESS)
    _compile(build, ["-DLEAN_LITE_HOST", "-I.", "-I", str(firmware.TEMPLATES), "-shared", "-fPIC",
                     "replay.c", "-o", "replay.so", "-lm"])
    run = ctypes.CDLL(str(build / "replay.so")).replay
    run.restype = None
    run.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
                    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    return run


def peak(t, pred, start):
    """Maximum over electrodes and adjacent frame pairs of the lower score in each pair."""
    inside = (t >= start) & (t < start + 800)
    scores, times = pred[inside], t[inside]
    if len(scores) < 2:
        return None
    valid = np.diff(times) <= 65
    if not valid.any():
        return None
    sustained = np.minimum(scores[:-1], scores[1:])[valid]
    return float(np.max(sustained))


def response(t, pred, start):
    value = peak(t, pred, start)
    return None if value is None else value >= THRESHOLD


def sustained_level(t, pred, start):
    """Median strongest electrode per frame in a well-covered 800 ms window."""
    inside = (t >= start) & (t < start + 800)
    times = t[inside]
    if len(times) < 2 or times[0] > start + 150 or times[-1] < start + 650:
        return None
    gaps = np.diff(times)
    if np.any(gaps > 100) or not np.any(gaps <= 65):
        return None
    return float(np.median(pred[inside].max(axis=1)))


def _summarize_levels(levels):
    valid = [v for v in levels if v is not None]
    return dict(sustained_windows=len(valid), sustained_skipped=len(levels) - len(valid),
                sustained_responses=sum(v >= THRESHOLD for v in valid),
                median_level=float(np.median(valid)) if valid else None)


def _covered(t, start, stop):
    """Exclude truncated edges, missing blocks and isolated spectrum pairs."""
    if len(t) < 2 or t[0] - start > 100 or stop - t[-1] > 100:
        return False
    gaps = np.diff(t)
    return bool(np.all(gaps <= 100) and np.any((gaps > 0) & (gaps <= 65)))


def hold_events(times, scores, presses, end):
    """One paired trial per long pointer interval, including misses and censoring."""
    strongest = scores.max(axis=1)
    for j, (down, up) in enumerate(presses):
        if down < 1300 or up - down < 1800:
            continue
        start, stop = down + 500, up - 100
        inside = (times >= start) & (times < stop)
        coverage = None
        if _covered(times[inside], start, stop):
            coverage = float(np.mean(strongest[inside] >= THRESHOLD))
        # Never borrow frames from a new press, or count silence before
        # pointer-up as a successful release. Require the whole follow-up.
        until = presses[j+1][0] if j+1 < len(presses) else end
        delay = None
        post = (times > up) & (times <= up + 500) & (times < until)
        t = times[post]
        observed = until >= up + 500 and _covered(t, up, up + 500)
        if observed:
            quiet = strongest[post] < THRESHOLD
            pair = quiet[1:] & quiet[:-1] & (np.diff(t) > 0) & (np.diff(t) <= 65)
            if pair.any():
                delay = float(t[1:][pair][0] - up)
        yield dict(coverage=coverage, observed=observed, quiet_ms=delay, duration_ms=up-down)


def hold_summary(events):
    valid = [e for e in events if e["coverage"] is not None]
    paired = [e for e in valid if e["observed"]]
    steady = [e for e in paired if e["coverage"] >= .90]
    delays = [e["quiet_ms"] for e in steady if e["quiet_ms"] is not None]
    return dict(events=len(events), usable=len(valid), skipped=len(events)-len(valid),
                steady=sum(e["coverage"] >= .90 for e in valid),
                median_coverage=float(np.median([e["coverage"] for e in valid])) if valid else None,
                longest_ms=max((float(e["duration_ms"]) for e in valid), default=None),
                paired=len(paired), censored=len(valid)-len(paired), steady_paired=len(steady),
                steady_then_quiet=len(delays), still_active=len(steady)-len(delays),
                median_quiet_ms=float(np.median(delays)) if delays else None)


def scale_power(raw, gain):
    """Apply a constant gain in linear power, then re-encode the five bands."""
    power = np.expm1(np.asarray(raw, dtype=float) * (np.log(10.) / 10000.))
    return np.clip(np.rint(10000.*np.log10(1. + power*gain)), 0, 65535).astype(np.uint16)


def _summarize(kinds, windows):
    result = {}
    for kind in kinds:
        records = windows[kind]
        hits = [hit for _, values in records for hit in values]
        valid = [v for v in hits if v is not None]
        count = sum(v >= THRESHOLD for v in valid)
        result[kind] = dict(recordings=len(records), participant_groups=len({p for p, _ in records}),
                            windows=len(valid), skipped=len(hits)-len(valid), responses=count,
                            median_peak=float(np.median(valid)) if valid else None,
                            fraction=count/len(valid) if valid else None)
    return result


def evaluate(header, data=activity.DATA, *, stress=False, records=None):
    # The workstation replays precisely the held-out files from the label cache.
    # A standalone replay instead reconstructs the original research split.
    wanted = None if records is None else {
        r["path"]: r for r in records if r["fold"] == 0 and r["kind"] in KINDS}
    skipped_sources = 0
    onset, late = defaultdict(list), defaultdict(list)
    levels = defaultdict(list)
    episodes = defaultdict(list)
    decisions = defaultdict(list)
    seen = set()
    shifts = defaultdict(list)
    with TemporaryDirectory() as tmp:
        run = compile_replay(header, Path(tmp))
        for kind, path in activity.source_files(data):
            if kind not in KINDS:
                continue
            rel = str(path.relative_to(data))
            if wanted is not None and rel not in wanted:
                continue
            # Deduplicate before filtering the fold, exactly as in auto_label.
            # Some copies have a different participant prefix from the original.
            raw = activity.source_bytes(path)
            digest = hashlib.sha256(raw).hexdigest()
            if wanted is not None and wanted.pop(rel)["sha"] != digest:
                skipped_sources += 1
                continue
            if digest in seen:
                continue
            seen.add(digest)
            person = labels.participant(path)
            if wanted is None and labels.participant_fold(person) != 0:
                continue
            fields = set(psd.RAW) | {"Timestamp", "MonotonicTimeUs", "PointerState", "psd_mean_applied"}
            df = pd.read_csv(io.BytesIO(raw), usecols=fields.__contains__, low_memory=False)
            if kind != "CONNECTED" and "PointerState" not in df:
                skipped_sources += 1
                continue
            if "psd_mean_applied" in df and not pd.to_numeric(df["psd_mean_applied"], errors="coerce").eq(0).all():
                raise ValueError("Expected original log PSD codes for replay: " + path.name)
            t = activity._time_ms(df)
            t = t - t[0]
            codes = psd.codes(df)
            ix = psd.transitions(codes)
            inputs = np.ascontiguousarray(codes[ix])
            scores = np.empty((len(ix), 3), np.float32)
            run(len(ix), inputs, scores)
            if not (np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))):
                raise ValueError("Invalid C activity output on " + path.name)
            if stress:
                # Synthetic stress only. These are not recordings from new placements.
                changed = np.empty_like(scores)
                for gain in (.5, 2.):
                    run(len(ix), scale_power(inputs, gain), changed)
                    shifts[str(gain)].append(abs(changed - scores)[t[ix] >= 1000])
                order = [2, 0, 1]
                run(len(ix), np.ascontiguousarray(inputs[:, order]), changed)
                if not np.array_equal(changed, scores[:, order]):
                    raise ValueError("Electrode permutation changed the relative predictions")
            times = t[ix]
            if kind == "CONNECTED":
                starts = np.arange(1000, t[-1]-800+1, 800)
                holds = starts
            else:
                presses = list(labels.lp.presses(df["PointerState"].to_numpy(), t))
                decisions[kind].extend(activity_events.replay(times, scores, presses, t[-1]))
                episodes[kind].extend(hold_events(times, scores, presses, t[-1]))
                starts = [u-300 for u, d in presses if d-u >= 400 and u >= 1300 and u+500 <= t[-1]]
                holds = [u+1000 for u, d in presses if d-u >= 1800 and u >= 1300 and u+1800 <= t[-1]]
                if holds:
                    late[kind].append((person, [peak(times, scores, start) for start in holds]))
            onset[kind].append((person, [peak(times, scores, start) for start in starts]))
            levels[kind].extend(sustained_level(times, scores, start) for start in holds)
    report = dict(skipped_sources=skipped_sources + len(wanted or {}),
                  header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(), threshold=THRESHOLD,
                  protocol="Fold 0. Two consecutive frames on the same electrode, at most 65 ms apart. "
                           "From -300 to +500 ms around pointer down, or 800 ms at connected rest. "
                           "Late windows cover +1000 to +1800 ms on presses lasting at least 1800 ms. "
                           "For late and rest windows, sustained level is the median of the strongest "
                           "electrode on each frame. Sustained responses meet the threshold on this median. "
                           "Require a pair within 65 ms, samples within 150 ms of both edges and no gap "
                           "over 100 ms. Median level summarizes these window medians. "
                           "First second excluded. Embedded contact checks only. Pointer timing is a proxy.",
                  hold_protocol="Long pointer intervals (>=1.8 s). Steady requires activity >=0.15 on "
                                "any electrode for >=90% of fresh frames from +500 ms to 100 ms before "
                                "pointer-up. Paired trials need 500 ms of follow-up before another press. "
                                "Quiet requires all three below 0.15 twice within 65 ms. Gaps or missing "
                                "edges >100 ms excluded. Delays describe observed quiet pairs after steady "
                                "holds only. This measures PSD response, not physical switch latency.",
                  release_replay=activity_events.report(decisions),
                  hold_groups={k: hold_summary(episodes[k]) for k in KINDS[1:]},
                  groups=_summarize(KINDS, onset), late_groups=_summarize(KINDS[1:], late))
    report["groups"]["CONNECTED"].update(_summarize_levels(levels["CONNECTED"]))
    for kind, group in report["late_groups"].items():
        group.update(_summarize_levels(levels[kind]))
    if stress and shifts:
        report["gain_stress"] = {}
        for key, parts in shifts.items():
            delta = np.concatenate(parts).ravel()
            if not len(delta) or not np.isfinite(delta).all():
                raise ValueError("No valid stress measurements")
            report["gain_stress"][key] = dict(channels=len(delta), mean_absolute_change=float(delta.mean()),
                                              p95_absolute_change=float(np.percentile(delta, 95)))
        report["channel_permutation_exact"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("--stress", action="store_true", help="Replay at half and double power and swap channels")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.header, stress=args.stress), indent=2))
