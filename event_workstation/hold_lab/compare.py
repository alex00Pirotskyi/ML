"""Conditional release comparison on repository PSD recordings with PointerState.

No tap predictions or measured firmware clocks are present. For this benchmark
only, supply PointerState-down as the hypothetical confirmed edge and sample
the most recent available prediction at 225 Hz. Never infer a production tap.
"""
import argparse
from hashlib import sha256
import io
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .. import activity_labels as labels, activity_psd as psd, activity_replay as replay
from .. import lp_activity as activity
from ..activity_contact_replay import _orientation
from .build import build, REFERENCE, VARIANTS
from .handler import compile_handler


def records(data):
    seen = set()
    fields = set(psd.RAW) | {"Timestamp", "MonotonicTimeUs", "PointerState", "psd_mean_applied"}
    for kind, path in activity.source_files(data):
        if kind not in replay.KINDS:
            continue
        src = activity.source_bytes(path)
        key = sha256(src).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        group = labels.participant(path)
        df = pd.read_csv(io.BytesIO(src), usecols=fields.__contains__, low_memory=False)
        if "psd_mean_applied" in df and not pd.to_numeric(df.psd_mean_applied).eq(0).all():
            raise ValueError("Expected original PSD codes")
        t = activity._time_ms(df)
        t -= t[0]
        raw = psd.codes(df)
        ix = psd.transitions(raw)
        events = [] if kind == "CONNECTED" else labels.lp.presses(df.PointerState.to_numpy(), t)
        meta = dict(session=key[:16], person=sha256(group.encode()).hexdigest()[:10],
                    fold=labels.participant_fold(group), effort=kind.split("_")[0],
                    orientation=_orientation(path))
        yield meta, t, ix, np.ascontiguousarray(raw[ix]), events


def cutoff_events(t, events):
    """Index pointer episodes. Leave follow-up censored at the next press."""
    for j, (down, up) in enumerate(events):
        if down < 1300 or up-down < 400 or up >= t[-1]:
            continue
        end = events[j+1][0] if j+1 < len(events) else np.nextafter(t[-1], np.inf)
        yield j, down, up, end


def score_events(t, scores, events, release):
    ticks = np.arange(int(t[-1]*.225)+1) * (1000./225)
    held = np.searchsorted(t, ticks, side="right") - 1
    if held[0] < 0:
        raise ValueError("Expected the first spectrum at time zero")
    # The V3 handler only checks Q20 for valid input. It never initiates.
    values = np.zeros((len(ticks), 4), np.int8)
    values[:, :3] = (scores[held] * np.float32(100)).astype(np.int8)
    for j, down, up, end in cutoff_events(t, events):
        trigger = int(np.searchsorted(ticks, down))
        start = max(0, trigger-20)
        stop = int(np.searchsorted(ticks, end))
        idx, state, reason = release(values[start:stop], trigger-start)
        delta = None if idx < 0 else ticks[start+idx]-up
        available = ticks[stop-1]-up
        row = dict(event=j, down_ms=down, up_ms=up, duration_ms=up-down,
                   follow_ms=available, reason=reason, release_delta_ms=delta,
                   premature=delta is not None and delta < 0,
                   ref_channel=max(0, int(state[:, 0].max())) or None,
                   max_logged_row_age_ms=np.max((ticks-t[held])[trigger:stop]))
        for horizon in (200, 500, 1000):
            # Require full potential follow-up even for already released cases.
            row[f"down_{horizon}"] = (None if available < horizon
                                     else int(delta is None or delta > horizon))
        yield row


def compare(handler, data, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    release = compile_handler(handler)
    events_out, quiet = [], []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        models = {}
        for key in VARIANTS:
            sub = base / key
            sub.mkdir()
            header = REFERENCE
            if key != "V5":
                header = base / (key + ".h")
                header.write_bytes(build(key))
            models[key] = replay.compile_replay(header, sub)
        for meta, t, ix, raw, events in records(data):
            for variant, run in models.items():
                scores = np.empty((len(raw), 3), np.float32)
                run(len(raw), raw, scores)
                if not ((scores >= 0) & (scores <= 1)).all():
                    raise ValueError("Invalid scores")
                if meta["effort"] == "CONNECTED":
                    for ms in np.arange(1000, t[-1]-800+1, 800):
                        peak = replay.peak(t[ix], scores, ms)
                        val = replay.sustained_level(t[ix], scores, ms)
                        quiet.append(dict(meta, variant=variant, start_ms=ms, peak=peak, level=val))
                else:
                    # Preserve the last observed time for right censoring.
                    frames = scores[np.searchsorted(ix, np.arange(len(t)), side="right")-1]
                    for row in score_events(t, frames, events, release):
                        events_out.append(dict(meta, variant=variant, **row))
    table = pd.DataFrame(events_out)
    table.to_csv(folder / "pointer_events.csv", index=False)
    pd.DataFrame(quiet).to_csv(folder / "quiet_windows.csv", index=False)
    summary = []
    for (held_out, effort, variant), group in table.groupby([table.fold.eq(0), "effort", "variant"]):
        after = group.release_delta_ms[group.release_delta_ms >= 0]
        row = dict(split="fold_zero" if held_out else "development", effort=effort,
                   variant=variant, people=group.person.nunique(), trials=len(group),
                   premature=group.premature.sum(), observed_after=len(after),
                   unobserved=group.release_delta_ms.isna().sum(), timeouts=(group.reason == "timeout").sum(),
                   p50_after_ms=after.median(), p95_after_ms=after.quantile(.95))
        for h in (200, 500, 1000):
            values = group[f"down_{h}"]
            row[f"down_{h}"] = values.sum()
            row[f"eligible_{h}"] = values.count()
        summary.append(row)
    pd.DataFrame(summary).to_csv(folder / "pointer_summary.csv", index=False)
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("handler", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--data", default=activity.DATA, type=Path)
    args = cli.parse_args()
    df = compare(args.handler, args.data, args.output)
    print(df.groupby([df.fold.eq(0).rename("fold_zero"), "effort", "variant"]).agg(
        events=("event", "size"), premature=("premature", "sum"),
        unobserved=("release_delta_ms", lambda x: x.isna().sum())))
