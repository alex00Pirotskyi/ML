"""Same-input comparison on the reserved raw PSD recordings, independent of TAP."""
import argparse
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import activity_labels as labels, activity_psd as psd, activity_replay, lp_activity
from .events import compile_handler, event, save, summary

V5 = "c3d845f947c9966400fd21cc8c9ef832a5062af27f0bc4b00714d3706db6ef33"
V6 = "ec5647e13723afcbce983e2b3056fd7f4f76c664d66f264c3531e54a2bed0694"
REFERENCE = Path(lp_activity.__file__).parent / "reference" / "LP_ACTIVITY.h"


def models(root, v5, v6=REFERENCE):
    result = {}
    for name, header, digest in (("V5", v5, V5), ("V6", v6, V6)):
        if sha256(Path(header).read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong reference model " + name)
        build = root / name
        build.mkdir()
        result[name] = activity_replay.compile_replay(Path(header), build)
    return result


def predict(fn, codes):
    y = np.empty((len(codes), 3), np.float32)
    fn(len(codes), np.ascontiguousarray(codes, dtype=np.uint16), y)
    if not np.all((y >= 0) & (y <= 1)):
        raise ValueError("Invalid compiled model output")
    return (y * np.float32(100)).astype(np.int8)


def recordings(folder):
    seen = set()
    fields = set(psd.RAW) | {"Timestamp", "MonotonicTimeUs", "PointerState", "psd_mean_applied"}
    for kind, path in lp_activity.source_files(folder):
        if kind not in activity_replay.KINDS:
            continue
        data = lp_activity.source_bytes(path)
        key = sha256(data).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        user = labels.participant(path)
        if labels.participant_fold(user) != 0:
            continue
        df = pd.read_csv(io.BytesIO(data), usecols=fields.__contains__, low_memory=False)
        if "psd_mean_applied" in df and not df.psd_mean_applied.eq(0).all():
            raise ValueError("Expected original log PSD")
        t = lp_activity._time_ms(df)
        t -= t[0]
        codes = psd.codes(df)
        idx = psd.transitions(codes)
        presses = [] if kind == "CONNECTED" else labels.lp.presses(df.PointerState.to_numpy(), t)
        yield key[:16], sha256(user.encode()).hexdigest()[:10], kind, t, idx, codes[idx], presses


def proxy(run, stream, t, times, presses):
    # Hold the latest recorded PSD causally between nominal 150 Hz ticks.
    ticks = np.arange(int(t[-1] * .15)+1) * (1000./150.)
    ix = np.searchsorted(times, ticks, side="right")-1
    if ix.min() < 0:
        raise ValueError("Recording must begin with a spectrum")
    rows = np.zeros((len(ticks), 4), np.int8)
    rows[:, :3] = stream[ix]
    for j, (down, up) in enumerate(presses):
        if down < 1300 or up-down < 400 or up >= t[-1]:
            continue
        end = presses[j+1][0] if j+1 < len(presses) else np.inf
        start = int(np.searchsorted(ticks, down))
        stop = int(np.searchsorted(ticks, end))
        first = max(0, start-20)
        record, _ = event(run, rows[first:stop], ticks[first:stop]-up, up-down, start-first)
        age = ticks[start:stop]-times[ix[start:stop]]
        record.update(index=j, seconds=(up-down)/1000., max_age_ms=float(age.max()),
                      before_pointer=record["delay_ms"] is not None and record["delay_ms"] < 0)
        yield record


def evaluate(folder, bank, run, output):
    measurements, quiet = [], []
    for key, person, kind, t, idx, codes, presses in recordings(folder):
        for name, fn in bank.items():
            scores = predict(fn, codes)
            if kind == "CONNECTED":
                for start in np.arange(1000, t[-1]-799, 800):
                    inside = (t[idx] >= start) & (t[idx] < start+800)
                    if inside.any():
                        levels = np.sort(scores[inside], axis=1)
                        quiet.append(dict(group=name, session=key, start_ms=start,
                                          peak=int(levels[:, 2].max()),
                                          pair_peak=int(levels[:, 1].max())))
                continue
            for record in proxy(run, scores, t, t[idx], presses):
                measurements.append(dict(group=name, session=key, wearer=person, start_source="pointer",
                                          trial=f"{key}-{record['index']}", motion="unspecified",
                                          effort=kind.split("_")[0].title(), **record))
    tab = pd.DataFrame(measurements)
    if tab.empty or not (tab.groupby("trial").group.nunique() == len(bank)).all():
        raise ValueError("Missing paired trials")
    # Bin duration without treating each unique measured duration as a protocol.
    tab["duration_ms"] = tab.seconds * 1000
    tab["seconds"] = pd.cut(tab.seconds, [0, 2, 4, np.inf], labels=["<=2","2-4",">4"]).astype(str)
    save(tab, output)
    pd.DataFrame(quiet).to_csv(output / "quiet.csv", index=False)
    print(summary(tab, ["group", "effort"]).round(3).to_string(index=False))
    print("Trials with stale PSD (>100 ms)", int((tab.max_age_ms > 100).sum() / len(bank)))
    return tab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("handler", type=Path)
    p.add_argument("v5", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=lp_activity.DATA)
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        evaluate(args.data, models(Path(tmp), args.v5), compile_handler(args.handler), args.output)


if __name__ == "__main__":
    main()
