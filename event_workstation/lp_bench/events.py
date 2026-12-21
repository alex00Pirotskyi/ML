"""Replay one handler update per recorded row. No synthesized contact labels."""
import argparse
import ctypes
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

HANDLER = "d902752caf34e770723a3008320ffc689f22899c01b740cec3df15c9059f1687"
REASONS = ("none", "guard", "firm drop", "transfer", "clear", "quiet",
           "gradual", "timeout", "invalid", "cancel")
SCORES = [f"MuscleActivity{i}Percent" for i in range(1, 4)] + ["TapQ20OrLegacyRaw"]


def compile_handler(path):
    src = Path(path).read_bytes()
    if sha256(src).hexdigest() != HANDLER:
        raise ValueError("Expected the original pressure_release_v6.h")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "pressure_release_v6.h").write_bytes(src)
        (root / "replay.c").write_bytes(Path(__file__).with_name("replay.c").read_bytes())
        subprocess.run(["cc", "-std=c99", "-Wall", "-Werror", "-O2", "-fPIC", "-shared",
                        "-DMUDRA_LP_UPDATE_HZ=150", "replay.c", "-o", "replay.so"],
                       cwd=root, check=True)
        replay = ctypes.CDLL(str(root / "replay.so")).replay
        replay.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(np.int8, ndim=2, flags="C_CONTIGUOUS"),
                           ctypes.c_int, np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")]
        replay.restype = ctypes.c_int

    def run(rows, start):
        rows = np.asarray(rows)
        if (rows.ndim != 2 or rows.shape[1] != 4 or not 0 <= start < len(rows)
                or not np.issubdtype(rows.dtype, np.integer)
                or not np.all((rows >= 0) & (rows <= [100, 100, 100, 20]))):
            raise ValueError("Invalid trigger or scores. Expected three percentages and TAP Q20.")
        counts = np.zeros(rows.shape, np.uint8)
        pos = replay(len(rows), np.ascontiguousarray(rows, np.int8), int(start), counts)
        return pos, counts
    return run


def outcomes(delta, started):
    if not started:
        return "missed start"
    if delta is None:
        return "unreleased"
    if delta < -300:
        return "early"
    return "late" if delta > 400 else "in window"


def tap_start(tap):
    hits = np.asarray(tap) >= 17
    starts = np.flatnonzero(hits[1:] & hits[:-1])
    return int(starts[0]+1) if len(starts) else None


def event(run, rows, ms, duration, start):
    """ms is relative to the release reference (cue or pointer), never BLE frequency."""
    if len(rows) != len(ms) or not len(rows) or not np.isfinite(ms).all() or (np.diff(ms) < 0).any():
        raise ValueError("Invalid event clock")
    pos, counts = (-1, np.zeros(rows.shape, np.uint8)) if start is None else run(rows, start)
    mid = np.sort(rows[:, :3], axis=1)[:, 1]
    support = mid >= 25
    def fraction(a, b):
        window = support[(ms >= a) & (ms < b)]
        return None if not len(window) else float(window.mean())
    delta = float(ms[pos]) if pos >= 0 else None
    outcome = outcomes(delta, start is not None)
    item = dict(outcome=outcome, start_ms=None if start is None else float(ms[start]+duration),
                delay_ms=delta, reason=REASONS[counts[pos, 3]] if pos >= 0 else "none",
                ch1=None, ch2=None, ch3=None, support=fraction(300-duration, -300),
                after_150_250=fraction(150, 250), after_400_750=fraction(400, 750),
                peak_tap=int(rows[:, 3].max()), rows=len(ms), follow_ms=float(ms[-1]),
                worst_gap_ms=float(np.diff(ms).max(initial=0)), fast_patterns=None,
                median_below30_ms=None, before_gap_ms=None)
    if pos >= 0:
        item.update(zip(["ch1", "ch2", "ch3"], map(int, rows[pos, :3])))
        if counts[pos, 1] >= 4:
            item["fast_patterns"] = len(np.unique(rows[pos-3:pos+1, :3], axis=0))
    below = np.flatnonzero((ms >= -100) & (mid < 30))
    if len(below):
        i = below[0]
        item["median_below30_ms"] = float(ms[i])
        if i:
            item["before_gap_ms"] = float(ms[i] - ms[i-1])
    return item, counts


def recorded(path, name, run):
    with ZipFile(path) as archive:
        trials = pd.read_csv(archive.open("trials.csv"))
        samples = pd.read_csv(archive.open("samples.csv"))
    if set(samples.CueIndex[samples.CueIndex >= 0]) != set(range(len(trials))):
        raise ValueError("Expected one ordered trial for each cue")
    for cue, trial in trials.iterrows():
        sub = samples[samples.CueIndex == cue]
        if sub.TargetReleaseUs.nunique() != 1 or sub.TargetPressUs.nunique() != 1:
            raise ValueError("Cue times changed during a trial")
        duration = 1000. * trial.target_hold_seconds
        if not ((sub.TargetReleaseUs-sub.TargetPressUs) == duration*1000).all():
            raise ValueError("Trial duration and cue times disagree")
        ms = ((sub.ExerciseElapsedUs-sub.TargetReleaseUs)/1000.).to_numpy()
        rows = sub[SCORES].to_numpy()
        start = tap_start(rows[:, 3])
        item, counts = event(run, rows, ms, duration, start)
        trace = pd.DataFrame(np.column_stack([rows, counts]),
                             columns=["ch1","ch2","ch3","tap","firm","fast","fade","reason"])
        trace.insert(0, "ms", ms)
        item.update(session=name, trial=f"{name}{cue+1:02}", effort=trial.intensity,
                    motion=trial.motion_context, orientation=trial.orientation,
                    seconds=duration/1000., direction=trial.get("direction", ""))
        trace.insert(0, "trial", item["trial"])
        yield item, trace


def summary(table, by):
    records = []
    for values, sub in table.groupby(by, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        counts = sub.outcome.value_counts()
        d = sub.loc[sub.outcome.isin(["in window", "late"]), "delay_ms"].dropna()
        records.append(dict(zip(by, values), trials=len(sub), starts=len(sub)-counts.get("missed start", 0),
                            missed=counts.get("missed start", 0), early=counts.get("early", 0),
                            unreleased=counts.get("unreleased", 0), over400=counts.get("late", 0),
                            in_window=counts.get("in window", 0), timed=len(d),
                            median_ms=d.median(), p90_ms=d.quantile(.9), worst_ms=d.max(),
                            support=sub.support.mean(), after_150_250=sub.after_150_250.mean(),
                            after_400_750=sub.after_400_750.mean()))
    return pd.DataFrame(records)


def save(table, folder):
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder/"events.csv", index=False)
    for groups in (["group"], ["group","effort"], ["group","seconds"],
                   ["group","motion"], ["group","motion","effort","seconds"]):
        summary(table, groups).to_csv(folder/("_".join(groups)+".csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handler", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--session", action="append", required=True, nargs=3,
                        metavar=("NAME", "GROUP", "ZIP"))
    args = parser.parse_args()
    run = compile_handler(args.handler)
    items, traces = [], []
    for name, group, path in args.session:
        if not name.isalnum() or not group.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Use simple session and group names")
        for item, trace in recorded(path, name, run):
            items.append(dict(item, group=group))
            traces.append(trace)
    table = pd.DataFrame(items)
    if not table.trial.is_unique:
        raise ValueError("Use a unique name per session")
    save(table, args.output)
    pd.concat(traces).to_csv(args.output/"trace.csv.gz", index=False)
    print(summary(table, ["group","motion"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
