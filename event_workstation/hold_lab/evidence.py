"""Trace a V3 release run on an extracted score-only handoff folder."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .handler import compile_handler

SIGNALS = ["lp1", "lp2", "lp3", "tap_q20"]


def trace_files(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    detect = compile_handler(source / "pressure_release_v3.h")
    q = pd.read_csv(source / "samples.csv")
    cases = pd.read_csv(source / "cases.csv").set_index("case", verify_integrity=True)
    if set(cases.index) != set(q.case):
        raise ValueError("Cases and samples do not match")
    rows, traces = [], []
    for key, group in q.groupby("case", sort=False):
        z = group.copy()
        if len(z) != cases.loc[key, "rows"] or not z.sample_index.is_monotonic_increasing:
            raise ValueError("Invalid sample sequence in " + key)
        p = z[SIGNALS].to_numpy()
        taps = np.flatnonzero((p[1:, 3] >= 17) & (p[:-1, 3] >= 17)) + 1
        if not len(taps):
            if cases.loc[key, "replay"] != "no_tap_pair":
                raise ValueError("Start mismatch in " + key)
            continue
        trigger = taps[0]
        idx, state, why = detect(p, trigger)
        t, r = z.press_us.to_numpy(), z.release_us.to_numpy()
        expected = cases.loc[key, "release_vs_cue_us"]
        if not ((idx < 0 and pd.isna(expected)) or (idx >= 0 and r[idx] == expected)):
            raise ValueError("Release mismatch in " + key)
        body = (t >= max(t[trigger] + 200000, 300000)) & (r < -200000)
        row = dict(case=key, ref=state[:, 0].max() or None, reason=why, last_observation_us=r[-1])
        ranked = np.flatnonzero(state[:, 0] > 0)
        row["guard_us"] = t[ranked[0]] if len(ranked) else None
        for label, mask in (("body", body), ("pre_cue", r < 0)):
            valid = (state[:, 0] > 0) & mask
            for n, name in enumerate(("clear", "weak", "below"), start=2):
                row[f"max_{name}_{label}"] = state[valid, n].max() if valid.any() else None
                row[name+"_end"] = state[idx, n]
        # The V3 counters stop after the first release. Later scores are
        # retained only to inspect rebounds, with counters set to -1.
        z[["ref", "age", "clear", "weak", "below", "reason_code"]] = state
        rows.append(row)
        traces.append(z)
    if not rows:
        raise ValueError("No qualifying TAP starts")
    result = cases.join(pd.DataFrame(rows).set_index("case"))
    result.to_csv(output / "event_review.csv")
    pd.concat(traces).to_csv(output / "handler_trace.csv.gz", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frame = trace_files(args.evidence, args.output)
    print(frame.groupby(["intensity", "replay"]).size())
