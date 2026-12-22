"""Score-only check with the pinned, external V6 handler. Never imported by training."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def check(path, prefix, replay):
    from lp_bench.events import SCORES, tap_start, event

    with ZipFile(path) as archive:

        def csv(test):
            (name,) = [k for k in archive.namelist() if test(k)]
            return pd.read_csv(archive.open(name))

        samples = csv(lambda k: k.endswith("samples.csv") or ("LeftHand" in k and k.endswith(".csv")))
        trials = csv(lambda k: k.endswith("trials.csv"))
    for i, trial in trials.iterrows():
        sub = samples[samples.CueIndex == i]
        ms = ((sub.ExerciseElapsedUs - sub.TargetReleaseUs) / 1000.0).to_numpy()
        duration = trial.target_hold_seconds * 1000.0
        scores = sub[SCORES].to_numpy(dtype=int)
        result, _ = event(replay, scores, ms, duration, tap_start(scores[:, 3]))
        hold = scores[(ms > 300 - duration) & (ms < -300), :3]
        yield dict(
            trial=f"{prefix}{i+1:02}",
            effort=trial.intensity,
            motion=trial.motion_context,
            outcome=result["outcome"],
            delta_ms=result["delay_ms"],
            seconds=duration / 1000.0,
            plateau=np.isin(np.median(hold, axis=1), [39, 40]).mean(),
            decision=[result[f"ch{k}"] for k in (1, 2, 3)],
            ch2_median=np.median(hold[:, 1]),
            ch2_post=np.median(scores[(ms >= 400) & (ms < 750), 1]),
        )


if __name__ == "__main__":
    from lp_bench.events import compile_handler

    p = argparse.ArgumentParser()
    p.add_argument("handler", type=Path)
    p.add_argument("stationary", type=Path)
    p.add_argument("motion", type=Path)
    args = p.parse_args()
    run = compile_handler(args.handler)
    for name, path in [("C", args.stationary), ("M", args.motion)]:
        data = pd.DataFrame(check(path, name, run))
        print(name, Counter(data.outcome))
        print(data.groupby("effort").plateau.mean())
        print(data[data.trial.isin(["C02", "C07", "C12", "C15", "M05", "M14"])].to_string(index=False))
