"""Make a randomized, matched bench schedule. This file contains prompts only."""
import argparse
import csv
from pathlib import Path
import random


def schedule(seed):
    rng = random.Random(seed)
    blocks = []
    for motion in ("swipe", "wrist"):
        for effort in ("soft", "mid", "strong"):
            for orientation in ("horizontal", "vertical", "reverse"):
                trials = [("hold through movement", 3, -350),
                          ("release while moving", 3, 350),
                          ("already apart", 3, 350)]
                rng.shuffle(trials)
                blocks.append([(motion, effort, orientation, *t) for t in trials])
    for effort, seconds in [("soft",5), ("soft",20), ("soft",60), ("mid",30), ("strong",5)]:
        for orientation in ("horizontal", "vertical", "reverse"):
            blocks.append([("still",effort,orientation,"stationary release",seconds,0)])
    rng.shuffle(blocks)
    for i, block in enumerate(blocks, 1):
        for motion, effort, orientation, condition, seconds, stop in block:
            yield dict(block=i, motion=motion, matched_effort=effort, orientation=orientation,
                       condition=condition, scheduled_seconds=seconds,
                       motion_stop_vs_cue_ms=stop if motion!="still" else "",
                       rest_after_s=5 if effort=="soft" else 3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(schedule(args.seed))
    with args.output.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, rows[0])
        writer.writeheader()
        writer.writerows(rows)
