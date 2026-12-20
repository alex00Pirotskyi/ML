"""firmware/tap_gestures.h vs tap_gestures.py: compiles the C (windows of 1 / 3 / 4 / 6 runs, the next-tap window on
and off, three threshold sets) and checks that the C, the Python step-by-step port and the event-driven twin give
the same taps on synthetic score streams (bursts, wobbles, long holds), plus hand cases that pin the rule: the mean of
the last TG_WINDOW_RUNS scores, the re-arm below TG_REARM_Q20, the lower TG_SECOND_Q20 within TG_SECOND_RUNS runs of
a tap; model runs only, no clock.

    python research/gesture/test_tap_gestures.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tap_gestures as TG  # noqa: E402

HARNESS = r"""
#include <stdio.h>
#include "tap_gestures.h"
int main(void) {
    tg_state_t s; unsigned q; long i = 0;
    tg_reset(&s);
    while (scanf("%u", &q) == 1) {
        if (tg_update(&s, (uint8_t) q) == TG_TAP) printf("%ld\n", i);
        i++;
    }
    return 0;
}
"""

BUILDS = [TG.Config(window=w, second_runs=r, fire=f, second=s, rearm=a)
          for w in (1, 3, 4, 6) for r in (0, 120) for f, s, a in ((17, 14, 10), (18, 15, 10), (12, 9, 5))]


def build(tmp, cfg):
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    assert cc, "no C compiler"
    src = tmp / "harness.c"
    src.write_text(HARNESS)
    exe = tmp / f"h_{cfg.window}_{cfg.second_runs}_{int(cfg.fire)}_{int(cfg.second)}_{int(cfg.rearm)}"
    subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", "-Wconversion",
                    f"-I{HERE / 'firmware'}", f"-DTG_WINDOW_RUNS={cfg.window}u", f"-DTG_SECOND_RUNS={cfg.second_runs}u",
                    f"-DTG_FIRE_Q20={int(cfg.fire)}u", f"-DTG_SECOND_Q20={int(cfg.second)}u",
                    f"-DTG_REARM_Q20={int(cfg.rearm)}u", str(src), "-o", str(exe)], check=True)
    return exe


def c_taps(exe, q):
    out = subprocess.run([str(exe)], input="\n".join(str(int(v)) for v in q) + "\n", capture_output=True, text=True,
                         check=True).stdout.split()
    return [int(v) for v in out]


def runs(spec):
    """[(n model runs, q)] -> the score stream"""
    return np.concatenate([np.full(n, v, int) for n, v in spec])


def taps(spec, cfg=TG.FIRMWARE):
    q = runs(spec)
    ref = TG.step_all(q, cfg)
    assert TG.simulate(q, cfg).tolist() == ref
    return ref


def hand_cases():
    F = TG.FIRMWARE                                    # 0.85 / 0.70 within 120 runs / re-arm below 0.50, 4 runs
    assert (F.fire, F.second, F.second_runs, F.rearm, F.window) == (17, 14, 120, 10, 4)
    # one tap: reported on the 4th run at 20 (the mean of 4 reaches 0.85 there), once however long it is held
    assert taps([(20, 0), (10, 20), (200, 0)]) == [23]
    assert taps([(20, 0), (300, 20), (200, 0)]) == [23]
    # a short excursion is no tap: 3 runs at 1.00 are a mean of 0.75
    assert taps([(20, 0), (3, 20), (200, 0)]) == []
    # the mean, not every run: 1.00 1.00 1.00 0.45 is a mean of 0.86 (the rule of before needed all 4 at FIRE)
    assert taps([(20, 0), (3, 20), (1, 8), (200, 0)]) == [23]       # 68 of 80: 0.85 exactly counts
    assert taps([(20, 0), (3, 20), (1, 7), (200, 0)]) == []         # 67 of 80 does not
    # a bump of 0.80 is no first tap
    assert taps([(20, 0), (10, 16), (200, 0)]) == []
    # double tap ~250 ms apart: the 2nd bump of 0.75 counts (within 120 runs of the 1st, it needs only 0.70)
    assert taps([(20, 0), (10, 20), (46, 0), (10, 15), (200, 0)]) == [23, 79]
    # the same bump 1 s later is no tap (it needs 0.85 again)
    assert taps([(20, 0), (10, 20), (216, 0), (10, 15), (200, 0)]) == [23]
    assert taps([(20, 0), (10, 20), (100, 0), (10, 15), (200, 0)], TG.Config(second_runs=0)) == [23]   # off
    # no 2nd tap without the score falling back: it stays at 0.60 (mean >= 0.50) between the bumps
    assert taps([(20, 0), (10, 20), (46, 12), (10, 20), (200, 0)]) == [23]
    assert taps([(20, 0), (10, 20), (46, 9), (10, 20), (200, 0)]) == [23, 77]   # 0.45: re-armed; 9 9 20 20 >= 0.70
    # re-arm needs the mean below 0.50: exactly 0.50 is not
    assert taps([(20, 0), (10, 20), (46, 10), (10, 20), (200, 0)]) == [23]
    # fast series, a tap every 56 runs (~250 ms), every 2nd one only 0.75: all 5 count (a bump of 1.00 right after
    # a tap is a tap on its 3rd run: 0 + 3 x 20 >= 4 x 14)
    series = [(20, 0)] + [x for k in range(5) for x in ((10, 20 if k % 2 == 0 else 15), (46, 0))] + [(200, 0)]
    assert taps(series) == [23, 79, 134, 191, 246]
    # before the stream filled the window, the missing runs count as 0
    assert taps([(3, 20), (200, 0)], TG.Config(fire=12, second=9, rearm=5)) == [2]       # 60 >= 4 x 12 + 12
    assert taps([(3, 20), (200, 0)]) == []


def main():
    hand_cases()
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        exes = [(cfg, build(tmp, cfg)) for cfg in BUILDS]
        n_taps = 0
        for k in range(120):
            n = int(rng.integers(50, 3000))
            q = np.zeros(n, int)
            for _ in range(int(rng.integers(1, 60))):
                a = int(rng.integers(0, n)); L = int(rng.integers(1, 80))
                q[a:a + L] = np.maximum(q[a:a + L], rng.integers(0, 21, size=len(q[a:a + L])))
            if k % 4 == 0:                                  # smooth bumps: taps, bounces, long holds
                q = np.clip(np.round(np.convolve(q, np.ones(5) / 5, "same")), 0, 20).astype(int)
            for cfg, exe in exes:
                ref = TG.step_all(q, cfg)
                assert c_taps(exe, q) == ref, f"C vs Python {cfg} case {k}"
                assert TG.simulate(q, cfg).tolist() == ref, f"event-driven twin {cfg} case {k}"
                n_taps += len(ref)
    print(f"TAP_GESTURES_OK hand cases + 120 random streams x {len(BUILDS)} builds, {n_taps} taps identical in C and "
          "Python")


if __name__ == "__main__":
    main()
