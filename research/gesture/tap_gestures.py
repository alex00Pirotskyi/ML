"""Host twin of firmware/tap_gestures.h: the tap rule, counted in model runs only (no clock, 2026-12-02).

  tap      the mean of the last `window` scores (TG_WINDOW_RUNS, 4 model runs) reaches `fire` (TG_FIRE_Q20)
  re-arm   after a tap, the mean must fall below `rearm` (TG_REARM_Q20, 0.50) before the next tap can come
  next     a tap within `second_runs` runs of the last one (TG_SECOND_RUNS, 120, ~0.5 s at 225 runs a second) needs
           only `second` (TG_SECOND_Q20, FIRE - 0.15): the 2nd tap of a double and the taps of a fast series score
           a little lower than a first tap
Every tap is one TG_TAP (one click); the host forms double clicks from two clicks. Nothing else: no dip, no time
windows, no lockout, no pending tap (the rule of before, with all of those and a ms clock: tap_gestures_v1.py).

State().step()  straight port of tg_update(), one model run at a time (the reference; bit-exact with the C)
simulate()      vectorised twin for long replays: the same taps

Scores and thresholds share one scale: Q20 levels (0..20) for device logs and C parity, floats for probabilities
(Config.scaled). Before the first `window` runs of a stream the missing scores count as 0, as in the C after
tg_reset().
"""
from dataclasses import dataclass, replace

import numpy as np

NONE, TAP, DOUBLE_TAP = 0, 1, 2        # DOUBLE_TAP: never returned any more (kept for code that names it)
SINCE_MAX = 0xFFFF                     # tg_state_t.since: runs since the last tap, stops here (uint16)


@dataclass(frozen=True)
class Config:
    fire: float = 17            # TG_FIRE_Q20: a tap (0.85)
    second: float = 14          # TG_SECOND_Q20: a tap within second_runs runs of the last one (0.70)
    rearm: float = 10           # TG_REARM_Q20: the mean falls below this between two taps (0.50)
    second_runs: int = 120      # TG_SECOND_RUNS (0: every tap needs fire)
    window: int = 4             # TG_WINDOW_RUNS: the mean of this many model runs

    def __post_init__(self):
        assert 0 < self.rearm < self.second <= self.fire, "0 < rearm < second <= fire"
        assert 1 <= self.window <= 32 and int(self.window) == self.window, "window: 1..32 runs"
        assert 0 <= self.second_runs < SINCE_MAX and int(self.second_runs) == self.second_runs

    def scaled(self, scale):
        """the same rule on another score scale (e.g. 1/20 for probabilities)"""
        return replace(self, fire=self.fire * scale, second=self.second * scale, rearm=self.rearm * scale)


FIRMWARE = Config()


class State:
    def __init__(self, cfg=FIRMWARE):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.ring = [0] * self.cfg.window
        self.i = 0
        self.armed = True
        self.since = SINCE_MAX

    def step(self, q):
        c = self.cfg
        self.ring[self.i] = q                              # the last `window` scores
        self.i = (self.i + 1) % c.window
        total = sum(self.ring)
        if self.since < SINCE_MAX:
            self.since += 1
        if not self.armed and total < c.rearm * c.window:   # the score fell back: ready for the next tap
            self.armed = True
        thr = c.second if self.since <= c.second_runs else c.fire
        if self.armed and total >= thr * c.window:
            self.armed = False
            self.since = 0
            return TAP
        return NONE


def step_all(q, cfg=FIRMWARE):
    """reference: the run indices of the taps, from step()"""
    s = State(cfg)
    return [i for i, x in enumerate(q) if s.step(x) == TAP]


def window_sums(q, window):
    """per run: the sum of the last `window` scores (zeros before the stream)"""
    q = np.asarray(q)
    q = q.astype(np.int64) if np.issubdtype(q.dtype, np.integer) else q.astype(np.float64)
    c = np.cumsum(np.r_[np.zeros(window, q.dtype), q])
    return c[window:] - c[:-window]


def simulate(q, cfg=FIRMWARE):
    """the run indices of the taps, exactly as step_all() (event-driven: only the runs near a tap are looked at)"""
    w = cfg.window
    s = window_sums(q, w)
    hi = np.flatnonzero(s >= cfg.fire * w)
    hi2 = np.flatnonzero(s >= cfg.second * w) if cfg.second_runs > 0 else hi
    lo = np.flatnonzero(s < cfg.rearm * w)
    taps, pos, last = [], 0, None
    while True:
        k = np.searchsorted(hi, pos)
        f = int(hi[k]) if k < len(hi) else None
        if last is not None and cfg.second_runs > 0:      # right after a tap the lower threshold counts
            k2 = np.searchsorted(hi2, pos)
            if k2 < len(hi2) and hi2[k2] - last <= cfg.second_runs and (f is None or hi2[k2] < f):
                f = int(hi2[k2])
        if f is None:
            break
        taps.append(f)
        last = f
        k = np.searchsorted(lo, f + 1)                     # re-armed where the mean first falls below rearm
        if k >= len(lo):
            break
        pos = int(lo[k])
    return np.asarray(taps, np.int64)
