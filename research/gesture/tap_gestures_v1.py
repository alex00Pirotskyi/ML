"""The tap rule up to 2026-12-02 (kept for the research scripts that used it; the firmware now runs the simpler rule
of tap_gestures.py): host twin of that firmware/tap_gestures.h (single / double tap decision on the TAP score).

step()     straight port of tg_update(), one sample at a time (the reference; bit-exact with the C).
simulate() event-driven version for long replays: same events, it only walks the samples near onsets.

Evidence (TG_CONFIRM_RUNS, confirm_runs): a threshold counts as reached only when the score has been at or above
it on confirm_runs samples (model runs) in a row: 4 runs, about 18 ms of signal at 225 Hz, like the labels (a block
of rows at the tap's top, never one sample). Counted in runs, not ms: no clock involved (on 2026-11-30 the 13 ms
hold of before never completed on the device). It holds for the tap (TG_FIRE_Q20) and for the 2nd tap of a double
(TG_SECOND_Q20); the dip, the windows and the refractory work as before (in ms), on the runs that complete the
evidence. confirm_runs 1: one sample, the rising edge of before 2026-11-30 (exactly).

Scores and thresholds share one scale: Q20 integers for device logs and C parity, floats for Python model
probabilities. Times are milliseconds (the C uses uint32 ms; the twin uses floats, the same for t < 2^32).
"""
from dataclasses import dataclass, replace

import numpy as np

NONE, TAP, DOUBLE_TAP = 0, 1, 2
IDLE, PENDING, LOCKOUT = 0, 1, 2


@dataclass(frozen=True)
class Config:
    fire: float = 18            # TG_FIRE_Q20 (0.90; 17 = 0.85 before 2026-11-26)
    second: float = 15          # TG_SECOND_Q20 (0.75; 12 = 0.60 before 2026-11-26)
    dip: float = 4              # TG_DIP_Q20
    min_gap_ms: float = 150     # TG_MIN_GAP_MS
    window_ms: float = 400      # TG_WINDOW_MS
    lockout_ms: float = 300     # TG_LOCKOUT_MS
    immediate: bool = False     # TG_REPORT_TAP_IMMEDIATELY
    chain: bool = False         # TG_CHAIN_TAPS (immediate mode only): every tap re-arms the window, no lockout
    confirm_runs: int = 4       # TG_CONFIRM_RUNS: model runs in a row at / above the threshold (1: one sample)

    def __post_init__(self):
        assert not (self.chain and not self.immediate), "chain needs immediate reporting"
        assert self.dip < self.second <= self.fire, "dip < second <= fire"
        assert 1 <= self.confirm_runs <= 255 and int(self.confirm_runs) == self.confirm_runs

    def scaled(self, scale):
        """Same rule on another score scale (e.g. 1/20 for probabilities)."""
        return replace(self, fire=self.fire * scale, second=self.second * scale, dip=self.dip * scale)


FIRMWARE = Config()


class State:
    def __init__(self, cfg, now_ms=0.0):
        self.cfg = cfg
        self.reset(now_ms)

    def reset(self, now_ms=0.0):
        self.state, self.prev_ok, self.dipped = IDLE, False, False
        self.n_fire = self.n_second = 0
        self.t_first = now_ms
        self.t_last = now_ms - self.cfg.lockout_ms - self.cfg.min_gap_ms

    def cancel(self):
        if self.state == PENDING:
            self.state = IDLE

    def step(self, q, now):
        c = self.cfg; ev = NONE
        runs = c.confirm_runs                 # evidence: runs in a row at / above each threshold (counts stop there)
        self.n_fire = min(self.n_fire + 1, runs) if q >= c.fire else 0
        self.n_second = min(self.n_second + 1, runs) if q >= c.second else 0
        fire_ok = self.n_fire >= runs
        second_ok = self.n_second >= runs
        rising = fire_ok and not self.prev_ok
        self.prev_ok = fire_ok
        if self.state == PENDING:
            dt = now - self.t_first
            if q < c.dip:
                self.dipped = True
            if c.min_gap_ms <= dt <= c.window_ms and self.dipped and second_ok:
                if c.chain:
                    self.t_first, self.t_last, self.dipped = now, now, False
                else:
                    self.state, self.t_last = LOCKOUT, now
                return DOUBLE_TAP
            if dt <= c.window_ms:
                return NONE
            self.state = IDLE
            if not c.immediate:
                ev = TAP
        if self.state == LOCKOUT:
            if now - self.t_last < c.lockout_ms:
                return NONE
            self.state = IDLE
        if rising and now - self.t_last >= c.min_gap_ms:
            self.state, self.t_first, self.t_last, self.dipped = PENDING, now, now, False
            if c.immediate:
                ev = TAP
        return ev


def step_all(q, t, cfg):
    """Reference: [(sample index, event)] from step()."""
    s = State(cfg, float(t[0]) if len(t) else 0.0)
    out = []
    for i, (qq, tt) in enumerate(zip(q, t)):
        e = s.step(qq, float(tt))
        if e:
            out.append((i, e))
    return out


def held(q, level, runs):
    """per sample: the score has been >= level on this sample and the runs - 1 before it"""
    hi = np.asarray(q) >= level
    if runs <= 1 or not len(hi):
        return hi
    idx = np.arange(len(hi))
    start = np.maximum.accumulate(np.where(hi & ~np.r_[False, hi[:-1]], idx, 0))
    return hi & (idx - start + 1 >= runs)


def evidence(q, t, cfg):
    """The score stream the one-sample rule sees: >= fire where the score was >= fire on confirm_runs runs in a
    row, second where it was >= second that long (not fire), the score itself where it is below the dip, the dip
    elsewhere. The 1-sample machine on it gives exactly the events of step() with confirm_runs on q."""
    q = np.asarray(q)
    if cfg.confirm_runs <= 1:
        return q
    f_ok, s_ok = held(q, cfg.fire, cfg.confirm_runs), held(q, cfg.second, cfg.confirm_runs)
    v = np.where(q < cfg.dip, q, cfg.dip).astype(np.float64)
    v = np.where(s_ok, cfg.second, v)
    return np.where(f_ok, np.maximum(q, cfg.fire), v)


def simulate(q, t, cfg, flush=True):
    """Event-driven twin of step_all(). Returns gestures and [(sample index, event)] exactly as step_all().
    Deferred mode: gestures are (kind, t_first, t_second), kind TAP or DOUBLE_TAP (t_second = NaN for TAP);
    flush: a tap still pending at the end of the stream is returned as a TAP (not reported by step_all).
    Immediate mode: one gesture (kind, t, NaN) per reported event (TAP, DOUBLE_TAP), i.e. one per click.
    Times are those of the samples that complete the evidence (the confirm_runs-th run at / above it)."""
    q = evidence(q, t, cfg)
    if cfg.immediate:
        return _simulate_immediate(q, t, cfg)
    q = np.asarray(q); t = np.asarray(t, np.float64); n = len(q)
    if not n:
        return [], []
    rising = np.flatnonzero((q >= cfg.fire) & (np.r_[0, q[:-1]] < cfg.fire))
    gestures, events = [], []
    t_last = t[0] - cfg.lockout_ms - cfg.min_gap_ms
    pos = 0                                   # first sample index the idle search may use
    while True:
        k = np.searchsorted(rising, pos)
        while k < len(rising) and t[rising[k]] - t_last < cfg.min_gap_ms:
            k += 1
        if k >= len(rising):
            break
        r = rising[k]; t_first = t[r]; t_last = t_first; dipped = False
        j = r + 1; done = False
        while j < n:
            dt = t[j] - t_first
            if q[j] < cfg.dip:
                dipped = True
            if cfg.min_gap_ms <= dt <= cfg.window_ms and dipped and q[j] >= cfg.second:
                gestures.append((DOUBLE_TAP, t_first, t[j])); events.append((j, DOUBLE_TAP))
                t_last = t[j]
                pos = int(np.searchsorted(t, t_last + cfg.lockout_ms, side="left"))
                pos = max(pos, j + 1); done = True
                break
            if dt > cfg.window_ms:
                gestures.append((TAP, t_first, np.nan)); events.append((j, TAP))
                pos = j; done = True                    # this sample may start the next tap
                break
            j += 1
        if not done:                                    # stream ended while pending
            if flush:
                gestures.append((TAP, t_first, np.nan))
            break
        if pos >= n:
            break
    return gestures, events


def _simulate_immediate(q, t, cfg):
    q = np.asarray(q); t = np.asarray(t, np.float64); n = len(q)
    if not n:
        return [], []
    rising = np.flatnonzero((q >= cfg.fire) & (np.r_[0, q[:-1]] < cfg.fire))
    gestures, events = [], []
    t_last = t[0] - cfg.lockout_ms - cfg.min_gap_ms
    pos = 0
    while True:
        k = np.searchsorted(rising, pos)
        while k < len(rising) and t[rising[k]] - t_last < cfg.min_gap_ms:
            k += 1
        if k >= len(rising):
            break
        r = rising[k]; t_first = t_last = t[r]; dipped = False
        gestures.append((TAP, t[r], np.nan)); events.append((int(r), TAP))
        j = r + 1; pos = n
        while j < n:
            dt = t[j] - t_first
            if q[j] < cfg.dip:
                dipped = True
            if cfg.min_gap_ms <= dt <= cfg.window_ms and dipped and q[j] >= cfg.second:
                gestures.append((DOUBLE_TAP, t[j], np.nan)); events.append((j, DOUBLE_TAP))
                t_last = t[j]
                if cfg.chain:
                    t_first, dipped = t[j], False
                    j += 1
                    continue
                pos = max(int(np.searchsorted(t, t_last + cfg.lockout_ms, side="left")), j + 1)
                break
            if dt > cfg.window_ms:
                pos = j
                break
            j += 1
        if pos >= n:
            break
    return gestures, events
