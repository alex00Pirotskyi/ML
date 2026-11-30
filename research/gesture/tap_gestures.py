"""Host twin of firmware/tap_gestures.h (single / double tap decision on the TAP_SWIPE score).

step()     straight port of tg_update(), one sample at a time (the reference; bit-exact with the C).
simulate() event-driven version for long replays: same events, it only walks the samples near onsets.

Evidence (TG_CONFIRM_MS, confirm_ms): a threshold counts as reached only when the score has stayed at or above
it on every sample for confirm_ms (from the first sample at or above it to the current one): 13 ms = 4 model
runs in a row at 225 Hz, about 18 ms of signal, like the labels (a block of rows at the tap's top, never one
sample). It holds for the tap (TG_FIRE_Q20) and for the 2nd tap of a double (TG_SECOND_Q20); the dip, the windows
and the refractory work as before, on the moments the evidence is complete. confirm_ms 0: one sample, the rising
edge of before 2026-11-30 (exactly).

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
    confirm_ms: float = 13      # TG_CONFIRM_MS: the score must stay at / above the threshold this long (0: 1 sample)

    def __post_init__(self):
        assert not (self.chain and not self.immediate), "chain needs immediate reporting"
        assert self.dip < self.second <= self.fire, "dip < second <= fire"
        assert self.confirm_ms >= 0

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
        self.in_fire = self.in_second = False
        self.t_fire = self.t_second = now_ms
        self.t_first = now_ms
        self.t_last = now_ms - self.cfg.lockout_ms - self.cfg.min_gap_ms

    def cancel(self):
        if self.state == PENDING:
            self.state = IDLE

    def step(self, q, now):
        c = self.cfg; ev = NONE
        if q >= c.fire:                       # evidence: how long the score has stayed at / above each threshold
            if not self.in_fire:
                self.in_fire, self.t_fire = True, now
        else:
            self.in_fire = False
        if q >= c.second:
            if not self.in_second:
                self.in_second, self.t_second = True, now
        else:
            self.in_second = False
        fire_ok = self.in_fire and now - self.t_fire >= c.confirm_ms
        second_ok = self.in_second and now - self.t_second >= c.confirm_ms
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


def held(q, t, level, confirm_ms):
    """per sample: the score has been >= level on every sample from the first one of this run to this one, for
    at least confirm_ms"""
    hi = np.asarray(q) >= level
    if confirm_ms <= 0 or not len(hi):
        return hi
    t = np.asarray(t, np.float64)
    start = np.maximum.accumulate(np.where(hi & ~np.r_[False, hi[:-1]], np.arange(len(hi)), 0))
    return hi & (t - t[start] >= confirm_ms)


def evidence(q, t, cfg):
    """The score stream the one-sample rule sees: >= fire where the score stayed >= fire for confirm_ms, second
    where it stayed >= second that long (not fire), the score itself where it is below the dip, the dip elsewhere.
    The 1-sample machine on it gives exactly the events of step() with confirm_ms on q."""
    q = np.asarray(q)
    if cfg.confirm_ms <= 0:
        return q
    f_ok, s_ok = held(q, t, cfg.fire, cfg.confirm_ms), held(q, t, cfg.second, cfg.confirm_ms)
    v = np.where(q < cfg.dip, q, cfg.dip).astype(np.float64)
    v = np.where(s_ok, cfg.second, v)
    return np.where(f_ok, np.maximum(q, cfg.fire), v)


def simulate(q, t, cfg, flush=True):
    """Event-driven twin of step_all(). Returns gestures and [(sample index, event)] exactly as step_all().
    Deferred mode: gestures are (kind, t_first, t_second), kind TAP or DOUBLE_TAP (t_second = NaN for TAP);
    flush: a tap still pending at the end of the stream is returned as a TAP (not reported by step_all).
    Immediate mode: one gesture (kind, t, NaN) per reported event (TAP, DOUBLE_TAP), i.e. one per click.
    Times are those of the samples that complete the evidence (confirm_ms after the score first reached it)."""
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
