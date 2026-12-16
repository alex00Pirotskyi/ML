"""Offline, signal-only view and independent proposals for TAP verification.

The context view can see future rows. It is never an input to the firmware
feature generator. Pointer edges nominate inspection windows only.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from . import engine as E, log_cadence as LC


def extract(df, ids):
    signals = E.TS.signals(df)
    t = signals["t"]
    prepared = E.TS.prepare(signals)
    # Relative changes reduce the effect of the band position and DC offsets.
    acc = prepared["ex"]
    emg = prepared["exE"]
    values = np.column_stack((acc, prepared["exL"].reshape(len(t), -1),
                              emg.reshape(len(t), -1))).astype(np.float32)
    summary = np.column_stack((acc, np.median(emg, axis=2))).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite TAP context")
    cadence = LC.estimate(t)
    segment = np.cumsum(np.r_[True, np.diff(t) > cadence.gap_ms])
    blocks = [values]
    for offset in (-12, -6, -3, -1, 1, 3, 6, 12):
        # Offline shape before / after the candidate. No interpolation over
        # BLE gaps or padding with a neighboring recording.
        j = np.clip(np.arange(len(t)) + offset, 0, len(t) - 1)
        change = summary[j] - summary
        change[segment != segment[j]] = 0
        blocks.append(change)
    context = np.column_stack(blocks)
    evidence = proposals(t, ids, acc, signals["ptr"], segment)
    return context, evidence


def proposals(t, ids, acc, pointer, segment):
    """Return sparse evidence for unseeded impacts, never positive labels.

    2 = measured peak near an unmatched press. 1 = salient impact without
    pointer support, useful for stuck pointers and second taps. The thresholds
    control review workload only. Suppress shoulders of already covered events.
    """
    evidence = np.zeros(len(t), np.uint8)
    available = (t >= LC.WARMUP_MS) & (ids == 0)
    for off in range(1, 5):
        available[off:] &= ids[:-off] == 0
        available[:-off] &= ids[off:] == 0
    signal = np.max(acc, axis=1)
    peaks, props = find_peaks(signal, prominence=.10, height=.12, distance=8)
    strong = (props["prominences"] >= .4) & (signal[peaks] >= .55)
    # At most two unprompted peaks per file. Other peaks are still eligible
    # for the learned disagreement queue, or for a manual anchor.
    ranked = np.argsort(-props["prominences"], kind="stable")
    blind = peaks[ranked[(strong & available[peaks])[ranked]][:2]]
    evidence[blind] = 1
    edges = np.flatnonzero(np.diff(np.asarray(pointer, dtype=np.int8)) > 0) + 1
    for edge in edges:
        if t[edge] < LC.WARMUP_MS:
            continue
        lo, hi = np.searchsorted(t, (t[edge] - 80., t[edge] + 135.))
        if np.any((ids[lo:hi] > 0) & (segment[lo:hi] == segment[edge])):
            continue
        options = peaks[(peaks >= lo) & (peaks < hi) & available[peaks]
                        & (segment[peaks] == segment[edge])]
        if len(options):
            k = options[np.argmax(signal[options] - abs(t[options] - t[edge]) / 180.)]
            evidence[k] = 2
    return evidence
