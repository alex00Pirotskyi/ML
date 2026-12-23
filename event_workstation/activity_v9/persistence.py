"""Post-selection stress test for adaptation during an artificially extended hold."""

import math

import numpy as np

from . import encoder

DURATION_MS = 60_000


def extend(raw, reset, counted, times, start, stop):
    """Repeat an entire central interval, preserving its phase, prefix and freshness."""
    period = times[stop] - times[start]
    if period < 500 or reset[start:stop].any():
        return None
    prefix = np.flatnonzero(reset[:start])[-1]
    copies = 1 + math.ceil(DURATION_MS / period)
    sequence = np.r_[prefix:start, np.tile(np.arange(start, stop), copies)]
    x, valid = encoder.encode(raw[sequence], reset[sequence], counted[sequence], lite=True)
    n = stop - start
    if not valid[start - prefix :].all():
        return None
    # Copy just the two comparable intervals, releasing the repeated feature buffer.
    return np.stack([x[start - prefix : start - prefix + n], x[-n:]])


def measure(m, a, meta, replay, idx, streams, predict):
    """Use identical intervals for both exports. Never feed this back into selection."""
    blocks, events = [], []
    for fid, kind, _, down, up, *_ in replay.windows:
        if kind not in ("soft", "mid", "strong"):
            continue
        record = m["records"][fid]
        if record["fold"] != 0 or record["stress"]:
            raise ValueError("Persistence test requires ordinary test files")
        offset = record["offset"]
        sl = slice(offset, offset + record["frames"])
        times = a["t"][sl]
        start, stop = times.searchsorted([down + 300, up - 300])
        pair = extend(a["raw"][sl], meta["reset"][sl], meta["counted"][sl], times, start, stop)
        if pair is None:
            continue
        ids = np.arange(offset + start, offset + stop)
        rows = idx.searchsorted(ids)
        np.testing.assert_array_equal(idx[rows], ids)
        events.append((fid, kind, rows, np.diff(times[start : stop + 1])))
        blocks.append(pair)
    result = dict(simulated=True, duration_ms=DURATION_MS, cutoff=25, events=len(events), groups={})
    if not blocks:
        return result
    # The first 100 feature columns match V10.1. Score the same spectra with
    # both sets of frozen weights and verify the original pass against the test replay.
    matrix = np.concatenate(blocks, axis=1)
    total = matrix.shape[1]
    features = matrix.reshape(-1, matrix.shape[-1])
    order = np.concatenate([event[2] for event in events])
    files = np.array([event[0] for event in events])
    kinds = np.array([event[1] for event in events])
    weights = np.concatenate([event[3] / event[3].sum() for event in events])
    starts = np.cumsum([0] + [len(event[2]) for event in events[:-1]])
    for key, stream in streams.items():
        values = predict(key, features).reshape(2, total, 3)
        np.testing.assert_array_equal(values[0], stream[order])
        covered = values.max(axis=2) >= result["cutoff"]
        per_event = np.add.reduceat(covered * weights, starts, axis=1)
        for kind in np.unique(kinds):
            mask = kinds == kind
            ids, owner = np.unique(files[mask], return_inverse=True)
            row = result["groups"].setdefault(str(kind), dict(n=int(mask.sum()), files=len(ids)))
            first, last = np.average(per_event[:, mask], axis=1, weights=1 / np.bincount(owner)[owner])
            row[key] = dict(first=float(first), repeated=float(last))
    return result
