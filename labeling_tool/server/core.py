"""Read-only candidate extraction for the existing DATA_TAP raw schema."""
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

VERSION = "candidate-v1.0"
POS = {"TAP", "SWIPE"}
NEG = {"FINGER", "FIST", "HAND", "WRIST", "ARM", "BAND", "NOTHING"}
FOLD_COUNT = 5
HELD_OUT = 0
ACC = [[f"p_core->acc_psd[0][{a}][{z}]" for z in range(6)] for a in "XYZ"]
EMG = [[f"p_core->emg_psd[0][CH{c}][{z}]" for z in range(5)] for c in (1, 2, 3)]
WL = [f"p_core->wl[CH{c}]" for c in (1, 2, 3)]
OPTIONAL = {"PointerState", "Metronome", "n_ch_off", *WL}
REQUIRED = {"Timestamp", *(c for group in ACC + EMG for c in group)}
TRACE_NAMES = ["ACC X", "ACC Y", "ACC Z", "EMG 1", "EMG 2", "EMG 3"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fold_for(sha, kind):
    # Stable across scans, renames and app restarts. Randomized within each
    # gesture folder; approximate, not guaranteed exact stratification.
    return int(digest(("file-fold-v1:" + kind + ":" + sha).encode())[:16], 16) % FOLD_COUNT


def read_bytes(path):
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def finite_numeric(frame, col):
    v = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError(f"non-finite values in {col}")
    return v


def power(frame, columns):
    # Logged firmware PSD = 10000 * log10(1+power).
    values = np.column_stack([finite_numeric(frame, c) for c in columns])
    linear = np.expm1(np.clip(values, 0, 150000) * (np.log(10.0) / 10000.0))
    return np.log10(1 + linear.sum(axis=1))


def load_recording(data):
    df = pd.read_csv(io.BytesIO(data), usecols=lambda c: c in REQUIRED or c in OPTIONAL,
                     low_memory=False)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("missing raw columns: " + ", ".join(sorted(missing)))
    ts = finite_numeric(df, "Timestamp")
    if len(ts) < 3 or np.any(np.diff(ts) < 0) or ts[-1] <= ts[0]:
        raise ValueError("invalid millisecond timestamps")
    # Preserve original timestamps for sidecar validation; ignore repeated
    # timestamp rows in candidate detection, without changing original data.
    t = ts - ts[0]
    keep = np.r_[True, np.diff(t) > 0]
    traces = np.column_stack([power(df, c) for c in ACC + EMG])
    traces = np.maximum(traces - np.percentile(traces, 10, axis=0), 0)
    optional = {}
    for col in ("PointerState", "Metronome", *WL):
        if col in df:
            v = finite_numeric(df, col)
            optional[col] = v[keep]
    # Raw data normally has no trusted contact mask. Never infer contact from
    # low EMG alone; annotate unknown unless a matching sidecar supplies it.
    off = finite_numeric(df, "n_ch_off") if "n_ch_off" in df else None
    return t[keep], traces[keep], optional, ts, off


def contact_status(path, source_root, labels_root, timestamps, raw_off):
    off = raw_off
    if off is None and labels_root:
        rel = path.relative_to(source_root)
        name = path.name.removesuffix(".gz").removesuffix(".csv") + ".labels.csv.gz"
        sidecar = labels_root / rel.parent / name
        if sidecar.exists():
            frame = pd.read_csv(sidecar, usecols=["Timestamp", "n_ch_off"])
            if not np.array_equal(finite_numeric(frame, "Timestamp"), timestamps):
                raise ValueError("contact sidecar timestamp mismatch")
            off = finite_numeric(frame, "n_ch_off")
    if off is None or np.any(off < 0):
        return "disconnected" if off is not None and np.any(off >= 2) else "unverified"
    return "disconnected" if np.any(off >= 2) else "checked"


def rising(t, values):
    # Include a recording beginning with pointer down as a candidate, not proof.
    active = np.asarray(values) > 0
    return t[np.flatnonzero(np.diff(np.r_[False, active].astype(np.int8)) == 1)]


def peaks(t, values, source, minimum, prominence):
    # Detect each modality independently on a uniform 5-ms grid. No teacher
    # is used until a compatible file-cross-fitted model is available.
    grid = np.arange(0, t[-1] + 0.1, 5.0)
    if len(grid) < 3:
        return []
    z = np.interp(grid, t, values)
    idx, props = find_peaks(z, height=minimum, prominence=prominence, distance=7)
    return [(float(grid[i]), source, float(z[i])) for i in idx]


def candidates(t, traces, optional):
    events = peaks(t, traces[:, :3].max(axis=1), "acc", 0.20, 0.12)
    events += peaks(t, traces[:, 3:].max(axis=1), "emg", 0.20, 0.12)
    if "PointerState" in optional:
        events += [(float(v), "pointer", 0.0) for v in rising(t, optional["PointerState"])]
    if "Metronome" in optional:
        # Beat semantics differ across recordings. Display the trace, but do
        # not manufacture tap labels from an unverified beat encoding.
        pass
    # Merge only nearby different modalities, not two peaks from the same
    # modality, and never use a transitive chain to collapse double taps.
    groups = []
    for when, src, strength in sorted(events):
        choices = [g for g in groups[-8:]
                   if abs(when - g["anchor"]) <= 20 and src not in g["sources"]]
        if choices:
            g = min(choices, key=lambda x: abs(when - x["anchor"]))
            g["sources"][src] = when
            g["strength"] = max(g["strength"], strength)
        else:
            groups.append(dict(anchor=when, sources={src: when}, strength=strength))
    for g in groups:
        g["t_ms"] = g["sources"].get("acc", g["sources"].get("emg", g["anchor"]))
    return sorted(groups, key=lambda g: g["t_ms"])


def priority(kind, sources):
    # Disagreement heuristic only: not a calibrated probability or a label.
    if kind in NEG:
        return 100 if "pointer" in sources else 80 if kind in {"FINGER", "FIST", "HAND"} else 65
    if "pointer" not in sources or len(sources) == 1:
        return 90
    return 35


def trace_window(t, traces, optional, at, half_ms=1000):
    inds = np.flatnonzero((t >= at - half_ms) & (t <= at + half_ms))
    if len(inds) > 300:
        # Keep local extrema (largest signal in each bucket), first/last and
        # candidate-nearest sample. Preserve genuine pointer transitions.
        chosen = {int(inds[0]), int(inds[-1]), int(inds[np.argmin(abs(t[inds] - at))])}
        p = optional.get("PointerState")
        if p is not None:
            changes = inds[1:][p[inds[1:]] != p[inds[:-1]]]
            chosen.update(map(int, changes[:80]))
            chosen.update(int(i - 1) for i in changes[:80])
        remaining = 300 - len(chosen)
        for bucket in np.array_split(inds, max(1, remaining)):
            if len(bucket):
                chosen.add(int(bucket[np.argmax(traces[bucket].max(axis=1))]))
        inds = np.array(sorted(chosen), dtype=int)
    def vector(v):
        return np.round(v[inds], 5).tolist()
    return {"t": vector(t - at), "signals": {n: vector(traces[:, i])
            for i, n in enumerate(TRACE_NAMES)},
            "pointer": vector(optional["PointerState"]) if "PointerState" in optional else None,
            "metronome": vector(optional["Metronome"]) if "Metronome" in optional else None,
            "wl": {n: vector(optional[n]) for n in WL if n in optional}}
