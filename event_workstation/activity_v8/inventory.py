"""Immutable acquisition snapshot. No teacher, review or model controls membership."""

from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .. import activity_labels as labels, activity_psd as psd, lp_activity as lp
from . import SCHEMA, TEACHER, FEATURES, SEED

BAD_BAND = b"deae26bccd23"
STRESS = {"DISCONNECTED", "TABLE", "BAND", "LOOSE"}
COUNTERS = ("SpectrumCounter", "EMGPSDCounter", "PsdCounter", "spectrum_counter")
DEVICE = ("DeviceId", "DeviceAddress", "BandAddress", "MAC", "device_id")


def fingerprint(item):
    return sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def transitions(df, codes):
    for name in COUNTERS:
        if name in df:
            counter = pd.to_numeric(df[name], errors="coerce").to_numpy()
            if np.isfinite(counter).all() and np.any(np.diff(counter)):
                return np.r_[0, np.flatnonzero(np.diff(counter)) + 1], name
    return psd.transitions(codes), "changed PSD"


def signatures(raw):
    # Every possible start of a 12-frame overlap, ignoring the lowest two
    # bits of each power code. Exclude flat runs, including dead sensors.
    if len(raw) < 12:
        return np.empty(0, np.uint64)
    x = raw.reshape(len(raw), -1).astype(np.uint64) >> 2
    a = np.random.default_rng(SEED).integers(1, 2**62, len(x[0]), dtype=np.uint64)
    tokens = x @ a
    active = np.lib.stride_tricks.sliding_window_view(tokens, 12)
    varied = (active[:, 0] != active[:, -1]) & (active[:, 2] != active[:, 6])
    return active[varied] @ a[:12]


def read(path, raw, *, spectra_only=False):
    fields = (
        set(psd.RAW)
        | set(COUNTERS + DEVICE)
        | {"Timestamp", "MonotonicTimeUs", "psd_mean_applied", "PointerState"}
    )
    if spectra_only:
        fields.discard("PointerState")
    df = pd.read_csv(io.BytesIO(raw), usecols=fields.__contains__, low_memory=False)
    if "psd_mean_applied" in df and not df.psd_mean_applied.eq(0).all():
        raise ValueError("mean-subtracted PSD")
    t = lp._time_ms(df)
    t -= t[0]
    if t[-1] > max(60000.0, 100 * len(t)):
        raise ValueError("implausible duration")
    codes = psd.codes(df)
    ix, clock = transitions(df, codes)
    if len(ix) < 2:
        raise ValueError("no transitions")
    device = next((str(df[c].iloc[0]) for c in DEVICE if c in df), None)
    dt = np.diff(t[ix])
    limits = np.zeros(len(ix), bool)
    if clock != "changed PSD":
        limits[1:] = np.diff(df[clock].to_numpy(np.int64)[ix]) != 1
    codes = codes[ix]
    usable = (codes.max(axis=2) < 65535) & (labels.spectral_db(codes) > -23)
    duration = np.where((dt > 0) & (dt <= 60) & ~limits[1:], dt, 0.0)
    meta = dict(
        clock=clock,
        rows=len(t),
        frames=len(ix),
        ms=float(t[-1]),
        gaps=int(np.count_nonzero((duration == 0))),
        device=device,
        channel_minutes=(duration @ usable[:-1] / 60000).tolist(),
        minutes=float(duration @ usable[:-1].any(axis=1) / 60000),
    )
    if spectra_only:
        return meta, dict(t=t[ix], raw=codes, gap=limits)
    presses = labels.lp.presses(df.PointerState.to_numpy(), t) if "PointerState" in df else []
    return meta, dict(t=t[ix], raw=codes, gap=limits, presses=np.asarray(presses).reshape(-1, 2))


def inventory(folder, data=lp.DATA.parent, progress=lambda *a: None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for source in ("DATA_LONG_PRESS", "DATA_TAP")
        for p in sorted((Path(data) / source).rglob("*.csv.gz"))
    ]
    seen, overlap, records, excluded = {}, {}, [], []
    for i, path in enumerate(files):
        if i % 50 == 0:
            progress("Inventory raw spectra", i, len(files))
        source, kind, *_ = path.relative_to(data).parts
        item = dict(path=path.relative_to(data).as_posix(), kind=kind, source=source)
        try:
            raw = lp.source_bytes(path)
            key = item["sha"] = sha256(raw).hexdigest()
            if key in seen:
                excluded.append(dict(item, reason="exact copy", original=seen[key]))
                continue
            if BAD_BAND in re.sub(b"[:-]", b"", path.name.encode().lower()) or any(
                addr in raw.lower() for addr in (b"de:ae:26:bc:cd:23", b"de-ae-26-bc-cd-23", BAD_BAND)
            ):
                raise ValueError("excluded device")
            meta, arrays = read(path, raw)
            user = labels.participant(path)
            sig = signatures(arrays["raw"])
            match = next((overlap[x] for x in sig if x in overlap), None)
            if match:
                excluded.append(dict(item, reason="overlapping segment", original=match))
                continue
            overlap.update(dict.fromkeys(sig[::8], key))
            seen[key] = item["path"]
            hand = re.search("left|right", path.name, re.I)
            session = re.search(r"20\d\d-\d\d-\d\d_\d\d-\d\d-\d\d", path.name)
            item.update(
                meta,
                user=user,
                fold=labels.participant_fold(user),
                session=session[0] if session else key[:16],
                hand=hand[0].lower() if hand else None,
                stress=kind in STRESS,
            )
            np.savez(folder / (key + ".npz"), **arrays)
            records.append(item)
        except (ValueError, KeyError, OSError, EOFError, pd.errors.ParserError) as exc:
            excluded.append(dict(item, reason=str(exc)[:180]))
    if not records:
        raise ValueError("No compatible original log PSD recordings")
    result = dict(
        schema=SCHEMA,
        teacher=TEACHER,
        features=FEATURES,
        seed=SEED,
        records=records,
        excluded=excluded,
        files=len(files),
    )
    result["id"] = fingerprint(result)
    lp.atomic_json(folder / "inventory.json", result)
    return result
