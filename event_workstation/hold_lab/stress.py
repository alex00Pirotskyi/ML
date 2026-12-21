"""Reproduce intermittent dips. No force, pressure labels or device samples."""
import argparse
import ctypes
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import export_tap_bundle as fw
from .. import activity_psd as psd, activity_replay as replay
from ..activity_export import _compile
from .build import HERE, REFERENCE, VARIANTS, export

COLUMNS = "db floor anchor rise base filtered output pct flags frozen active held blocked latched scored changed".split()


def compile_probe(folder):
    fw.stand_ins(folder, fw.core_dims(psd.RAW))
    _compile(folder, ["-DLEAN_LITE_HOST", "-I.", "-I", str(fw.TEMPLATES), "-shared", "-fPIC",
                      str(HERE / "probe.c"), "-o", "probe.so", "-lm"])
    fn = ctypes.CDLL(str(folder / "probe.so")).probe
    fn.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
                   np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS"),
                   np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    fn.restype = None

    def run(raw, ids=None):
        if raw.shape != (len(raw), 3, 5):
            raise ValueError("Expected 3 x 5 PSD codes per frame")
        if ids is None:
            ids = np.arange(len(raw), dtype=np.uint32)
        if ids.shape != (len(raw),):
            raise ValueError("Expected one ID per frame")
        y = np.empty((len(raw), 3, len(COLUMNS)), np.float32)
        fn(len(raw), raw, ids, y)
        return y

    return run


def signal(level=10, period=90, dip=2, seconds=60, seed=432):
    t = np.arange(46 * (seconds + 4)) / 46
    raw = np.random.default_rng(seed).integers(160, 240, (len(t), 3, 5), dtype=np.uint16)
    db = np.interp(t, [0, 2, 2.3, seconds+2, seconds+2.2], [0, 0, level, level, 0])
    if period:
        db[(t > 5) & ((np.arange(len(t)) % period) < dip)] = 0
    # Only electrode 1 contracts. Keep zone zero at its background level.
    zone = raw[:, 0, 1:]
    power = np.expm1(zone * np.log(10) / 1e4)
    zone[:] = np.rint(1e4 * np.log10(1 + power * 10**(db[:, None] / 10)))
    return t, raw


def stress(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        export(tmp)
        for key in VARIANTS:
            fn = compile_probe(tmp / key)
            build = tmp / ("plain" + key)
            build.mkdir()
            plain = replay.compile_replay(REFERENCE if key == "V5" else tmp/key/"LP_ACTIVITY.h", build)
            for level in (7, 9, 10, 12):
                for period in (0, 90):
                    t, raw = signal(level, period)
                    y = fn(raw)
                    expected = np.empty((len(t), 3), np.float32)
                    plain(len(t), raw, expected)
                    np.testing.assert_array_equal(y[:, :, 6], expected)
                    trace = pd.DataFrame(y[:, 0], columns=COLUMNS)
                    trace.insert(0, "seconds", t)
                    if period and level in (10, 12):
                        trace.to_csv(folder / f"{key}_{level}dB.csv", index=False)
                    early, late = (t >= 3) & (t < 5), (t >= 59) & (t < 61)
                    summaries.append(dict(model=key, db=level, period=period,
                                          first=trace.output[early].median(), last=trace.output[late].median(),
                                          floor_shift=trace.floor[late].median()-trace.floor[early].median(),
                                          blocked_frames=(trace.blocked > 0).sum(),
                                          after_release_max=trace.output[t >= 62.5].max()))
    table = pd.DataFrame(summaries)
    table.to_csv(folder / "synthetic.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(stress(parser.parse_args().output).round(3).to_string(index=False))
