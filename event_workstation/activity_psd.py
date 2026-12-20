"""Run the exact causal PSD firmware extractor on logged sensor rows."""
import ctypes
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

RAW = [f"p_core->emg_psd[0][CH{c}][{z}]" for c in (1, 2, 3) for z in range(5)]
NAMES = ("rise", "median3_rise", "lag1_rise", "lag2_rise", "fast_rise", "slow_rise",
         "delta", "above_slow", "above_center", "center_rise", "anchored_rise",
         "anchored_median3_rise", "delta_zone1", "delta_zone2", "delta_zone3", "delta_zone4")
COUNT = len(NAMES)
COLUMNS = [f"p_core->activity_psd[CH{c}][{j}]" for c in (1, 2, 3) for j in range(COUNT)]


def codes(df):
    missing = [n for n in RAW if n not in df]
    if missing:
        raise ValueError(f"Missing current EMG PSD fields: {missing[:6]}")
    a = df[RAW].to_numpy(np.float64)
    if (not len(a) or not np.isfinite(a).all() or (a < 0).any() or (a > 65535).any()
            or not np.array_equal(a, np.floor(a))):
        raise ValueError("Expected original uint16 log PSD codes")
    return np.ascontiguousarray(a, np.uint16).reshape(-1, 3, 5)


def transitions(raw):
    return np.r_[0, 1 + np.flatnonzero(np.any(raw[1:] != raw[:-1], axis=(1, 2)))]


def frame_rows(df):
    return transitions(codes(df))


@lru_cache(maxsize=1)
def _kernel():
    from .activity_export import _compile
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        (build / "psd.c").write_text(
            '#include "activity_psd.h"\n'
            f'#if LP_PSD_COUNT != {COUNT}\n#error PSD schema mismatch\n#endif\n'
            'void extract(unsigned n, const uint16_t (*raw)[3][5], float (*out)[3][LP_PSD_COUNT]) {\n'
            '    lp_activity_state_t s; lp_psd_reset(&s);\n'
            '    for (unsigned i=0; i<n; ++i) lp_psd_step(&s, raw[i], out[i]);\n}\n')
        _compile(build, ["-I", str(Path(__file__).resolve().parent), "-shared", "-fPIC",
                         "psd.c", "-o", "psd.so"])
        run = ctypes.CDLL(str(build / "psd.so")).extract
        run.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
                        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
        run.restype = None
        return run


def extract(df):
    raw = codes(df)
    out = np.empty((len(raw), 3, COUNT), dtype=np.float32)
    _kernel()(len(raw), raw, out)
    return out
