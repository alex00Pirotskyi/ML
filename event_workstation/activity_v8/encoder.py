from functools import lru_cache
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import activity_psd as psd
from ..activity_export import _compile
from . import ROOT

NAMES = psd.NAMES + (
    "z1",
    "z2",
    "z3",
    "z4",
    "mean_z",
    "min_z",
    "range_z",
    "delta_db",
    "high_low",
    "low_excess",
    "slope",
    "quick",
    "slow",
    "quick_slow",
    "previous",
    "db",
)


def kernel(legacy=True):
    helper = ROOT.parent.joinpath("activity_psd.h").read_text()
    if legacy:
        helper = "#define MA_LEGACY_FEATURES\n" + helper
    else:
        # Keep only the tiny log-code interpolator. No legacy state or fit inputs.
        helper = helper[
            helper.index("static inline float lp_psd_db") : helper.index(
                "static inline void lp_psd_order"
            )
        ]
    return "#include <stdint.h>\n" + helper + "\n" + (ROOT / "detector.h").read_text()


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "x.c").write_text(kernel() + """
void extract(unsigned n, const uint16_t *x,const uint8_t *gap,float *f,uint8_t *valid) {
    ma_local s[3]={0};
    for(unsigned i=0;i<n;++i){
        if(gap[i]) {volatile uint8_t *p=(volatile uint8_t*)s;for(unsigned j=0;j<sizeof(s);++j) p[j]=0;}
        for(unsigned c=0;c<3;++c,x+=5,f+=MA_INPUTS) *valid++=ma_frame(s+c,x,f);
    }
}
""")
        _compile(root, ["-shared", "-fPIC", "x.c", "-o", "x.so"])
        fn = ctypes.CDLL(str(root / "x.so")).extract
        fn.argtypes = [ctypes.c_uint] + [
            np.ctypeslib.ndpointer(x, flags="C_CONTIGUOUS")
            for x in (np.uint16, np.uint8, np.float32, np.uint8)
        ]
        fn.restype = None
        return fn


def breaks(t, gap):
    return np.r_[True, (np.diff(t) <= 0) | (np.diff(t) > 60)] | gap


def encode(raw, gap):
    x = np.zeros((len(raw), 3, len(NAMES)), np.float32)
    valid = np.zeros((len(raw), 3), np.uint8)
    library()(
        len(raw), np.ascontiguousarray(raw, np.uint16), np.ascontiguousarray(gap, np.uint8), x, valid
    )
    return x, valid
