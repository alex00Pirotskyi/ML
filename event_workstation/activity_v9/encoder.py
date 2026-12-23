"""A shared local encoder for offline comparison and the exported firmware."""

import ctypes
from functools import lru_cache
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
    "fast_z",
    "slow_z",
    "fast_minus_slow",
    "previous_z",
    "max_z",
)


NAMES += (
    *(f"db_zone{i}" for i in range(5)),
    *(f"relative_zone{i}" for i in range(1, 5)),
    *(f"spread_zone{i}" for i in range(1, 5)),
    *(f"shape_zone{j}_minus_{i}" for i in range(1, 5) for j in range(i + 1, 5)),
    *(
        f"{name}_lag{lag}"
        for lag in (1, 2, 4, 8)
        for name in (
            "diff_zone0",
            "diff_zone1",
            "diff_zone2",
            "diff_zone3",
            "diff_zone4",
            "diff_db",
            "diff_ratio",
        )
    ),
    *(
        f"{name}_{width}"
        for width in (3, 5, 9)
        for name in (
            "mean_db",
            "variance_db",
            "range_db",
            "above_min",
            "below_max",
            "above_mean",
            "mean_abs_diff",
        )
    ),
)
DIM = len(NAMES)
PSD_LITE = tuple("psd_lite_" + name for name in ("rise10", "fall10", "range10", "dev3", "xm"))
LITE_NAMES = NAMES + PSD_LITE


def names(lite=False):
    return LITE_NAMES if lite else NAMES


def kernel(lite=False):
    h = (ROOT.parent / "activity_psd.h").read_text()
    # Reuse only the original single-electrode PSD statistics.
    source = h[h.index("#define LP_PSD_COUNT") : h.index("/* Only the streaming")]
    source += h[h.index("static inline float lp_psd_db") : h.index("static inline void lp_psd_step")]
    local = (ROOT / "local.h").read_text()
    if lite:
        source += (ROOT / "psd_lite.h").read_text()
    if f"#define MA9_DIM {len(names(lite))}\n" not in local:
        raise ValueError("PSD feature schema differs from the streaming kernel")
    return "#include <stdint.h>\n" + source + local


@lru_cache(None)
def library(lite=False):
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        (build / "encode.c").write_text(kernel(lite) + """
void extract(unsigned n,const uint16_t *raw,const uint8_t *reset,const uint8_t *counted,float *x,uint8_t *valid){
    ma9_local s[3]={0};
    for(unsigned i=0;i<n;i++){
        if(reset[i]){
            volatile uint8_t *p=(volatile uint8_t*)s;
            for(unsigned k=0;k<sizeof(s);k++)p[k]=0;
        }
        for(unsigned c=0;c<3;c++,raw+=5,x+=MA9_DIM,valid++){
            int fresh=reset[i]||counted[i];
            if(!fresh)for(int b=0;b<5;b++)fresh|=raw[b]!=raw[b-15];
            if(fresh)*valid=ma9_encode(&s[c],raw,x);
            else {
                *valid=valid[-3];
                for(int k=0;k<MA9_DIM;k++)x[k]=x[k-3*MA9_DIM];
            }
        }
    }
}
""")
        _compile(build, ["-shared", "-fPIC", "encode.c", "-o", "encode.so"])
        f = ctypes.CDLL(str(build / "encode.so")).extract
        ptr = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
        f.argtypes = [ctypes.c_uint, ptr("u2"), ptr("u1"), ptr("u1"), ptr("f4"), ptr("u1")]
        f.restype = None
        return f


def encode(raw, reset, counted=None, *, lite=False):
    if not len(raw) or not reset[0] or raw.shape != (len(reset), 3, 5):
        raise ValueError("Start a new local stream at the first spectrum")
    x = np.zeros((len(raw), 3, len(names(lite))), "f4")
    valid = np.empty((len(raw), 3), "u1")
    count = np.zeros(len(raw), "u1") if counted is None else np.broadcast_to(counted, (len(raw),))
    library(lite)(
        len(raw),
        np.ascontiguousarray(raw, "u2"),
        np.ascontiguousarray(reset, "u1"),
        np.ascontiguousarray(count, "u1"),
        x,
        valid,
    )
    return x, valid
