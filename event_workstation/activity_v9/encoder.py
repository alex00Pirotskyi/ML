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


def kernel(legacy=False):
    h = (ROOT.parent / "activity_psd.h").read_text()
    i = h.index("static inline float lp_psd_db")
    if legacy:
        source = (
            "#define MA9_COMPARISON\n"
            + h[h.index("#define LP_PSD_COUNT") : h.index("/* Only the streaming")]
            + h[i : h.index("static inline void lp_psd_step")]
        )
    else:
        source = h[i : h.index("static inline void lp_psd_order")]
    return "#include <stdint.h>\n" + source + (ROOT / "local.h").read_text()


@lru_cache(None)
def library():
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        (build / "encode.c").write_text(kernel(True) + """
void extract(unsigned n,const uint16_t *raw,const uint8_t *reset,const uint8_t *counted,float *x,uint8_t *valid){
    ma9_local s[3]={0};
    for(unsigned i=0;i<n;i++){
        if(reset[i]){
            volatile uint8_t *p=(volatile uint8_t*)s;
            for(unsigned k=0;k<sizeof(s);k++)p[k]=0;
        }
        for(unsigned c=0;c<3;c++,raw+=5,x+=32,valid++){
            int fresh=reset[i]||counted[i];
            if(!fresh)for(int b=0;b<5;b++)fresh|=raw[b]!=raw[b-15];
            if(fresh)*valid=ma9_encode(&s[c],raw,x);
            else {
                *valid=valid[-3];
                for(int k=0;k<32;k++)x[k]=x[k-96];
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


def encode(raw, reset, counted=None):
    if not len(raw) or not reset[0] or raw.shape != (len(reset), 3, 5):
        raise ValueError("Start a new local stream at the first spectrum")
    x = np.zeros((len(raw), 3, 32), "f4")
    valid = np.empty((len(raw), 3), "u1")
    count = np.zeros(len(raw), "u1") if counted is None else np.broadcast_to(counted, (len(raw),))
    library()(
        len(raw),
        np.ascontiguousarray(raw, "u2"),
        np.ascontiguousarray(reset, "u1"),
        np.ascontiguousarray(count, "u1"),
        x,
        valid,
    )
    return x, valid
