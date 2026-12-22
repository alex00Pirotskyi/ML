"""Vectorized host interpreter for packed float32 trees."""

import ctypes
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ..activity_export import _compile


@lru_cache(maxsize=1)
def functions():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "host.c").write_text("""
#include <stdint.h>
void forest(int n,const float *x,int size,const float *p,float *y){
    for(int j=0;j<n;++j,x+=32){
        float sum=0;
        for(int k=0;k<size;){
            int i=k;
            while(p[3*i+1]<254) i+=x[(int)p[3*i+1]]<=p[3*i]?1:(int)p[3*i+2];
            sum+=p[3*i];
            while(p[3*k+1]!=254)k++;
            k++;
        }
        *y++=sum;
    }
}
void smooth(int n,const uint8_t *gap,const uint8_t *valid,float *values){
    float last[3]={0};
    for(int i=0;i<n;i++)for(int j=0;j<3;j++){
        int k=3*i+j;
        if(gap[i])last[j]=0;
        last[j]=valid[k]?last[j]+.65f*(values[k]-last[j]):0;
        values[k]=last[j];
    }
}
""")
        _compile(path, ["-O3", "-shared", "-fPIC", "host.c", "-o", "host.so"])
        lib = ctypes.CDLL(str(path / "host.so"))
        f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        lib.forest.argtypes = [ctypes.c_int, f, ctypes.c_int, f, f]
        lib.smooth.argtypes = [ctypes.c_int, u, u, f]
        lib.forest.restype = lib.smooth.restype = None
        return lib


def evaluate(nodes, x):
    out = np.empty(len(x), "f4")
    functions().forest(len(x), np.ascontiguousarray(x, "f4"), len(nodes), np.asarray(nodes, "f4"), out)
    return out


def postprocess(values, valid, gap, name):
    v = np.ascontiguousarray(values, "f4").copy()
    good = (valid == 1) if name == "quality" else (valid > 0)
    v[~good] = 0
    if name == "filtered":
        functions().smooth(len(v), gap.astype("u1"), good.astype("u1"), v)
    return v, good
