"""One causal score transform shared by V11 validation and embedded export."""

import ctypes
from functools import lru_cache
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import numpy as np

from ..activity_export import _compile
from . import ROOT

RANGES = dict(
    attack=(0.22, 0.72),
    release=(0.065, 0.32),
    fall=(1.0, 6.0),
    fast=(0.32, 0.84),
    on=(0.20, 0.66),
    off_ratio=(0.20, 0.76),
    offset_ratio=(0.0, 0.84),
    gain=(0.9, 1.55),
)


def coefficients(p, *, full=False):
    off = p["on"] * p["off_ratio"]
    values = dict(
        attack=p["attack"],
        release=p["release"],
        fall=p["fall"],
        fast=p["fast"],
        on=p["on"],
        off=off,
        offset=off * p["offset_ratio"],
        gain=p["gain"],
        tracking=p.get("tracking", 0.0),
        trend=p.get("trend", 0.0),
        linear=p.get("linear", 0.0),
        curve=p.get("curve", 0.0),
        rise_rate=p.get("rise_rate", 0.0),
        rise_db=p.get("rise_db", 0.0),
    )
    if full or "zone_mix" in p:
        values.update(
            zone_mix=p.get("zone_mix", 0.0),
            zone_low=p.get("zone_low", 0.0),
            zone_high=p.get("zone_high", 1.0),
        )
    if full or "steady" in p:
        values.update(steady=p.get("steady", 0.0), confirmed=float(p.get("confirmed", False)))
    return values


def kernel(p=None):
    grading = (ROOT / "effort.h.in").read_text() if p is None or "zone_mix" in p else ""
    stable = p is None or "steady" in p
    prior = "    float prior=s->reported;\n" if stable else ""
    gate = "(${confirmed}>0.f ? prior : s->output)" if stable else "s->output"
    if stable:
        grading += (ROOT / "stable.h.in").read_text()
    source = Template((ROOT / "level.h.in").read_text()
                      .replace("${prior}", prior).replace("${gate}", gate).replace("${grading}", grading))
    if p is None:
        values = {k: f"cfg[{i}]" for i, k in enumerate(coefficients(dict.fromkeys(RANGES, 1.0), full=True))}
        return source.substitute(args=",const float *cfg", **values)
    return source.substitute(args="", **{k: f"{v:.10e}f" for k, v in coefficients(p).items()})


@lru_cache(None)
def compiled():
    with TemporaryDirectory() as directory:
        build = Path(directory)
        (build / "level.c").write_text(
            kernel()
            + """
void update(unsigned n,const float *score,const float *change,const float *rise,const signed char *mode,const float *cfg,float *out){
    ma11_envelope state[3]={0};
    for(unsigned i=0;i<n*3u;i++){
        ma11_envelope *s=state+(i%3);
        if(mode[i]<0){
            *s=(ma11_envelope){0};
            out[i]=-1.f;
        }else{
            out[i]=mode[i] ? ma11_step(s,score[i],change[i],rise[i],cfg) : s->reported;
        }
    }
}
"""
        )
        _compile(build, ["-shared", "-fPIC", "level.c", "-o", "level.so"])
        fn = ctypes.CDLL(str(build / "level.so")).update
        fn.argtypes = [ctypes.c_uint] + [
            np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in ("f4", "f4", "f4", "i1", "f4", "f4")
        ]
        fn.restype = None
        return fn


class Stream:
    def __init__(self, raw, reset, counted, valid, change, rise):
        fresh = (reset | counted)[:, None] | np.vstack(
            (np.ones((1, 3), bool), np.any(raw[1:] != raw[:-1], axis=2))
        )
        if not reset[0] or valid[reset].any():
            raise ValueError("Missing independent warmup at file or gap boundary")
        self.mode = np.ascontiguousarray(np.where(valid, fresh, -1), dtype="i1")
        self.change = np.ascontiguousarray(change, "f4")
        self.rise = np.ascontiguousarray(rise, "f4")
        if (
            self.rise.shape != self.mode.shape
            or self.change.shape != self.mode.shape
            or self.mode.shape[1:] != (3,)
        ):
            raise ValueError("Expected three electrodes")

    def apply(self, score, params):
        if score.shape != self.mode.shape:
            raise ValueError("Incomplete V11 score stream")
        out = np.empty(self.mode.shape, "f4")
        cfg = np.array(list(coefficients(params, full=True).values()), "f4")
        compiled()(
            len(score), np.ascontiguousarray(score, "f4"), self.change, self.rise, self.mode, cfg, out
        )
        return out
