"""Feature transforms, fast chronological replay and the paired embedded export."""

import ctypes
from functools import lru_cache
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import numpy as np

from ..activity_export import _compile
from . import ROOT

COLUMNS = (11, 23, 5, 4, 27, 28, 95, 99, 81, 102, 103, 104, 100, 21, 20, 41, 42, 43, 44)
# Order is part of the reproducible Optuna study and the compiled filter interface.
PARAMETERS = dict(
    med=(0.0, 1.0),
    rate=(0.15, 1.0),
    peak_rate=(0.03, 0.22),
    alpha=(0.09, 0.8),
    ratio=(0.2, 0.87),
    shift=(1.0, 4.0),
    open=(0.9, 4.0),
    close=(0.35, 0.88),
    p=(0.16, 0.75),
    decay=(0.42, 0.88),
    drop=(0.05, 0.23),
    wake=(-1.8, 2.0),
    onset=(0.1, 1.0),
    sleep=(-4.5, -1.95),
)


def features(x):
    raw = x[..., COLUMNS].astype("f4")
    raw[..., 3] = np.abs(raw[..., 3] - raw[..., 2])
    raw[..., 11] = np.abs(raw[..., 11])
    raw[..., 8] = np.abs(raw[..., 8]) / 3.0
    raw[..., 6] *= 0.33333
    raw[..., 9:11] *= 0.5
    raw[..., 15:] *= 2
    return np.clip(raw, -6, 8)


def score(x, weights, bias):
    raw = features(x)
    result = np.full(raw.shape[:-1], bias, dtype="f4")
    for i, w in enumerate(weights):
        result += raw[..., i] * w
    return result


def pack(x, raw, reset, counted, probabilities, logits):
    """Replay only full recording streams with the same freshness rules as the firmware."""
    if not reset[0] or not np.all(probabilities[reset] < 0):
        raise ValueError("Warmup required at each recording boundary")
    fresh = (counted | reset)[:, None] | np.vstack(
        (np.ones((1, 3), bool), np.any(raw[1:] != raw[:-1], axis=2))
    )
    return np.stack(
        [probabilities, x[:, :, 11], x[:, :, 23], x[:, :, 5], x[:, :, 4], logits, fresh], axis=-1
    ).astype("f4")


def code(params=None):
    # One filter implementation for the search loop and the constant-folded firmware.
    template = Template((ROOT / "zero_step.h.in").read_text())
    inputs = ("fast", "rise", "slow", "rapid", "prior")
    if params is None:
        args = ", ".join("float " + name for name in inputs) + ", const float *cfg"
        fields = inputs
        values = {name: f"cfg[{i}]" for i, name in enumerate(PARAMETERS)}
    else:
        args = "const float *f"
        fields = ("f[11]", "f[23]", "f[5]", "f[4]", "ma10_zero_logit(f)")
        values = {name: f"{params[name]:.10e}f" for name in PARAMETERS}
    return template.substitute(args=args, **dict(zip(inputs, fields)), **values)


@lru_cache(None)
def compiled():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "filter.c").write_text(
            code()
            + """
void apply(unsigned frames,const float *x,const float *cfg,short *out){
    ma10_stable_state state[3]={0};
    for(unsigned i=0;i<frames;i++) for(unsigned c=0;c<3;c++,x+=7,out++){
        if(x[0]<0.f){
            state[c]=(ma10_stable_state){0};
            *out=-1;
            continue;
        }
        if(x[6]>0.f) ma10_zero_step(&state[c],x[0],x[1],x[2],x[3],x[4],x[5],cfg);
        *out=(short)(state[c].last*100.f);
    }
}
"""
        )
        _compile(root, ["-shared", "-fPIC", "filter.c", "-o", "filter.so"])
        fn = ctypes.CDLL(str(root / "filter.so")).apply
        fn.argtypes = [ctypes.c_uint] + [
            np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in ("f4", "f4", "i2")
        ]
        fn.restype = None
        return fn


def apply(data, params):
    if data.shape[1:] != (3, 7):
        raise ValueError("Expected three complete per-channel streams")
    cfg = np.array([params[k] for k in PARAMETERS], dtype="f4")
    result = np.empty(data.shape[:2], dtype="i2")
    compiled()(len(data), data, cfg, result)
    return result


def kernel(weights, bias, params):
    values = [f"{v:.10e}f" for v in weights]
    if len(values) != len(COLUMNS):
        raise ValueError("Unexpected experimental weight count")
    logit = Template((ROOT / "zero_logit.h.in").read_text()).substitute(
        columns=",".join(map(str, COLUMNS)),
        weights=",\n        ".join(", ".join(values[i : i + 4]) for i in range(0, len(values), 4)),
        bias=f"{bias:.10e}f",
    )
    return logit + "\n" + code(params)
