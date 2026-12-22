"""Standalone detection header, linked size probe and end-to-end score replay."""

import ctypes
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import export_tap_bundle as fw

from ..activity_export import _compile
from .. import activity_psd as psd
from .encoder import kernel
from .models import predict
from .trees import postprocess
from .scoring import episodes, quantify


def literal(x):
    return float(x).hex() + "f"


def header(model, name, threshold):
    if model["kind"] == "linear":
        body = "float m=" + literal(model["bias"]) + ";\n"
        for i, w in zip(model["inputs"], model["coef"]):
            body += f"    m += f[{i}] * {literal(w)};\n"
    else:
        weights, feature, jump = zip(*model["nodes"])
        body = """static const float weight[]={%s};
    static const uint8_t feature[]={%s},jump[]={%s};
    float m=0.f;
    for(unsigned k=0;k<sizeof(feature);){
        unsigned i=k;
        while(feature[i]<254)i+=f[feature[i]]<=weight[i]?1u:jump[i];
        m+=weight[i];
        while(feature[k]!=254)++k;
        ++k;
    }
""" % (",".join(map(literal, weights)), ",".join(map(str, feature)), ",".join(map(str, jump)))
    return """#ifndef LP_ACTIVITY_V8_DETECTION_H
#define LP_ACTIVITY_V8_DETECTION_H
/* Experimental local recruitment score, not force or calibrated probability.
 * Use before PSD mean subtraction. Reset on refit, reconnect or gap >60 ms.
 * Predictions and reset must be called in the same translation unit. */
#define LP_ACTIVITY_RUNTIME_VERSION 8
#define LP_ACTIVITY_LOCAL_DETECTION 1
#define LP_ACTIVITY_V8_THRESHOLD_PERCENT %d
#include "core_type_def.h"
#if NUM_EMG_ZONES != 5
#error "Five raw PSD zones required"
#endif
%s
typedef struct {
    ma_local channel[3];
    uint16_t previous[3][5];
    float cache[3];
    uint8_t initialized, valid;
} lp_activity_v8_state;

static inline float ma_score(const float *f) {
    %s
    return .5f+.5f*m/(2.f+ma_abs(m));
}
static inline void lp_activity_v8_clear(lp_activity_v8_state *s) {
    volatile uint8_t *p=(volatile uint8_t*)s;
    for(unsigned i=0;i<sizeof(*s);++i)p[i]=0;
}
/* Set counted=1 only when a hardware counter confirms a fresh spectrum,
 * even if every power code is identical. Returns the three validity bits. */
static inline uint8_t lp_activity_v8_update(lp_activity_v8_state *s,const t_core *core,
                                              int counted,float out[3]){
    int fresh=counted || !s->initialized;
    for(unsigned c=0;c<3;++c) for(unsigned b=0;b<5;++b){
        uint16_t v=core->emg_psd[0][c][b];
        fresh |= v!=s->previous[c][b]; s->previous[c][b]=v;
    }
    if(fresh) {
        s->initialized=1; s->valid=0;
        for(unsigned c=0;c<3;++c) {
            float f[MA_INPUTS];
            const int valid=ma_frame(&s->channel[c],s->previous[c],f);
            if (%s) {
                s->valid|=(uint8_t)(1u<<c);
                float value=ma_score(f);
                s->cache[c]=%s;
            } else s->cache[c]=0.f;
        }
    }
    for(unsigned c=0;c<3;++c)out[c]=s->cache[c];
    return s->valid;
}
static lp_activity_v8_state ma_default;
static inline void lp_activity_v8_reset(void){lp_activity_v8_clear(&ma_default);}
static inline uint8_t lp_activity_v8_predict(const t_core *core,float scores[3]){
    return lp_activity_v8_update(&ma_default,core,0,scores);
}
#endif
""" % (
        threshold,
        kernel(min(model["inputs"]) < 16),
        body,
        "valid==1" if name == "quality" else "valid",
        "s->cache[c]+.65f*(value-s->cache[c])" if name == "filtered" else "value",
    )


HARNESS = """
#include "LP_ACTIVITY.h"
void run(unsigned n,const uint16_t *x,const uint8_t *gap,int counted,float *y,int16_t *pct) {
    t_core core={0};
    lp_activity_v8_reset();
    for(unsigned i=0;i<n;i++,y+=3){
        if(gap[i])lp_activity_v8_reset();
        for(unsigned c=0;c<3;c++) for(unsigned b=0;b<5;b++)core.emg_psd[0][c][b]=*x++;
        unsigned valid=lp_activity_v8_update(&ma_default,&core,counted,y);
        for(unsigned c=0;c<3;c++)*pct++=(valid&(1u<<c))?(int16_t)(100.f*y[c]):-1;
    }
}
"""


def compile_stream(path, build):
    fw.stand_ins(build, fw.core_dims(psd.RAW))
    shutil.copyfile(fw.TEMPLATES / "core_type_def.h", build / "core_type_def.h")
    shutil.copyfile(path, build / "LP_ACTIVITY.h")
    (build / "run.c").write_text(HARNESS)
    _compile(build, ["-DLEAN_LITE_HOST", "-shared", "-fPIC", "run.c", "-o", "run.so"])
    fn = ctypes.CDLL(str(build / "run.so")).run
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_uint, ptr("u2"), ptr("u1"), ctypes.c_int, ptr("f4"), ptr("i2")]
    fn.restype = None

    def run(raw, gap, counted=True):
        y = np.empty((len(raw), 3), "f4")
        q = np.empty_like(y, "i2")
        fn(
            len(raw),
            np.ascontiguousarray(raw, "u2"),
            np.ascontiguousarray(gap, "u1"),
            int(counted),
            y,
            q,
        )
        return y, q

    return run


def size(build, probe=None):
    if not (shutil.which("clang") and shutil.which("ld.lld") and shutil.which("size")):
        return dict(
            verified=False, reason="Install clang, lld and binutils for the Cortex-M4F link check."
        )
    (build / "path.c").write_text(probe or """
#include "LP_ACTIVITY.h"
uint8_t update(const t_core *p,float *scores,int counted,int reset) {
    if(reset)lp_activity_v8_reset();
    return lp_activity_v8_update(&ma_default,p,counted,scores);
}
""")
    (build / "math.h").write_text("")
    (build / "string.h").write_text("#include <stddef.h>\nvoid *memset(void *,int,size_t);\n")

    def call(*args):
        return subprocess.run(args, cwd=build, text=True, check=True, capture_output=True).stdout

    try:
        call(
            "clang",
            "--target=thumbv7em-none-eabihf",
            "-mcpu=cortex-m4",
            "-mfpu=fpv4-sp-d16",
            "-mfloat-abi=hard",
            "-Os",
            "-ffreestanding",
            "-ffp-contract=off",
            "-std=c99",
            "-DLEAN_LITE_HOST",
            "-I.",
            "-fstack-usage",
            "-c",
            "path.c",
            "-o",
            "path.o",
        )
        call("ld.lld", "-e", "update", "--gc-sections", "--no-undefined", "path.o", "-o", "path.elf")
        text, data, bss = map(int, call("size", "path.elf").splitlines()[1].split()[:3])
        frames = (build / "path.su").read_text().strip().splitlines()
        if text + data > 20480:
            raise ValueError("Linked V8 code and constants exceed 20 KiB")
        return dict(
            verified=True,
            linked_bytes=text + data,
            bss_bytes=bss,
            ram_bytes=bss + data,
            stack_upper_bytes=sum(int(row.split("\t")[1]) for row in frames),
            stack_frames=frames,
            toolchain=call("clang", "--version").splitlines()[0],
        )
    except subprocess.CalledProcessError as exc:
        return dict(verified=False, reason=exc.stderr[-400:])


def verify(path, model, name, threshold, a, idx):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = compile_stream(path, root)
        raw = a["raw"][idx]
        gap = a["gap"][idx].copy()
        gap[0] = True
        gap[1:] |= np.diff(idx) != 1
        x = a["x"][idx].reshape(-1, 32)
        val = predict(model, x).reshape(-1, 3)
        expected, valid = postprocess(val, a["valid"][idx], gap, name)
        target = quantify(expected, valid)
        independent_error = None
        if name == "local_logistic":
            from .oracle import linear

            independent = linear(model, raw, gap)
            independent_error = float(abs(independent - expected).max())
            np.testing.assert_allclose(independent, expected, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(quantify(independent, independent > 0), target)
        start = time.perf_counter()
        y, q = run(raw, gap)
        us = 1e6 * (time.perf_counter() - start) / len(y)
        error = float(abs(y - expected).max())
        if not np.isfinite(error) or error > 1e-5 or not np.array_equal(q, target):
            raise ValueError(
                f"Streaming score mismatch ({error}, {(q!=target).sum()} integer differences)"
            )
        for c in range(4):
            for est, truth in zip(
                episodes(q[:, c] if c < 3 else q.max(1), gap, threshold),
                episodes(target[:, c] if c < 3 else target.max(1), gap, threshold),
            ):
                np.testing.assert_array_equal(est, truth)
        np.testing.assert_array_equal(run(raw[:, [2, 0, 1]], gap)[1], q[:, [2, 0, 1]])
        # Repeated rows must not advance the state in the counter-free API.
        subset = raw[:10000]
        g = gap[: len(subset)]
        once = run(subset, g, False)[1]
        dup = np.repeat(g, 3)
        dup[1::3] = dup[2::3] = False
        np.testing.assert_array_equal(run(np.repeat(subset, 3, 0), dup, False)[1], np.repeat(once, 3, 0))
        return q, dict(
            frames=len(y),
            independent_python_max_error=independent_error,
            max_error=error,
            percent_mismatches=0,
            event_mismatches=0,
            repeated_rows_exact=True,
            channel_permutation_exact=True,
            host_us_per_frame=us,
            sha256=sha256(path.read_bytes()).hexdigest(),
            hardware=size(root),
        )
