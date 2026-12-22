"""One streaming classifier, measured as linked code plus constants."""

import ctypes
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np
from ..activity_v8 import export as previous
from ..activity_export import _compile
from .. import lp_activity as lp
from . import SCHEMA, FEATURES, TEACHER, encoder, train, metrics


def header(model):
    lit = previous.literal
    terms = "\n".join(f"    m += {lit(w)} * f[{i}];" for i, w in zip(model["inputs"], model["weights"]))
    return """#ifndef LP_ACTIVITY_V9_H
#define LP_ACTIVITY_V9_H
/* %s / %s / %s
 * Experimental local activation evidence. Uncalibrated. Raw PSD before centering.
 * Reset in the same translation unit on startup, refit, reconnect or gap >150 ms.
 * Warmup and invalid spectra return zero. Use validity bits to distinguish these.
 * Compile with -ffp-contract=off and without fast-math for reproducible scores. */
#define LP_ACTIVITY_RUNTIME_VERSION 9
#define LP_ACTIVITY_NUM_OUTPUTS 3
#include "core_type_def.h"
#if NUM_EMG_ZONES != 5
#error "Five raw PSD zones required"
#endif
%s
typedef struct {
    ma9_local state;
    uint16_t last[5];
    float cached;
    uint8_t seen, valid;
} ma9_unit;
static ma9_unit ma9_channels[3];

static inline float ma9_score(const float *f){
    float m = %s;
%s
    return .5f + .5f*m/(4.f+ma9_abs(m));
}
static inline void lp_activity_reset(void){
    volatile uint8_t *p=(volatile uint8_t*)ma9_channels;
    for(unsigned i=0;i<sizeof(ma9_channels);i++)p[i]=0;
}
/* counted=1 only once per counter-confirmed fresh 3x5 spectrum. */
static inline uint8_t lp_activity_v9_update(const t_core *core,int counted,float out[3]){
    uint8_t valid=0;
    for(unsigned c=0;c<3;c++){
        ma9_unit *s=&ma9_channels[c];
        int fresh=counted || !s->seen;
        for(unsigned b=0;b<5;b++){
            uint16_t code=core->emg_psd[0][c][b];
            fresh |= code!=s->last[b];
            s->last[b]=code;
        }
        if(fresh){
            float f[MA9_DIM];
            s->seen=1;
            s->valid=(uint8_t)ma9_encode(&s->state,s->last,f);
            s->cached=s->valid ? ma9_score(f) : 0.f;
        }
        out[c]=s->cached;
        valid|=(uint8_t)(s->valid<<c);
    }
    return valid;
}
static inline void lp_activity_predict_probabilities(const t_core *p_core,float out[LP_ACTIVITY_NUM_OUTPUTS]){
    (void)lp_activity_v9_update(p_core,0,out);
}
#endif
""" % (SCHEMA, FEATURES, TEACHER, encoder.kernel(min(model["inputs"]) < 16), lit(model["bias"]), terms)


def compile_stream(path, build):
    fw = previous.fw
    fw.stand_ins(build, fw.core_dims(previous.psd.RAW))
    (build / "core_type_def.h").write_bytes((fw.TEMPLATES / "core_type_def.h").read_bytes())
    (build / "LP_ACTIVITY.h").write_bytes(path.read_bytes())
    (build / "run.c").write_text("""
#include "LP_ACTIVITY.h"
void run(unsigned n,const uint16_t *x,const uint8_t *reset,const uint8_t *counted,float *y,int16_t *pct) {
    t_core core={0};
    for(unsigned i=0;i<n;i++,y+=3){
        if(reset[i])lp_activity_reset();
        for(unsigned c=0;c<3;c++)for(unsigned b=0;b<5;b++)core.emg_psd[0][c][b]=*x++;
        unsigned valid=0;
        if(counted[i])valid=lp_activity_v9_update(&core,1,y);
        else{
            lp_activity_predict_probabilities(&core,y);
            for(unsigned c=0;c<3;c++)valid|=ma9_channels[c].valid<<c;
        }
        for(unsigned c=0;c<3;c++)*pct++=(valid&(1u<<c))?(int16_t)(100.f*y[c]):-1;
    }
}
""")
    _compile(build, ["-DLEAN_LITE_HOST", "-shared", "-fPIC", "run.c", "-o", "run.so"])
    f = ctypes.CDLL(str(build / "run.so")).run
    ptr = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_uint, ptr("u2"), ptr("u1"), ptr("u1"), ptr("f4"), ptr("i2")]
    f.restype = None

    def run(raw, reset, counted=False):
        n = len(raw)
        if raw.shape != (n, 3, 5) or np.shape(reset) != (n,):
            raise ValueError("Invalid replay dimensions")
        y = np.empty((n, 3), "f4")
        q = np.empty_like(y, "i2")
        f(
            n,
            np.ascontiguousarray(raw, "u2"),
            np.ascontiguousarray(reset, "u1"),
            np.ascontiguousarray(np.broadcast_to(counted, (n,)), "u1"),
            y,
            q,
        )
        return y, q

    return run


PROBE = """
#include "LP_ACTIVITY.h"
uint8_t update(const t_core *core,float *scores,int counted,int reset){
    if(reset)lp_activity_reset();
    return lp_activity_v9_update(core,counted,scores);
}
"""


def verify(folder, model, a, meta, idx, values):
    path = folder / "LP_ACTIVITY.h"
    path.write_text(header(model))
    raw = a["raw"][idx]
    reset = meta["reset"][idx]
    counted = meta["counted"][idx]
    assert reset[0] and reset[1:][np.diff(idx) != 1].all()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = compile_stream(path, root)
        start = time.perf_counter()
        y, q = run(raw, reset, counted)
        us = (time.perf_counter() - start) * 1e6 / len(y)
        np.testing.assert_array_equal(q, metrics.quantize(values))
        np.testing.assert_array_equal(y, np.maximum(0.0, values))
        assert np.all((y >= 0) & (y <= 1))
        for perm in ([2, 0, 1], [1, 2, 0]):
            yp, qp = run(raw[:, perm], reset, counted)
            np.testing.assert_array_equal(yp, y[:, perm])
            np.testing.assert_array_equal(qp, q[:, perm])
        rng = np.random.default_rng(903)
        for c in range(3):
            alternate = raw.copy()
            alternate[:, (c + 1) % 3] = 0
            alternate[:, (c + 2) % 3] = rng.integers(0, 65536, (len(raw), 5), "u2")
            yp, qp = run(alternate, reset, counted)
            np.testing.assert_array_equal(yp[:, c], y[:, c])
            np.testing.assert_array_equal(qp[:, c], q[:, c])
        doubled = lambda v: np.column_stack([v, np.zeros_like(v)]).ravel()
        d, p = run(raw.repeat(2, axis=0), doubled(reset), doubled(counted))
        np.testing.assert_array_equal(d, y.repeat(2, axis=0))
        np.testing.assert_array_equal(p, q.repeat(2, axis=0))
        np.testing.assert_array_equal(run(raw, reset, counted)[0], y)
        size = previous.size(root, probe=PROBE)
    independent_error = None
    if model["inputs"] == list(range(16, 24)):
        from .oracle import replay

        independent = replay(model, raw, reset, counted)
        independent_error = float(np.max(abs(independent - values)))
        np.testing.assert_allclose(independent, values, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(metrics.quantize(independent), q)
    x, _ = encoder.encode(raw, reset, counted)
    trace = []
    for c in range(3):
        for score in (15, 39, 40, 75):
            ix = np.flatnonzero(q[:, c] == score)
            if not len(ix):
                continue
            j = ix[0]
            f = x[j, c]
            margin = np.float32(model["bias"])
            for k, w in zip(model["inputs"], model["weights"]):
                margin += np.float32(w) * f[k]
            trace.append(
                dict(
                    frame=int(idx[j]),
                    channel=c,
                    raw=raw[j, c].tolist(),
                    features=f[model["inputs"]].tolist(),
                    margin=float(margin),
                    python=float(values[j, c]),
                    exported=float(y[j, c]),
                    percent=int(q[j, c]),
                )
            )
    return dict(
        frames=len(raw),
        max_error=0,
        numpy_error=independent_error,
        integer_mismatches=0,
        permutation=True,
        reset=True,
        isolation=True,
        duplicates=True,
        host_us_per_triplet=us,
        board_us=None,
        arm=size,
        header_sha256=sha256(path.read_bytes()).hexdigest(),
        trace=trace,
    )


def validate(folder):
    report = lp.read_json(folder / "report.json")
    model = lp.read_json(folder / "model.json")
    path = folder / "LP_ACTIVITY.h"
    if (
        report["schema"] != SCHEMA
        or model["features"] != FEATURES
        or model["teacher"] != TEACHER
        or model["snapshot"] != report["snapshot"]["id"]
        or path.read_text() != header(model)
        or sha256(path.read_bytes()).hexdigest() != report["parity"]["header_sha256"]
    ):
        raise ValueError("Incompatible V9 export")
    return path
