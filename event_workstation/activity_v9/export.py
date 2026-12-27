"""One streaming model, measured as linked code plus constants."""

import ctypes
import re
import export_plus as EX
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np
from ..activity_v8 import export as previous
from ..activity_export import _compile
from .. import lp_activity as lp
from . import BINARY_TARGET, TARGET, encoder, train, metrics, oracle, replay, versions


BINARY_LINK = """
/* [4/4] Pade for exp(-abs(margin)/16), then four squarings. No libm or LUT. */
static inline float ma10_probability(float x){
    float z=ma9_limit(x<0.f?-x:x,0.f,16.f)*0.0625f;
    float z2=z*z;
    float even=1680.f+z2*(180.f+z2);
    float odd=z*(840.f+20.f*z2);
    float e=(even-odd)/(even+odd);
    for(unsigned i=0;i<4;i++)e*=e;
    return (x<0.f?e:1.f)/(1.f+e);
}
"""


def write_header(folder, model, inputs, *, binary=False, timed=False, lite=False, experimental=None, envelope=None, graded=False, stable=False):
    """Use export_plus scalar trees with only the local PSD adapter."""
    spec = versions.resolve(binary, timed, lite, graded=graded, stable=stable)
    names = encoder.names(lite)
    if (spec in (versions.V11, versions.V111, versions.V12)) != (envelope is not None):
        raise ValueError("V11 requires a fitted regression envelope")
    if experimental is not None and spec is not versions.V102:
        raise ValueError("Paired experimental exports require the PSD Lite feature pool")
    if any(i < 0 or i >= len(names) for i in inputs):
        raise ValueError("Feature index outside activity schema")
    info = dict(group_name="lp_activity", selected_indices=inputs, preprocessing="none")
    if binary:
        if list(model.classes_) != [0, 1] or EX._lgbm_sigmoid_parameter(model, model.booster_.dump_model()) != 1:
            raise ValueError("V10 requires binary labels 0 and 1 with the standard logistic link")
        info["target_class_id"] = 1
    artifact = dict(model=model, indices=inputs, preprocessing="none", shared_scalar=True)
    schema = folder / "feature_schema.json"
    lp.atomic_json(
        schema,
        dict(
            features=spec.features, feature_map=dict(enumerate(names)), selected_indices=inputs
        ),
    )
    path = folder / "LP_ACTIVITY.h"
    result = EX.export_to_c_header(artifact, info, path, schema, scalar_array_input=True, validate=True)
    size = result["total_static_data_bytes"]
    if not 0 < size <= train.TREE_BUDGET:
        raise ValueError("Tree payload exceeds the 20 KiB activity budget")
    generated = path.read_text()
    # The timestamp is the only non-reproducible line in export_plus.
    title = "V10 shared PSD binary" if binary else "V9 shared PSD regression"
    if timed:
        title = f"{spec.label} shared PSD binary / whole-hold selection" if binary else f"{spec.label} PSD regression / quiet and whole holds"
    generated = re.sub(r"(?m)^ \* Generated: .*?$", " * " + title, generated)
    indices = ",".join(map(str, inputs))
    version = 10 if binary else 9
    score = ("ma10_probability(lp_activity_predict_raw_score(input))" if binary
             else "ma9_limit(lp_activity_predict_raw_score(input),0.f,1.f)")
    flag = state = step = accessor = ""
    kernel = encoder.kernel(lite) + (BINARY_LINK if binary else "")
    target = BINARY_TARGET if binary else TARGET
    if envelope is not None:
        from . import level
        version = 12 if stable else 11
        target = "effort-zones-v111" if graded else "graded-quiet-v11"
        if stable:
            target = "steady-holds-v12"
        kernel += "\n" + level.kernel(envelope)
        state = "    ma11_envelope activity;\n"
        step = """            if(s->valid) s->cached=ma11_step(&s->activity,s->cached,f[7],f[23]);
            else s->activity.level=s->activity.output=s->activity.recent=s->activity.rise=s->activity.reported=0.f;
"""
    if stable:
        accessor = """/* Existing counter-aware V11 integrations can keep their call. */
static inline uint8_t lp_activity_v11_update(const t_core *core,int counted,float out[3]){
    return lp_activity_v12_update(core,counted,out);
}
"""
    if experimental is not None:
        from . import zero_runtime
        flag = """/* Bench only. Both legacy entry points return the original V10.2 result.
 * Read the candidate from lp_activity_get_zero_candidate after updating.
 * No tap, fit check, IMU, contact markers or other electrodes enter the score. */
#define LP_ACTIVITY_ZERO_CANDIDATE 1
"""
        state = "    ma10_stable_state level;\n"
        step = """            if(s->valid) ma10_zero_step(&s->level,s->cached,f);
            else s->level.wake=s->level.drive=s->level.peak=s->level.last=0.f;
"""
        kernel += "\n" + zero_runtime.kernel(*experimental)
        accessor = """
/* Read only. Validity bit c is set for valid channel c, zero-based.
 * Call in the same translation unit as the regular V10.2 update. */
static inline uint8_t lp_activity_get_zero_candidate(float out[LP_ACTIVITY_NUM_OUTPUTS]){
    uint8_t valid=0;
    for(unsigned c=0;c<3;c++){
        out[c]=ma9_channels[c].level.last;
        valid|=(uint8_t)(ma9_channels[c].valid<<c);
    }
    return valid;
}
"""
    path.write_text("""#ifndef LP_ACTIVITY_V%d_H
#define LP_ACTIVITY_V%d_H
/* %s / %s / %s
 * %s Raw PSD before centering.
 * Reset in the same translation unit on startup, refit, reconnect or gap >150 ms.
 * Warmup and invalid spectra return zero. Use validity bits to distinguish these.
 * Compile with -ffp-contract=off and without fast-math for reproducible scores. */
%s#define LP_ACTIVITY_RUNTIME_VERSION %d
#define LP_ACTIVITY_%s
#define LP_ACTIVITY_NUM_OUTPUTS 3
#define LP_ACTIVITY_STATIC_MODEL_BYTES %du
#include "core_type_def.h"
#if NUM_EMG_ZONES != 5
#error "Five raw PSD zones required"
#endif
%s
%s
typedef struct {
    ma9_local state;
%s    uint16_t last[5];
    float cached;
    uint8_t seen, valid;
} ma9_unit;
static ma9_unit ma9_channels[3];

static inline float ma9_score(const float *f){
    static const uint8_t selected[LP_ACTIVITY_SCALAR_INPUTS]={%s};
    float input[LP_ACTIVITY_SCALAR_INPUTS];
    for(unsigned j=0;j<LP_ACTIVITY_SCALAR_INPUTS;j++)input[j]=f[selected[j]];
    return %s;
}
static inline void lp_activity_reset(void){
    volatile uint8_t *p=(volatile uint8_t*)ma9_channels;
    for(unsigned i=0;i<sizeof(ma9_channels);i++)p[i]=0;
}
/* counted=1 only once per counter-confirmed fresh 3x5 spectrum. */
static inline uint8_t lp_activity_v%d_update(const t_core *core,int counted,float out[3]){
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
%s        }
        out[c]=s->cached;
        valid|=(uint8_t)(s->valid<<c);
    }
    return valid;
}
static inline void lp_activity_predict_probabilities(const t_core *p_core,float out[LP_ACTIVITY_NUM_OUTPUTS]){
    (void)lp_activity_v%d_update(p_core,0,out);
}
%s#endif
""" % (version, version, spec.schema, spec.features,
       target, "Per-channel activity estimate. Not a force measurement." if stable else
       "Experimental local activation evidence. Uncalibrated.", flag, version, spec.revision, size, generated,
       kernel, state, indices, score, version, step, version, accessor))
    return size


def compile_stream(path, build, *, candidate=False):
    fw = previous.fw
    fw.stand_ins(build, fw.core_dims(previous.psd.RAW))
    (build / "core_type_def.h").write_bytes((fw.TEMPLATES / "core_type_def.h").read_bytes())
    (build / "LP_ACTIVITY.h").write_bytes(path.read_bytes())
    (build / "run.c").write_text("""
#include "LP_ACTIVITY.h"
#if LP_ACTIVITY_RUNTIME_VERSION == 10
#define lp_activity_v9_update lp_activity_v10_update
#elif LP_ACTIVITY_RUNTIME_VERSION == 11
#define lp_activity_v9_update lp_activity_v11_update
#elif LP_ACTIVITY_RUNTIME_VERSION == 12
#define lp_activity_v9_update lp_activity_v12_update
#endif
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
#ifdef READ_ZERO_CANDIDATE
        valid=lp_activity_get_zero_candidate(y);
#endif
        for(unsigned c=0;c<3;c++)*pct++=(valid&(1u<<c))?(int16_t)(100.f*y[c]):-1;
    }
}
""")
    flags = ["-DREAD_ZERO_CANDIDATE"] if candidate else []
    _compile(build, ["-DLEAN_LITE_HOST", *flags, "-shared", "-fPIC", "run.c", "-o", "run.so"])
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
#if LP_ACTIVITY_RUNTIME_VERSION == 10
#define lp_activity_v9_update lp_activity_v10_update
#elif LP_ACTIVITY_RUNTIME_VERSION == 11
#define lp_activity_v9_update lp_activity_v11_update
#elif LP_ACTIVITY_RUNTIME_VERSION == 12
#define lp_activity_v9_update lp_activity_v12_update
#endif
uint8_t update(const t_core *core,float *scores,int counted,int reset){
    if(reset)lp_activity_reset();
    return lp_activity_v9_update(core,counted,scores);
}
"""


def verify(folder, model, inputs, a, meta, idx, x, valid, *, binary=False, envelope=None, change=None, rise=None):
    path = folder / "LP_ACTIVITY.h"
    margin = oracle.predict(model, x)
    scores = oracle.probability(margin) if binary else margin.clip(0, 1)
    if binary:
        np.testing.assert_allclose(scores, train.common._predict(model, x, train.threads()),
                                   rtol=0, atol=1e-5)
    values = np.where(valid, scores.reshape(valid.shape), -1.0)
    raw = a["raw"][idx]
    reset = meta["reset"][idx]
    counted = meta["counted"][idx]
    if envelope is not None:
        from . import level
        values = level.Stream(raw, reset, counted, valid, change, rise).apply(values, envelope)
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
        field = replay.checks(run, joint=True) if envelope is not None else replay.checks(run)
    trace = []
    for c in range(3):
        for score in (15, 39, 40, 75):
            ix = np.flatnonzero(q[:, c] == score)
            if not len(ix):
                continue
            j = ix[0]
            trace.append(
                dict(
                    frame=int(idx[j]),
                    channel=c,
                    raw=raw[j, c].tolist(),
                    features=x[j * 3 + c].tolist(),
                    margin=float(margin[j * 3 + c]),
                    python=float(values[j, c]),
                    exported=float(y[j, c]),
                    percent=int(q[j, c]),
                )
            )
    return q, dict(
        frames=len(raw),
        field=field,
        max_error=0,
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


def validate(folder, *, binary=False, timed=False, lite=False, graded=False, stable=False):
    report = lp.read_json(folder / "report.json")
    model = lp.read_json(folder / "model.json")
    path = folder / "LP_ACTIVITY.h"
    header = path.read_bytes()
    lines = header.decode().splitlines()
    spec = versions.resolve(binary, timed, lite, graded=graded, stable=stable)
    if spec in (versions.V11, versions.V111, versions.V12):
        from . import regression
        return regression.validate(folder, spec)
    if timed:
        if (not binary or not isinstance(report, dict) or report.get("schema") != spec.schema
                or not report["timing"]["development"]["events"]
                or model["tuning"] != report["chosen"]["params"]
                or model["parameters"] != train.fit_parameters(model["tuning"], model["inputs"])):
            raise ValueError(f"Incompatible {spec.label} binary export")
    if lite:
        indices = model["inputs"]
        if (report["candidates"] != len(encoder.LITE_NAMES)
                or any(i < 0 or i >= len(encoder.LITE_NAMES) for i in indices)
                or model["input_names"] != [encoder.LITE_NAMES[i] for i in indices]
                or model["input_names"] != report["inputs"]
                or "#define MA9_PSD_LITE 1" not in lines):
            raise ValueError("Incompatible V10.2 PSD feature map")
    arm = report["parity"]["arm"]
    if (
        report["schema"] != spec.schema
        or model["schema"] != spec.schema
        or model["objective"] != spec.objective
        or report["winner"] != ("binary" if binary else "regression")
        or report["tree_bytes"] != model["model_bytes"]
        or not 0 < report["tree_bytes"] <= train.TREE_BUDGET
        or (arm["verified"] and not 0 < arm["linked_bytes"] <= train.MAX_BYTES)
        or report["objective"] != model["objective"]
        or model["pose_balance"] != report["chosen"]["params"]["pose_balance"]
        or model["features"] != spec.features
        or report["features"] != spec.features
        or model["target"] != (BINARY_TARGET if binary else TARGET)
        or report["target"] != model["target"]
        or report["parity"]["integer_mismatches"] != 0
        or model["name"] != report["winner"]
        or model["refit_weights"] != train.REFIT_WEIGHTS
        or report["refit"]["weights"] != model["refit_weights"]
        or model["snapshot"] != report["snapshot"]["id"]
        or model["inputs"] != report["selected_indices"]
        or f"#define LP_ACTIVITY_RUNTIME_VERSION {10 if binary else 9}" not in lines
        or "#define LP_ACTIVITY_" + spec.revision not in lines
        or sha256(header).hexdigest() != report["parity"]["header_sha256"]
    ):
        raise ValueError("Incompatible V10 binary export" if binary else "Incompatible V9 regression export")
    return path
