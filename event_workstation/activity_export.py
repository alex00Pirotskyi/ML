"""One export_plus boosted regressor, evaluated independently on three electrodes."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

import export_plus as EX
import export_tap_bundle as FW

from . import activity_psd as psd


def _adapter(selected, size):
    # The schema uses CH1 as a placeholder for the electrode being evaluated.
    loads = []
    for j, name in enumerate(selected):
        match = re.fullmatch(r"p_core->activity_psd\[CH1\]\[([0-9]+)\]", name)
        if not match or int(match[1]) >= psd.COUNT:
            raise ValueError(f"Invalid per-channel PSD feature: {name}")
        loads.append(f"        features[{j}] = context[channel][{int(match[1])}];")
    kernel = Path(__file__).with_name("activity_psd.h").read_text()
    runtime = Path(__file__).with_name("activity_runtime.h").read_text()
    return f"""
/* Task: MULTI_OUTPUT_REGRESSOR. The same scalar ensemble is reused three times.
 * LP_ACTIVITY_SCALAR_INPUTS is per channel. Array input is CH1, then CH2, then CH3,
 * each in the order of the loads below. On invalid input all outputs become NaN.
 * Compile without fast-math or finite-math-only, with -ffp-contract=off. */
#define LP_ACTIVITY_STATIC_MODEL_BYTES {size}u
#define LP_ACTIVITY_NUM_OUTPUTS 3u
#define LP_ACTIVITY_NUM_FEATURES (LP_ACTIVITY_NUM_OUTPUTS * LP_ACTIVITY_SCALAR_INPUTS)
#define LP_ACTIVITY_ARRAY_INPUTS LP_ACTIVITY_NUM_FEATURES
#define LP_ACTIVITY_OUTPUT_CH1_ACTIVITY 0u
#define LP_ACTIVITY_OUTPUT_CH2_ACTIVITY 1u
#define LP_ACTIVITY_OUTPUT_CH3_ACTIVITY 2u

LP_ACTIVITY_FORCE_INLINE int lp_activity_invalid(float *out)
{{
    if (out != 0) {{
        for (unsigned i = 0; i < LP_ACTIVITY_NUM_OUTPUTS; ++i) out[i] = NAN;
    }}
    return 0;
}}

LP_ACTIVITY_FORCE_INLINE int lp_activity_channel(const float *features, float *out)
{{
    for (unsigned j = 0; j < LP_ACTIVITY_SCALAR_INPUTS; ++j) {{
        if (!isfinite(features[j])) return 0;
    }}
    const float value = lp_activity_predict_raw_score(features);
    if (!isfinite(value)) return 0;
    *out = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
    return 1;
}}

LP_ACTIVITY_FORCE_INLINE int lp_activity_predict_probabilities_array(
    const float features[LP_ACTIVITY_ARRAY_INPUTS], float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    if (features == 0 || out == 0) return lp_activity_invalid(out);
    for (unsigned i = 0; i < LP_ACTIVITY_NUM_OUTPUTS; ++i) {{
        if (!lp_activity_channel(features + i * LP_ACTIVITY_SCALAR_INPUTS, out + i))
            return lp_activity_invalid(out);
    }}
    return 1;
}}

#ifndef LP_ACTIVITY_ARRAY_ONLY
#include "core_type_def.h"
#if NUM_EMG_ZONES != 5
#error "LP activity requires the five original EMG PSD zones"
#endif
{kernel}
{runtime}

/* Supply one reset state per sensor stream. Update once per fresh EMG
 * spectrum, with the original log codes before PSD mean subtraction. */
LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_with_state_and_fit(
    lp_activity_state_t *state, const t_core* p_core, const float *fit,
    float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    if (out == 0) return;
    if (state == 0 || p_core == 0) {{
        lp_activity_invalid(out);
        return;
    }}
    /* t_core may be packed. Avoid unaligned pointers into its fields. */
    uint16_t raw[3][5];
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned z = 0; z < 5; ++z) raw[c][z] = p_core->emg_psd[0][c][z];
    int fresh = !state->initialized;
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned z = 0; z < 5; ++z)
            fresh |= state->previous[c][z] != raw[c][z];
    if (fresh)
        for (unsigned c = 0; c < 3; ++c)
            lp_activity_contact_step(state, c, raw[c], fit);
    unsigned lost = 0, valid = 0;
    for (unsigned c = 0; c < 3; ++c)
        lost += state->contact[c].blocked || (fit && !(fit[c] > .20f && fit[c] <= 1.f));
    float context[3][LP_PSD_COUNT];
    lp_psd_step(state, raw, context);
    float rise[3];
    for (unsigned c = 0; c < 3; ++c) rise[c] = lp_activity_rise(context[c]);
    float median_rise = lp_activity_median(rise[0], rise[1], rise[2]);
    float median_db = lp_activity_median(state->contact[0].level, state->contact[1].level,
                                         state->contact[2].level);
    float features[LP_ACTIVITY_SCALAR_INPUTS];
    for (unsigned channel = 0; channel < LP_ACTIVITY_NUM_OUTPUTS; ++channel) {{
        if (lost >= 2 || state->contact[channel].blocked || state->channel[channel].count < 46 ||
            (fit && !(fit[channel] > .20f && fit[channel] <= 1.f))) {{
            if (fresh) {{
                state->contact[channel].filtered = 0.f;
                state->contact[channel].active = 0;
                state->contact[channel].held = 0;
                state->contact[channel].falling = 0;
                state->contact[channel].plateau = 0.f;
            }}
            out[channel] = 0.f;
            continue;
        }}
        valid |= 1u << channel;
{chr(10).join(loads)}
        if (!lp_activity_channel(features, out + channel)) {{
            lp_activity_invalid(out);
            return;
        }}
        out[channel] = lp_activity_level(&state->contact[channel], fresh, out[channel],
                                         rise[channel], median_rise, median_db, lost, context[channel]);
    }}
    lp_activity_pair_step(state, fresh, valid, out);
}}

LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_with_state(
    lp_activity_state_t *state, const t_core* p_core, float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    lp_activity_predict_with_state_and_fit(state, p_core, 0, out);
}}

/* Single-stream convenience API. Call both functions from the same C file.
 * Reset at stream start and after a reconnect or a change of wearer. */
static lp_activity_state_t lp_activity_default_state;

LP_ACTIVITY_FORCE_INLINE void lp_activity_reset(void)
{{
    lp_psd_reset(&lp_activity_default_state);
}}

/* fit[c] is FIT_3CH in [0,1], high means connected. Call only one API per frame. */
LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_with_fit(
    const t_core* p_core, const float fit[3], float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    lp_activity_predict_with_state_and_fit(&lp_activity_default_state, p_core, fit, out);
}}

LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_probabilities(
    const t_core* p_core, float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    lp_activity_predict_with_state(&lp_activity_default_state, p_core, out);
}}

LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_activity(
    const t_core* p_core, float out[LP_ACTIVITY_NUM_OUTPUTS])
{{
    lp_activity_predict_probabilities(p_core, out);
}}
#endif
"""


def _compile(build, args):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("LP activity export needs a host C compiler (cc, gcc or clang)")
    result = subprocess.run(
        [cc, "-std=c99", "-Os", "-ffp-contract=off", "-fno-fast-math", "-Wall",
         "-Wextra", "-Werror", *args], cwd=build, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("LP activity C compile failed: " + result.stderr[-3000:])


def _check_array(build, x, expected):
    (build / "array.c").write_text(
        '#define LP_ACTIVITY_ARRAY_ONLY\n#include "LP_ACTIVITY.h"\n'
        'int check(const float *x,float *y){return lp_activity_predict_probabilities_array(x,y);}\n')
    _compile(build, ["-shared", "-fPIC", "array.c", "-o", "array.so", "-lm"])
    check = ctypes.CDLL(str(build / "array.so")).check
    ptr = ctypes.POINTER(ctypes.c_float)
    check.argtypes = [ptr, ptr]
    check.restype = ctypes.c_int
    pred = np.empty(expected.shape, dtype=np.float32)
    for row, values in zip(x, pred):
        if not check(row.ctypes.data_as(ptr), values.ctypes.data_as(ptr)):
            raise RuntimeError("Compiled LP activity model rejected finite input")
    error = float(np.max(np.abs(expected - pred)))
    if not np.isfinite(error) or error > 7.5e-5:
        raise ValueError(f"Compiled LP activity parity failed: {error:g}")
    for i, bad in enumerate((np.nan, np.inf, -np.inf)):
        sample = x[0].copy()
        sample[i, -1] = bad
        result = np.zeros(3, dtype=np.float32)
        if check(sample.ctypes.data_as(ptr), result.ctypes.data_as(ptr)) or not np.isnan(result).all():
            raise RuntimeError("Compiled LP activity model accepted nonfinite input")
    return dict(status="passed", samples=len(x), max_abs_error=error, nonfinite_rejected=True)


def _core_size(build, selected):
    """Compile the firmware API with the repo's t_core and TAP hardware stand-ins."""
    FW.stand_ins(build, FW.core_dims(selected))
    shutil.copyfile(FW.TEMPLATES / "core_type_def.h", build / "core_type_def.h")
    (build / "firmware_tu.c").write_text(
        # The freestanding math.h stand-in in FW.arm_size omits C99 NAN/isfinite.
        '#ifdef __arm__\n#define NAN __builtin_nanf("")\n'
        '#define isfinite(x) __builtin_isfinite(x)\n#endif\n'
        '#include "LP_ACTIVITY.h"\n'
        'void reset(void){lp_activity_reset();}\n'
        'void check(const t_core *p, const float *fit, float *out){lp_activity_predict_with_fit(p, fit, out);}\n')
    _compile(build, ["-DLEAN_LITE_HOST", "-c", "firmware_tu.c", "-o", "core.o"])
    size = shutil.which("size") or shutil.which("llvm-size")
    host = host_bss = None
    if size:
        report = subprocess.check_output([size, str(build / "core.o")], text=True)
        text, data, host_bss = map(int, report.splitlines()[1].split()[:3])
        host = text + data  # includes rodata
    arm = FW.arm_size(build, build, build)
    cortex = arm["text"] + arm["data"] if arm and "text" in arm else None
    return dict(object_bytes=host, object_bss_bytes=host_bss, cortex_m4f_bytes=cortex,
                cortex_m4f_bss_bytes=arm.get("bss") if arm else None,
                cross_compile_error=arm.get("error") if arm else None,
                object_scope="Standalone -Os t_core predictor and reset, code and constants before linking. "
                             "BSS reported separately. Excludes stack and caller-owned t_core.")


def export_activity(artifact, info, out, selected, validation_x, expected, budget):
    """Publish the header only after the shared scalar model and three-output ABI pass."""
    out = Path(out)
    schema = out / "feature_schema.json"
    mapping = json.loads(schema.read_text())["feature_map"]
    indices = info.get("selected_indices", artifact.get("indices", []))
    if list(selected) != [mapping[str(i)] for i in indices]:
        raise ValueError("LP activity selected feature names differ from the export schema")
    x = np.ascontiguousarray(validation_x, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float64)
    if (x.ndim != 3 or not len(x) or x.shape[1:] != (3, len(selected))
            or expected.shape != x.shape[:2] or not np.isfinite(x).all()
            or not np.isfinite(expected).all() or np.any((expected < 0) | (expected > 1))):
        raise ValueError("Expected finite [rows,3,features] and clipped [rows,3] predictions")
    size = EX.estimate_compact_tree_payload(artifact)["total_static_data_bytes"]
    if not 0 < size <= budget:
        raise ValueError("LP activity static model exceeds budget")

    destination = out / "LP_ACTIVITY.h"
    with tempfile.TemporaryDirectory(dir=out) as folder:
        build = Path(folder).resolve()
        header = build / destination.name
        export = EX.export_to_c_header(
            artifact, dict(info, group_name="lp_activity"), header, schema,
            scalar_array_input=True, validate=True)
        if export["total_static_data_bytes"] != size:
            raise RuntimeError("LP activity export size differs from model estimator")
        source, guard, _ = header.read_text().rpartition("#endif /* LP_ACTIVITY_MODEL_H */")
        if not guard:
            raise RuntimeError("Missing LP activity export guard")
        wrapper = _adapter(selected, size)
        header.write_text(source + wrapper + guard + "\n")
        parity = _check_array(build, x, expected)
        parity.update(_core_size(build, selected))
        footprint = parity["cortex_m4f_bytes"] or parity["object_bytes"]
        if not footprint:
            raise RuntimeError("LP activity export needs size or llvm-size to verify the compiled budget")
        if footprint > budget:
            raise ValueError("Compiled LP activity predictor exceeds budget")
        header.replace(destination)

    export.update(task="MULTI_OUTPUT_REGRESSOR", base_task=export["task"],
                  shared_scalar=True, output_count=3, output_path=str(destination),
                  output_names=["CH1_ACTIVITY", "CH2_ACTIVITY", "CH3_ACTIVITY"],
                  selected_indices=list(map(int, indices)), selected_feature_names=list(selected),
                  array_input_order="channel-major", array_input_count=3 * len(selected),
                  core_adapter_feature_array_bytes=4 * len(selected),
                  core_adapter_psd_arrays_bytes=3 * (5 * 2 + psd.COUNT * 4),
                  core_input="Original emg_psd[0] log codes (3 channels x 5 zones), once per new EMG frame",
                  core_reset_function="lp_activity_reset", core_fit_function="lp_activity_predict_with_fit",
                  runtime_version=7, array_scope="Base regression before contact and sustained level processing",
                  core_state_function="lp_activity_predict_with_state",
                  array_function="lp_activity_predict_probabilities_array",
                  core_function="lp_activity_predict_probabilities",
                  array_only_macro="LP_ACTIVITY_ARRAY_ONLY", decision_threshold=None,
                  finite_input_policy="failure_status_and_all_nan_outputs")
    return export, parity
