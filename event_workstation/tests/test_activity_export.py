import ctypes
import json
import subprocess

import numpy as np
import pytest
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from event_workstation.activity_export import export_activity
import export_plus as EX
import export_tap_bundle as FW


def _case(path, family="lgbm"):
    selected = ["p_core->cload_lite.xm[CH1]", "p_core->wl[CH1]",
                "p_core->diff(p_core->emg_psd[0][CH1][0], p_core->emg_psd[0][CH1][1])",
                "p_core->ratio(p_core->emg_psd[0][CH1][1], p_core->emg_psd[0][CH1][0])",
                "p_core->acc_rate[X][0]"]
    mapping = dict(enumerate(["unused", *selected]))
    (path / "feature_schema.json").write_text(json.dumps({"feature_map": mapping}))
    rng = np.random.default_rng(815)
    raw = rng.integers(0, 1000, size=(150, 3, 5)).astype(np.float32)
    raw[:, :, 0] -= 500
    raw[:, :, 4] = raw[:, 0:1, 4] % 127
    x = raw.copy()
    x[:, :, 2] = raw[:, :, 2] - raw[:, :, 3]
    x[:, :, 3] = (raw[:, :, 3]+1) / (raw[:, :, 2]+1)
    rows = x.reshape(-1, len(selected))
    y = (rows[:, 0] + rows[:, 1] + rows[:, 2] + 0.5 * rows[:, 4]) / 1000
    model = (LGBMRegressor(n_estimators=12, num_leaves=8, n_jobs=1, verbosity=-1)
             if family == "lgbm" else XGBRegressor(n_estimators=12, max_depth=3, n_jobs=1))
    model.fit(rows, y)
    pred = model.booster_.predict(rows) if family == "lgbm" else model.predict(rows)
    indices = list(range(1, len(mapping)))
    artifact = dict(model=model, indices=indices, preprocessing="none")
    info = dict(group_name="lp_activity", selected_indices=indices)
    return (artifact, info, path, selected, x, np.clip(pred.reshape(-1, 3), 0, 1)), raw


@pytest.mark.parametrize("family", ["lgbm", "xgb"])
def test_activity_shared_tree_and_compiled_firmware_api(tmp_path, family):
    args, raw = _case(tmp_path, family)
    export, parity = export_activity(*args, budget=20480)
    assert export["base_task"] == "REGRESSOR" and export["shared_scalar"]
    assert export["output_count"] == 3 and export["task"] == "MULTI_OUTPUT_REGRESSOR"
    assert export["total_static_data_bytes"] == EX.estimate_compact_tree_payload(args[0])["total_static_data_bytes"]
    assert parity["status"] == "passed" and parity["nonfinite_rejected"]
    assert parity["samples"] == len(raw)
    if parity["object_bytes"] is not None:
        assert export["total_static_data_bytes"] <= parity["object_bytes"] < 20480
    # In addition to the checked array, replay the original integer fields via
    # the real packed firmware template, including helper functions.
    FW.stand_ins(tmp_path, FW.core_dims(args[3]))
    (tmp_path / "check.c").write_text("""
#include "LP_ACTIVITY.h"
static int16_t diff(uint16_t a, uint16_t b) {return (int16_t)(a-b);}
static float ratio(uint16_t a, uint16_t b) {return (a+1.0f)/(b+1.0f);}
void replay(const float *raw, float *out) {
    t_core core = {.diff = diff, .ratio = ratio};
    for (unsigned i=0; i<3; i++) {
        core.cload_lite.xm[i] = raw[i*5];
        core.wl[i] = raw[i*5+1];
        core.emg_psd[0][i][0] = raw[i*5+2];
        core.emg_psd[0][i][1] = raw[i*5+3];
    }
    core.acc_rate[X][0] = raw[4];
    lp_activity_predict_probabilities(&core, out);
}
""")
    subprocess.run(["cc", "-DLEAN_LITE_HOST", "-I.", "-I", str(FW.TEMPLATES), "-std=c99",
                    "-shared", "-fPIC", "-Os", "check.c", "-o", "check.so"],
                   check=True, cwd=tmp_path)
    replay = ctypes.CDLL(str(tmp_path / "check.so")).replay
    ptr = ctypes.POINTER(ctypes.c_float)
    replay.argtypes = [ptr, ptr]
    replay.restype = None
    out = np.empty((len(raw), 3), np.float32)
    for row, scores in zip(raw, out):
        replay(row.ctypes.data_as(ptr), scores.ctypes.data_as(ptr))
    np.testing.assert_allclose(out, args[-1], atol=7.5e-5)
    assert np.ptp(out, axis=1).max() > 0.5
    assert np.all((out >= 0) & (out <= 1))


def test_activity_does_not_publish_invalid_exports(tmp_path):
    args, _ = _case(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        export_activity(*args, budget=80)
    with pytest.raises(ValueError, match="parity"):
        export_activity(*args[:-1], np.zeros_like(args[-1]), budget=20480)
    args[-2][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        export_activity(*args, budget=20480)
    assert not (tmp_path / "LP_ACTIVITY.h").exists()
