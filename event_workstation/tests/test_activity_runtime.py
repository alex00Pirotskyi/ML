"""Regression cases for sustained squeezes, removal and contact recovery."""
import ctypes
from pathlib import Path
import shutil

import numpy as np

import export_tap_bundle as fw
from event_workstation import activity_psd as psd
from event_workstation.activity_export import _compile
from event_workstation.activity_replay import compile_replay

HEADER = Path(psd.__file__).parent / "reference" / "LP_ACTIVITY.h"


def squeeze():
    # ~15 dB sustained above a quiet baseline. Zone 0 stays low.
    rng = np.random.default_rng(84)
    codes = rng.integers(160, 240, size=(340, 3, 5), dtype=np.uint16)
    gain = 30. ** np.interp(np.arange(len(codes)), [0, 80, 95, 240, 255], [0, 0, 1, 1, 0])
    p = np.expm1(codes[:, :, 1:] * (np.log(10.) / 10000.))
    codes[:, :, 1:] = np.rint(10000. * np.log10(1. + p * gain[:, None, None]))
    return codes


def test_abrupt_disconnect_recovery_and_band_removal(tmp_path):
    raw = squeeze()
    run = compile_replay(HEADER, tmp_path)
    scores = np.empty((len(raw), 3), np.float32)
    run(len(raw), raw, scores)
    assert np.all(scores[:45] == 0.)
    assert np.median(scores[140:220]) > .8
    assert np.max(scores[290:]) < .15
    # A connection loss on one electrode must not erase the two good readings.
    raw[140:190, 0] = [21800, 19600, 15300, 14900, 22000]
    raw[190:230, 1:] = 0
    run(len(raw), raw, scores)
    assert np.all(scores[140:190, 0] == 0.)
    assert np.median(scores[140:190, 1:]) > .8
    assert np.all(scores[190:230] == 0.)
    # Recover at rest, then repeat the contraction without a stale or elevated floor.
    raw = np.concatenate((raw, squeeze()))
    scores = np.empty((len(raw), 3), np.float32)
    run(len(raw), raw, scores)
    assert np.max(scores[350:395]) < .15
    assert np.min(np.median(scores[490:550], axis=0)) > .8


def test_steady_interference_without_a_sudden_jump(tmp_path):
    raw = squeeze()
    x = np.interp(np.arange(len(raw)), [0, 80, 150, 250], [0., 0., 1., 1.])
    target = np.array([23000., 19000., 13000., 13000., 21000.])
    raw[:] = np.rint(200 + x[:, None, None]*(target-200))
    raw[:, 0, 3] += np.arange(len(raw), dtype=np.uint16) % 7
    scores = np.empty((len(raw), 3), np.float32)
    run = compile_replay(HEADER, tmp_path)
    run(len(raw), raw, scores)
    assert np.max(scores[190:]) == 0.


def test_external_fit_uses_high_as_good_even_if_spectrum_is_repeated(tmp_path):
    fw.stand_ins(tmp_path, fw.core_dims(psd.RAW))
    shutil.copyfile(HEADER, tmp_path / "LP_ACTIVITY.h")
    (tmp_path / "test.c").write_text("""
#include "LP_ACTIVITY.h"
void checked(unsigned n, const uint16_t *raw, const float *fit, float *out) {
    t_core core = {0};
    lp_activity_reset();
    for (unsigned i=0; i<n; ++i) {
        for (unsigned c=0; c<3; ++c)
            for (unsigned z=0; z<5; ++z) core.emg_psd[0][c][z] = *raw++;
        lp_activity_predict_with_fit(&core, fit + 3*i, out + 3*i);
    }
}
""")
    _compile(tmp_path, ["-DLEAN_LITE_HOST", "-I.", "-I", str(fw.TEMPLATES), "-shared", "-fPIC",
                        "test.c", "-o", "test.so", "-lm"])
    fun = ctypes.CDLL(str(tmp_path / "test.so")).checked
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fun.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"), f32, f32]
    fun.restype = None
    raw = squeeze()
    raw[145:155] = raw[144]
    fit = np.ones((len(raw), 3), dtype=np.float32)
    fit[145:149, 0] = [0., .2, np.nan, 100.]
    fit[150:154] = 0.
    fit[170:180, 1] = .10
    out = np.empty_like(fit)
    fun(len(raw), raw, fit, out)
    assert np.all(out[145:149, 0] == 0.) and np.all(out[145:149, 1:] > .75)
    assert np.all(out[150:154] == 0.)
    np.testing.assert_array_equal(out[154], out[144])
    assert np.all(out[170:230, 1] == 0.)
    assert np.all(out[170:230, 0] > .75)

    # Same sustained PSD, but FIT mistakes two channels for lost contact
    # for just three fresh frames. Only the opt-in veto should latch.
    raw = squeeze()
    fit.fill(1.)
    fit[150:153, :2] = .15
    fun(len(raw), raw, fit, out)
    assert np.all(out[150:235] == 0.)
    run = compile_replay(HEADER, tmp_path)
    run(len(raw), raw, out)
    assert np.min(out[150:235]) > .75
