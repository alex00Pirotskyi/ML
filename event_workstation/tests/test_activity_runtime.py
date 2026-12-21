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


def test_sustained_contraction_does_not_become_rest(tmp_path):
    run = compile_replay(HEADER, tmp_path)
    prototype = squeeze()
    for active in (1, 3):
        # Approximately 76 s at 46 Hz spans several histogram decay cycles.
        held = np.tile(prototype[100:240], (25, 1, 1))
        raw = np.concatenate([prototype[:100], held, prototype[240:], prototype])
        if active == 1:
            raw[100:3600, :2] = np.tile(prototype[10:80, :2], (50, 1, 1))
        out = np.empty((len(raw), 3), np.float32)
        run(len(raw), raw, out)
        initial = np.median(out[140:220, -active:], axis=0)
        final = np.median(out[3500:3600, -active:], axis=0)
        assert np.min(initial) > (.75 if active == 1 else .85)
        np.testing.assert_allclose(final, initial, atol=.04)
        if active == 1:
            # A working electrode must not turn its quiet neighbors on.
            assert np.max(out[180:3590, :2]) < .15
        assert np.max(out[3650:3760]) < .15
        assert np.min(np.median(out[3840:3920], axis=0)) > .8


def test_repeated_spectrum_never_advances_filtered_activity(tmp_path):
    raw = squeeze()
    repeated = np.repeat(raw, 4, axis=0)
    run = compile_replay(HEADER, tmp_path)
    once = np.empty((len(raw), 3), np.float32)
    replayed = np.empty((len(repeated), 3), np.float32)
    run(len(raw), raw, once)
    run(len(repeated), repeated, replayed)
    np.testing.assert_array_equal(replayed, np.repeat(once, 4, axis=0))


def test_single_electrode_brief_dips_do_not_relearn_the_contraction_or_latch(tmp_path):
    run = compile_replay(HEADER, tmp_path)
    t = np.arange(46 * 64) / 46.
    for level in (7, 10, 12):
        raw = np.random.default_rng(432).integers(160, 240, (len(t), 3, 5), dtype=np.uint16)
        db = np.interp(t, [0, 2, 2.3, 62, 62.2], [0, 0, level, level, 0])
        db[(t > 5) & (np.arange(len(t)) % 90 < 2)] = 0
        zone = raw[:, 0, 1:]
        power = np.expm1(zone * np.log(10.) / 1e4)
        zone[:] = np.rint(1e4 * np.log10(1. + power * 10**(db[:, None] / 10.)))
        scores = np.empty((len(t), 3), np.float32)
        run(len(raw), raw, scores)
        initial = np.median(scores[(t > 3) & (t < 5), 0])
        final = np.median(scores[(t > 59) & (t < 61), 0])
        assert abs(final - initial) < .04
        assert final > {7: .15, 10: .50, 12: .70}[level]
        assert scores[:, 1:].max() < .15
        assert scores[t > 62.5].max() < .15

    # A genuine fault during a protected hold still blocks that channel.
    raw[1000:1004, 0, 1] = 65535
    run(len(raw), raw, scores)
    assert not scores[1000:1046, 0].any()


def test_two_channel_fall_clears_even_with_residual_power(tmp_path):
    # Synthetic PSD envelopes at 50 Hz. A contraction fades over 200 ms
    # to a raised floor. No knowledge of the simulated release enters C.
    from event_workstation.activity_events import first_release

    run = compile_replay(HEADER, tmp_path)
    t = np.arange(-4000, 1500, 20)
    raw = np.random.default_rng(4).integers(160, 240, (len(t), 3, 5), dtype=np.uint16)
    power = np.expm1(raw[:, :, 1:] * (np.log(10.) / 10000.))
    out = np.empty((len(raw), 3), np.float32)
    for start, residual in ((15, 7), (20, 16)):
        db = np.interp(t, [-2150, -1950, -1, 200], [0, start, start, residual])
        raw[:, :, 1:] = np.rint(10000 * np.log10(1 + power * 10**(db[:, None, None] / 10)))
        run(len(raw), raw, out)
        levels = np.sort((100 * out[t >= -1940]).astype(int), axis=1)
        pair, peak = np.repeat(levels[:, 1:], 3, axis=0).T
        pos, _ = first_release(pair, peak)
        if residual == 7:
            assert pos is not None and 0 <= pos * (1000 / 150) - 1940 <= 300
        else:
            # Easing a strong contraction while remaining strongly active.
            assert pos is None


def test_minute_holds_with_unequal_electrodes_and_single_frame_dips(tmp_path):
    from event_workstation.activity_events import first_release

    run = compile_replay(HEADER, tmp_path)
    t = np.arange(-1500, 61000, 20)
    raw = np.random.default_rng(84).integers(160, 240, (len(t), 3, 5), dtype=np.uint16)
    power = np.expm1(raw[:, :, 1:] * (np.log(10.) / 10000.))
    out = np.empty((len(raw), 3), np.float32)
    ramp = np.interp(t, [-300, -100, 60000, 60200], [0, 1, 1, 0])
    for levels in [(12, 6, 0), (12, 8, 0), (15, 10, 0), (15, 12, 0), (15, 12, 8), (10, 8, 5)]:
        db = ramp[:, None] * np.array(levels)
        db[(t >= 1000) & (t < 59900) & (t % 2000 == 0), 1] = 2.
        raw[:, :, 1:] = np.rint(10000 * np.log10(1 + power * 10**(db[:, :, None] / 10)))
        run(len(raw), raw, out)
        if not levels[2]:
            assert out[:, 2].max() < .15
        quantized = np.sort((out[t >= 0] * 100).astype(int), axis=1)
        pair, peak = np.repeat(quantized[:, 1:], 3, axis=0).T
        pos, _ = first_release(pair, peak)
        assert pos is not None and 60000 <= pos * (1000 / 150) <= 60300
