"""Pin instrumentation parity, fresh-frame behavior and release censoring."""
import numpy as np
import pytest

from event_workstation import activity_replay as replay
from event_workstation.hold_lab import build, compare, stress
from event_workstation.hold_lab.handler import compile_handler


def test_v5_probe_identical_and_two_clocks(tmp_path):
    build.export(tmp_path)
    fn = stress.compile_probe(tmp_path / "V5")
    folder = tmp_path / "baseline"
    folder.mkdir()
    plain = replay.compile_replay(build.REFERENCE, folder)
    _, raw = stress.signal(seconds=12)
    result = np.empty((len(raw), 3), np.float32)
    plain(len(raw), raw, result)
    ids = np.arange(2250, dtype=np.uint32) * 46 // 225
    recorded = fn(raw[ids].copy(), ids)
    np.testing.assert_array_equal(recorded[:, :, 6], result[ids])
    np.testing.assert_array_equal(recorded[:, :, 7], (100*result[ids]).astype(int))
    np.testing.assert_array_equal(recorded[:, 0, 14], ids+1)
    np.testing.assert_array_equal(recorded[:, 0, 15], ids+1)
    assert (recorded[ids < 45, :, 8].astype(int) & 1).all()
    assert (recorded[ids < 45, :, 4] == -1).all()
    # A genuinely new ID whose raw spectrum equals its predecessor is
    # counted as a call, but V5 skips its PSD history update.
    y = fn(np.repeat(raw[:1], 2, axis=0))
    assert tuple(y[-1, 0, 14:]) == (2, 1)


def test_collapse_mechanisms_and_real_release(tmp_path):
    build.export(tmp_path)
    for model in build.VARIANTS:
        run = stress.compile_probe(tmp_path / model)
        for level in (10, 12):
            t, raw = stress.signal(level=level)
            y = run(raw)
            late = (t >= 59) & (t < 61)
            if model == "V5" and level == 10:
                assert np.median(y[late, 0, 6]) < .08
                assert np.median(y[late, 0, 1])-np.median(y[(t >= 3) & (t < 5), 0, 1]) > 8
            elif model != "H2" and level == 12:
                assert (y[late, 0, 12] > 0).all()
                assert np.any(y[:, 0, 8].astype(int) & 8)
            else:
                assert np.median(y[late, 0, 6]) > .25
            assert y[t >= 62.5, :, 6].max() < .15
        # Clipping still mutes two electrodes even during a locked hold.
        raw[250:255, :2, 1] = 65535
        y = run(raw)
        assert (y[250:255, :, 6] == 0).all()
        assert (y[250:255, :2, 8].astype(int) & 2).all()


def test_handler_hash_mismatch(tmp_path):
    path = tmp_path / "pressure_release_v3.h"
    path.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="unchanged"):
        compile_handler(path)


def test_event_clock_and_censoring():
    # Sample-and-hold at firmware cadence, with zero-order causal interpolation.
    t = np.arange(0, 3001, 20, dtype=float)
    y = np.full((len(t), 3), .159, dtype=np.float32)
    y[t >= 2060] = .9

    def fake_release(x, trigger):
        assert np.all(x[:, 3] == 0)
        assert (x[trigger, :3] == 15).all()
        assert x[:, :3].max() == 15
        return -1, np.zeros((len(x), 6), np.int32), "unobserved"

    events = [(200, 650), (1400, 1800), (2050, 2200), (2500, 3000)]
    rows = list(compare.score_events(t, y, events, fake_release))
    assert len(rows) == 1
    assert rows[0]["down_200"] == 1 and rows[0]["down_500"] is None
    assert rows[0]["release_delta_ms"] is None
