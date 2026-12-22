import ctypes
import shutil

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
from event_workstation import lp_activity_web
from event_workstation.activity_export import _compile
from event_workstation.tap_hold import ROOT, bench, firmware, pipeline
from event_workstation.tap_hold.training import targets

REF = ROOT / "reference"
API = "/api/muscle-activity/v8/"


def test_first_release_guard_low_votes_gap_and_no_retrigger():
    tr = object.__new__(bench.Trials)
    tr.n = 2
    tr.ranges = np.array([[0, 10], [10, 20]], "i4")
    tr.time = np.arange(20) * 20.0
    tr.down = np.array([0.0, 200.0])
    tr.up = tr.down + 100
    q = np.zeros(20, "i2")
    q[10:] = 90
    d = tr.apply(q, 34, 4)
    assert d[0] == 0 and np.isnan(d[1])
    q[2] = 90
    assert tr.apply(q, 34, 6)[0] == 40
    tr.time[3:] += 70
    assert tr.apply(np.zeros_like(q), 34, 4)[0] == 90


def test_c_only_arms_on_tap_and_releases_once(tmp_path):
    (tmp_path / "TAP_HOLD.h").write_bytes(pipeline.validate(REF).read_bytes())
    (tmp_path / "hooks.c").write_text(firmware.PROBE + """
    int expired(unsigned ms) {return tap_hold_expired(&state,ms);}
    int armed(void){return state.tracking;}
    """)
    _compile(tmp_path, ["-shared", "-fPIC", "hooks.c", "-o", "hooks.so"])
    lib = ctypes.CDLL(str(tmp_path / "hooks.so"))
    raw = np.full((3, 5), 800, "u2")
    score = ctypes.c_uint8()
    lib.update.argtypes = [
        np.ctypeslib.ndpointer("u2"),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    ]

    def update(t, action=0):
        return lib.update(raw, t, ctypes.byref(score), action)

    assert not update(0, 1)
    for i in range(50):
        assert update(i * 20) == 0
    assert not lib.armed()
    assert update(990, 1) == 1 and lib.armed()
    assert not update(991, 1)
    assert not update(1000)
    assert not update(1000)
    assert not lib.expired(1150) and lib.expired(1151)
    assert update(1151) == 1 and not lib.armed()
    for t in range(1170, 1500, 20):
        assert not update(t)
    assert update(1500, 1)
    raw[:] = 0
    assert update(1510) == 1
    assert not update(1530) and not lib.armed()


def test_targets_mask_transition_and_short_tap_tails():
    tr = object.__new__(bench.Trials)
    tr.time = np.arange(100) * 20.0
    tr.n = 2
    tr.first = [0, 50]
    tr.stop = [50, 100]
    tr.down = [0, 1000]
    tr.up = [500, 1100]
    tr.group = ["drag", "short"]
    tr.weights = [0.5, 0.5]
    y, w = targets(tr, True)
    assert list(y[[1, 9, 24, 26, 30, 57, 64, 90]]) == [-1, 1, -1, -1, 0, -1, 0, 0]
    assert (w[y < 0] == 0).all()
    assert targets(tr, False)[0][90] == -1


def test_replay_includes_missing_and_early():
    v = bench.summary(np.array([-301, -300, -1, 0, 250, 400, 401, np.nan]))
    assert [v[k] for k in ("trials", "early", "before", "fast", "strict", "late", "unobserved")] == [
        8,
        1,
        2,
        2,
        3,
        1,
        1,
    ]
    assert v["after_ms"][0] == 325


def test_workstation_separate_tap_hold_routes(tmp_path):
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    c = TestClient(app)
    assert "Train TAP hold" in c.get("/muscle-activity/v8").text
    assert c.get(API + "status").json()["holds"] == ["reference"]
    assert c.post(API + "jobs/hold").status_code == 409
    assert c.get(API + "hold/reference/LP_ACTIVITY.h").status_code == 404
    assert c.get(API + "hold/reference/TAP_HOLD.h").content == (REF / "TAP_HOLD.h").read_bytes()
    assert (
        c.get(API + "hold/reference/report.json").json()["parity"]["hardware"]["linked_bytes"] <= 20480
    )
    assert c.get(API + "hold/bad/report.json").status_code == 404
    shutil.copytree(REF, tmp_path / "copy")
    (tmp_path / "copy/TAP_HOLD.h").write_text("wrong version")
    with pytest.raises(ValueError):
        pipeline.validate(tmp_path / "copy")
