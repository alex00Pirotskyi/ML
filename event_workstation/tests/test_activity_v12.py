"""V12 training boundaries, stability metrics, readout and job isolation."""

from types import SimpleNamespace

import numpy as np
import pytest

from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import labels, level, metrics, stability, v12
from event_workstation.tests.test_activity_v11 import workstation


def test_v12_training_entry(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    with workstation(tmp_path) as client:
        html = client.get("/muscle-activity/v12").text
        assert "{{" not in html and "Train V12 from snapshot" in html
        assert "LP_ACTIVITY_RUNTIME_VERSION 12" in html
        assert "Hold stability" in html and "Where the scores land" in html
        assert client.post("/api/muscle-activity/v12/jobs/run").status_code == 200
        assert calls[-1][-3:] == ["v12-run", "--trials", "400"]


def test_refined_targets_respect_evidence_freshness_and_hold_boundaries():
    t = np.arange(0, 1800, 20)
    shape = (len(t), 3)
    rec = dict(fold=2, stress=False, quiet=False, clock="counter")
    m = dict(records=[rec])
    ev = SimpleNamespace(windows=[(0, "mid", "horizontal", 0, 1200, 14, 85)])
    y = np.full(shape, labels.ACTIVE)
    y[:, 2] = labels.REST
    manual = np.zeros(shape, bool)
    manual[35, :] = True
    valid = np.ones(shape, bool)
    valid[40] = False
    a = dict(
        t=t,
        raw=np.zeros((*shape, 5)),
        manual=manual,
        gap=t == 600,
        y=y,
        rise=np.ones(shape),
    )
    target = np.full(shape, 0.6)
    target[:, 2] = 0
    target[[15, 20, 25, 30, 35, 40, 45], 0] = 0.8
    a["rise"][24, 0] = 0
    plan = dict(
        target=target.ravel().copy(),
        release=(y == labels.REST).ravel(),
        recovered=np.zeros(y.size, bool),
    )
    new = stability.refine(m, a, plan, valid, ev)
    delta = target - new["target"].reshape(shape)
    assert np.flatnonzero(delta).tolist() == [20 * 3]
    assert delta[20, 0] == pytest.approx(0.075)
    boosts = new["release"].reshape(shape)[:, 2]
    assert not boosts[15] and not boosts[44]
    assert boosts[[14, 30, 35, 40, 45]].all()
    assert np.all(plan["release"].reshape(shape)[:, 2])
    np.testing.assert_array_equal(plan["target"], target.ravel())
    rec["clock"] = "changed PSD"
    stale = stability.refine(m, a, plan, valid, ev)
    np.testing.assert_array_equal(stale["target"], target.ravel())
    rec["fold"] = 0
    with pytest.raises(ValueError, match="Reserved file"):
        stability.refine(m, a, plan, valid, ev)


def test_file_weighted_stability_ignores_edges_between_holds():
    replay = SimpleNamespace(
        windows=[1, 2, 3],
        hz=50,
        groups={"mid": (np.arange(3), np.array([1, 0.5, 0.5]))},
        start=np.arange(0, 30, 10),
        end=np.arange(10, 31, 10),
        take=np.arange(30),
        core=np.ones(30, bool),
    )
    q = np.zeros((30, 3), "i2")
    q[:10, 0] = 50
    q[7:10, 0] = 0
    q[13:20, 1] = 50
    check = stability.Stability(replay)
    # 3 low samples on each side of a boundary are not a single 120 ms gap.
    # Only the third hold contains a gap and it has 1/4 of the total mass.
    result = check.measure(q)["mid"]
    assert result == pytest.approx({"dropouts": 0.25, "jitter": 22.5})
    q[5:10, 0] = 0
    assert check.measure(q)["mid"]["dropouts"] == pytest.approx(0.75)
    q[:] = 25
    assert check.measure(q)["mid"] == {"dropouts": 0, "jitter": 0}


def test_only_already_active_readings_are_smoothed():
    p = next(v12.seeds())
    rng = np.random.default_rng(88)
    n = 4000
    t = np.arange(n)
    reset = t % 500 == 0
    valid = np.broadcast_to(~reset[::2].repeat(2)[:, None], (n, 3))
    raw = np.zeros((n, 3, 5), "u2")
    active = (t % 200 < 140)[:, None]
    scores = rng.uniform(0.55, 1.0, (n, 3)) * active
    change = rng.normal(size=scores.shape)
    change[t % 200 == 140] = -10
    stream = level.Stream(
        raw, reset, t % 2 == 0, valid, change, rng.uniform(6, 16, scores.shape) * active
    )
    old = stream.apply(scores, p)
    new = stream.apply(scores, dict(p, steady=0.78, zone_mix=0.75))
    np.testing.assert_array_equal(new[old < 0.25], old[old < 0.25])
    assert np.all(new <= 1) and np.all(new[reset] == -1)
    np.testing.assert_array_equal(new[1::2], new[::2])
    diff = stability.changes(metrics.quantize(old), metrics.quantize(new))
    assert diff["score"] > 0 and diff["valid"] == int(valid.sum())
    assert diff["release"] == diff["active"] == diff["exact_zero"] == 0


def test_confirmed_gate_does_not_latch_an_unreported_entry():
    n = 60
    reset = np.arange(n) == 0
    valid = np.broadcast_to(~reset[:, None], (n, 3))
    raw = np.zeros((n, 3, 5), "u2")
    rise = np.zeros((n, 3))
    rise[30:] = 12.0
    stream = level.Stream(
        raw, reset, np.ones(n, bool), valid, np.zeros_like(rise), rise
    )
    scores = np.full((n, 3), 0.35)
    scores[1:10] = 0.9
    p = dict(next(v12.seeds()), on=0.6, off_ratio=0.3, release=0.3)
    assert (stream.apply(scores, p)[-1] > 0).all()
    assert (stream.apply(scores, dict(p, confirmed=True))[1:] == 0).all()


def test_power_sweep_and_zone_crossing_boundaries():
    from event_workstation.activity_v9 import robustness

    raw = np.tile(np.array([0, 10, 2000, 5000, 65535], "u2"), (10, 3, 1))
    scaled = robustness.shift(raw, [-3, 0, 3])
    np.testing.assert_array_equal(raw[:, 1], scaled[:, 1])
    np.testing.assert_array_equal(raw[:, :, [0, -1]], scaled[:, :, [0, -1]])
    assert (scaled[:, 0, 2] < raw[:, 0, 2]).all()
    assert (scaled[:, 2, 2] > raw[:, 2, 2]).all()
    events = SimpleNamespace(
        hz=50,
        groups={"mid": (np.arange(2), np.ones(2))},
        start=[0, 5],
        end=[5, 10],
        take=np.arange(10),
        core=np.ones(10, bool),
    )
    q = np.zeros((10, 3), "i2")
    q[:5, 0] = [49, 50, 74, 75, 81]
    assert robustness.transitions(events, q)["mid"] == 12.5


def test_held_pose_comparison_does_not_pool_missing_cells():
    events = SimpleNamespace(
        windows=[1, 2, 3, 4],
        files=np.array([0, 0, 1, 2]),
        kind=np.array(["strong"] * 3 + ["mid"]),
        pose=np.array(["vertical"] * 3 + ["horizontal"]),
        take=np.arange(8),
        start=np.arange(0, 8, 2),
        core=np.ones(8, bool),
    )
    q = np.zeros((8, 3), "i2")
    q[:4, 1] = 25
    result = stability.by_pose(events, q)
    assert result["strong"] == {"vertical": {"n": 3, "files": 2, "coverage": 0.5}}
    assert result["mid"]["horizontal"]["coverage"] == 0
    assert result["soft"] == {}


def test_bundled_release_preserves_v111_decisions_and_improves_hold_stability():
    from event_workstation import lp_activity as lp
    from event_workstation.activity_v9 import versions

    root = versions.V12.reference
    report = lp.read_json(root / "report.json")
    control = lp.read_json(versions.V111.reference / "report.json")
    assert report["snapshot"] == control["snapshot"]
    study = lp.read_json(root / "label_study.json")
    assert study["snapshot"] == report["snapshot"]
    for key in ["groups", "exposure", "poses", "zones"]:
        assert study["recipes"]["control"]["scores"][key] == control["calibration"][key]
    old, current = (report["models"][k] for k in ("v11.1", "v12"))
    assert old["header_sha256"] == control["parity"]["header_sha256"]
    assert current["exposure"] == old["exposure"]
    assert current["poses"] == old["poses"]
    assert current["simulated_60s"] == old["simulated_60s"]
    for hz in ("150", "50", "46"):
        a, b = (
            m["timing"] if hz == "150" else m["other_rates"][hz] for m in (old, current)
        )
        assert a["groups"] == b["groups"] and a["hold_poses"] == b["hold_poses"]
        for name in ("soft", "mid", "strong"):
            assert b["stability"][name]["jitter"] < a["stability"][name]["jitter"]
    sweep = lp.read_json(root / "gain_sweep.json")
    assert sweep["snapshot"] == report["snapshot"]
    assert sweep["cases"]["original"]["changes"] == old["changes_in_v12"]
    for case in sweep["cases"].values():
        delta = case["changes"]
        assert delta["exact_zero"] == delta["active"] == delta["release"] == 0
        assert case["v11.1"]["quiet"] == case["v12"]["quiet"]
