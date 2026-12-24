"""Sensitivity and score bands on local evidence, file-only evaluation and isolated releases."""

from types import SimpleNamespace

import numpy as np
import pytest

from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import effort, labels, level, timing
from event_workstation.tests.test_activity_v11 import workstation

API = "/api/muscle-activity/v11.1/"


def test_four_zone_job_route(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    with workstation(tmp_path) as client:
        html = client.get("/muscle-activity/v11.1").text
        assert "{{" not in html and "Train V11.1 from snapshot" in html
        assert "LP_ACTIVITY_REGRESSION_REVISION 2" in html and "Where the scores land" in html
        assert client.post(API + "jobs/run").status_code == 200
        assert calls[-1][-3:] == ["v111-run", "--trials", "400"]


def test_zone_boundaries_include_100_and_weight_files_equally():
    # Two equally weighted files, with two holds in the second.
    events = SimpleNamespace(
        windows=[1, 2, 3],
        groups={"soft": (np.arange(3), np.array([1, 0.5, 0.5]))},
        take=np.arange(8),
        start=np.array([0, 4, 6]),
        end=np.array([4, 6, 8]),
        core=np.ones(8, bool),
    )
    q = np.zeros((8, 3), "i2")
    q[:, 1] = [0, 24, 25, 49, 50, 74, 75, 100]
    hist = effort.Zones(events).measure(q)["soft"]["fractions"]
    np.testing.assert_allclose(hist, np.full(4, 0.25))
    q[:4, 2] = 90
    assert effort.Zones(events).measure(q)["soft"]["fractions"] == pytest.approx([0, 0, 0.25, 0.75])


def test_target_revision_requires_local_evidence_and_excludes_reserved_data():
    n = 90
    t = np.arange(n) * 20
    rec = dict(quiet=False, stress=False, fold=1, clock="counter")
    m = dict(records=[rec])
    ev = timing.Replay([(0, "soft", "horizontal", 0, 1200, 14, 85)], t, {})
    y = np.full((n, 3), labels.REST)
    y[:, 0] = labels.ACTIVE
    y[25, 0] = labels.UNCERTAIN
    y[:, 2] = labels.UNCERTAIN
    manual = np.zeros_like(y, bool)
    manual[35, 0] = True
    a = dict(
        t=t,
        raw=np.zeros((n, 3, 5)),
        gap=np.zeros(n, bool),
        y=y,
        z=np.ones_like(y),
        rise=np.ones_like(y),
        manual=manual,
    )
    valid = np.ones_like(y, bool)
    initial = np.where(y == labels.ACTIVE, 0.8, y).ravel()
    plan = dict(target=initial.copy(), weak=np.zeros(n * 3, bool), recovered=np.zeros(n * 3, bool))
    updated = effort.relabel(m, a, plan, valid, ev)
    u = updated["target"].reshape(n, 3)
    assert updated["effort_counts"]["additional_soft"] == 1
    assert 0.25 < u[25, 0] < 0.5 and u[19, 0] < 0.8
    assert u[35, 0] == u[50, 0] == u[12, 0] == 0.8
    assert (u[:, 1] == 0).all() and (u[:, 2] == -1).all()
    np.testing.assert_array_equal(plan["target"], initial)
    a["gap"][24] = True
    assert not effort.relabel(m, a, plan, valid, ev)["effort_counts"]["additional_soft"]
    rec["fold"] = 0
    with pytest.raises(ValueError):
        effort.relabel(m, a, plan, valid, ev)


def test_scaling_preserves_activation_and_release_on_duplicates_and_after_reset():
    rng = np.random.default_rng(42)
    n = 2000
    reset = np.arange(n) % 500 == 0
    raw = np.zeros((n, 3, 5), "u2")
    valid = np.broadcast_to(~reset[::2].repeat(2)[:, None], (n, 3))
    stream = level.Stream(
        raw, reset, np.arange(n) % 2 == 0, valid, rng.normal(size=(n, 3)), rng.uniform(0, 16, (n, 3))
    )
    p = {k: (low + hi) / 2 for k, (low, hi) in level.RANGES.items()}
    values = rng.uniform(size=(n, 3)).astype("f4")
    before = stream.apply(values, p)
    after = stream.apply(values, dict(p, zone_low=4, zone_high=16, zone_mix=0.9))
    assert np.max(abs(before - after)) > 0.05
    assert np.all(after <= 1)
    assert np.array_equal(before >= 0.25, after >= 0.25)
    np.testing.assert_array_equal(after[before <= 0.25], before[before <= 0.25])
    np.testing.assert_array_equal(after[1::2], after[::2])


def test_scale_selection_protects_detection_and_typical_effort():
    def metrics(loss, mid):
        zones = {
            name: dict(median=median, fractions=[0.25] * 4)
            for name, median in zip(effort.CENTERS, [35, mid, 100])
        }
        return dict(loss=loss, zones=zones, groups={}, exposure={})

    first = dict(params={}, **metrics(0.6, 45))
    assert effort.calibrate(lambda *_: metrics(0.7, 55), None, first) == first

    def compare(_, params):
        return metrics(0.55, 60) if params["zone_low"] == 3 else metrics(0.54, 49)

    chosen = effort.calibrate(compare, None, first)
    assert chosen["params"]["zone_low"] == 3
    with pytest.raises(ValueError, match="changed detection"):
        effort.calibrate(lambda *_: dict(metrics(0.4, 60), groups={"changed": True}), None, first)
