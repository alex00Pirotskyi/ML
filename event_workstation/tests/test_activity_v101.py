"""Whole-gesture model selection and versioned firmware downloads."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import (
    ROOT,
    BINARY_RUNS,
    TIMED_RUNS,
    TIMED_SCHEMA,
    TIMED_OBJECTIVE,
    compare,
    encoder,
    export,
    labels,
    pipeline,
    timing,
    train,
)
from event_workstation.tests.test_activity_v9 import build_snapshot

API = "/api/muscle-activity/v10.1/"
REF = ROOT / "timed_reference"


def test_boundaries_bounce_and_marker_source(tmp_path):
    t = np.arange(14) * 20 + 100
    state = [1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1]
    df = pd.DataFrame(dict(Timestamp=t, PointerState=state))
    # The first and final presses are incomplete, but the latter still censors the pair.
    assert timing.pointer_intervals(df) == [(100.0, 180.0, 260.0)]
    raw = df.to_csv(index=False).encode()
    path = tmp_path / "source.csv"
    path.write_bytes(raw)
    rec = dict(fold=2, kind="MID_LONG_PRESS", stress=False, sha=sha256(raw).hexdigest(), path=path.name)
    bad = dict(rec, path="../outside.csv")
    manifest = dict(records=[rec, dict(rec, fold=0), dict(rec, stress=True), bad])
    assert timing.load_markers(manifest, repo=tmp_path) == (
        {0: [(100.0, 180.0, 260.0)]},
        {"missing_source": 1},
    )
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="changed"):
        timing.load_markers(manifest, repo=tmp_path)


def test_replay_uses_first_release_and_resets_between_intervals():
    t = np.arange(0, 3000, 5.0)
    r = timing.Replay(
        [
            (1, "strong", "vertical", 0.0, 1200.0, 60, 340),
            (2, "strong", "horizontal", 1500.0, 2400.0, 360, 580),
        ],
        t,
        {},
    )
    clock = t[r.frames]
    q = np.full((len(clock), 3), 25, "i2")
    q[:, 0] = 10  # One low electrode never suffices.
    q[(clock >= 600) & (clock < 620), 1] = 10  # Three calls only.
    q[(clock >= 1200) & (clock <= 1700), 2] = 10
    q[(clock >= 1800) & (clock < 1820), 1] = 10
    before = r.measure(q, details=True)["groups"]["strong"]
    assert before["median_ms"] == pytest.approx(20)
    assert before["on_time"] == before["unseen"] == 1
    assert before["early"] == before["late"] == 0
    assert before["survival"] == before["coverage"] == 1.0
    assert before["quiet_200_400"] == 0.5
    q[clock == 620, 1] = 10
    q[clock >= 2750, 1:] = 0
    after = r.measure(q, details=True)["groups"]["strong"]
    assert after["early"] == after["late"] == 1
    assert after["on_time"] == after["unseen"] == 0
    assert after["speed"] == pytest.approx(0.5 * (1 - after["median_ms"] / 500))
    assert after["recovered"] < after["quiet_200_400"]
    with pytest.raises(ValueError, match="Incomplete"):
        r.measure(q - 100)


@pytest.mark.parametrize("hz", [46, 50, 150])
def test_freshness_and_swipe_release_only(hz):
    times = np.arange(0.0, 1801, 20)
    r = timing.Replay([(0, "swipe", "reverse", 100.0, 1051.0, 52, 78)], times, {}, hz)
    # At 1051 ms the 1060 ms observation is unavailable.
    assert times[r.frames[r.take[0]]] == 1040
    q = np.zeros((len(r.frames), 3), "i2")
    q[0] = 90
    group = r.measure(q, details=True)["groups"]["swipe"]
    assert group["survival"] is None and group["coverage"] is None
    assert group["median_ms"] == pytest.approx((5 if hz == 150 else 4) * 1000 / hz)
    assert group["timely"] == group["quiet_200_400"] == 1


def test_file_means_and_penalty():
    t = np.arange(0, 6000, 10.0)
    r = timing.Replay(
        [
            (f, "mid", "vertical", k, k + 1000, k // 10 + 30, k // 10 + 150)
            for k, f in [(0, 1), (2000, 2), (4000, 2)]
        ],
        t,
        {},
    )
    q = np.full((len(r.frames), 3), 50, "i2")
    base = r.measure(q)
    q[t[r.frames] < 2000] = 0
    result = r.measure(q)
    assert result["groups"]["mid"]["survival"] == 0.5
    assert timing.shortfall(result, base) == pytest.approx(0.49)
    assert timing.shortfall(base, result) == 0
    assert timing.objective(0.1, 0.6, {"score": None}, result, base) == pytest.approx(
        0.55 * (1 - result["score"]) + 0.28 * 0.4 + 0.17 * 0.1 + 0.30 * 0.49
    )


def test_eligibility_checks_quality_only_and_separates_test():
    t = np.arange(0, 4000, 20.0)
    m = dict(
        records=[
            dict(fold=2, kind="DRAG_AND_DROP", stress=False, offset=0, frames=len(t), pose="horizontal")
        ]
    )
    a = dict(y=np.zeros((len(t), 3), "i1"), gap=t == 0, t=t)
    v = np.ones_like(a["y"], bool)
    pair = {0: [(500.0, 2200.0, None)]}
    assert timing.prepare(m, a, v, pair).excluded == {"unconfirmed": 1}
    a["y"][25:27, 0] = labels.ACTIVE
    good = timing.prepare(m, a, v, pair)
    assert good.windows[0][1] == "drag"
    assert timing.prepare(m, a, v, {0: [(500.0, 2200.0, 2600.0)]}).excluded == {"next_press": 1}
    a["gap"][120] = True
    assert timing.prepare(m, a, v, pair).excluded == {"gap_or_end": 1}
    a["gap"][120] = False
    v[110, 2] = False
    assert timing.prepare(m, a, v, pair).excluded == {"invalid": 1}
    with pytest.raises(ValueError, match="Wrong split"):
        timing.prepare(m, a, v, pair, test=True)
    with pytest.raises(ValueError, match="complete pointer"):
        train.search(
            m,
            a,
            {},
            None,
            v,
            None,
            None,
            1,
            False,
            None,
            {},
            binary=True,
            replay=timing.prepare(m, a, v, pair),
        )


def test_binary_workstation_job_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "2")
    root = tmp_path / "snapshots" / "demo"
    build_snapshot(root)
    manifest = lp.read_json(root / "manifest.json")
    for r in manifest["records"]:
        if r["kind"] == "ARCHIVE":
            r["kind"] = "STRONG_LONG_PRESS"
    lp.atomic_json(root / "manifest.json", manifest)
    summary = pipeline.summarize(*labels.load(root))
    lp.atomic_json(tmp_path / "latest.json", dict(summary, folder="demo"))
    order = []

    def markers(m, test=False):
        order.append(test)
        if test:
            assert next((tmp_path / TIMED_RUNS).glob("*/selection.json")).is_file()
        return {
            i: [(1600.0, 3000.0, None)]
            for i, r in enumerate(m["records"])
            if not r["quiet"] and (r["fold"] == 0) == test
        }, {}

    monkeypatch.setattr(timing, "load_markers", markers)
    pipeline.execute(tmp_path, "timed-train", trials=2)
    assert order == [False, True]
    folder = next((tmp_path / TIMED_RUNS).iterdir())
    assert lp.read_json(tmp_path / "job.json")["status"] == "done"
    report = lp.read_json(folder / "report.json")
    assert report["schema"] == TIMED_SCHEMA and report["objective"] == TIMED_OBJECTIVE
    assert report["timing"]["test"]["events"] == 4
    assert report["timing"]["development"]["events"] == 16
    assert "reference" not in report["timing"]
    assert report["parity"]["integer_mismatches"] == 0
    assert "feature_contri" not in train.fit_parameters(report["baseline"]["params"], [1])
    gain = train.fit_parameters(
        dict(report["baseline"]["params"], history_gain=0.2),
        [encoder.NAMES.index(c) for c in ("slow_z", "diff_db_lag8", "mean_db_9", "z1")],
    )
    assert gain["feature_contri"] == [0.2, 0.2, 0.2, 1.0]
    pipeline.execute(tmp_path, "binary-train", trials=1)
    old = next((tmp_path / BINARY_RUNS).iterdir())
    m, a = labels.load(root)
    meta = train.index(m, a)
    x, v = encoder.encode(a["raw"], meta["reset"], meta["counted"])
    idx = np.flatnonzero((meta["fold"] == 0) & ~meta["stress"])
    identity = compare.identity(folder, report)
    assert (
        pipeline.local_baseline(folder, dict(identity, reviews="changed"), a, meta, x, v, idx) is None
    )
    name, previous, q = pipeline.local_baseline(folder, identity, a, meta, x, v, idx)
    assert name == old.name and previous["trials"] == 1
    build = tmp_path / "build"
    build.mkdir()
    run = export.compile_stream(old / "LP_ACTIVITY.h", build)
    np.testing.assert_array_equal(q, run(a["raw"][idx], meta["reset"][idx], meta["counted"][idx])[1])
    pair = pipeline.test_timing(folder, report, m, a, meta, x, v, idx, q)
    assert pair["paired_files"]["strong"] == {"improved": 0, "tied": 4, "worse": 0}
    assert pair["reference"]["run"] == name and pair["reference"]["groups"] == pair["test"]["groups"]
    path = export.validate(folder, binary=True, timed=True)
    assert "LP_ACTIVITY_BINARY_REVISION 2" in path.read_text()
    with pytest.raises(ValueError):
        export.validate(folder, binary=True)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        export.validate(folder, binary=True, timed=True)


@pytest.mark.parametrize("no_auth", [True, False])
def test_timed_page_and_launch(tmp_path, monkeypatch, no_auth):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], no_auth, show_v2=False)
    with TestClient(app) as client:
        page = client.get("/muscle-activity/v10.1")
        assert page.status_code == 200 and "{{" not in page.text
        assert page.content == client.get("/muscle-activity/v101").content
        assert "Rebuild &amp; train V10.1" in page.text and "LP_ACTIVITY_BINARY_REVISION 2" in page.text
        assert "Download V10.1 LP_ACTIVITY.h" in page.text
        assert "fetch('" + API + "'" in page.text
        assert client.get(API + "status").json()["default_trials"] == 400
        assert client.post(API + "jobs/train").status_code == 409
        assert client.post(API + "jobs/run").status_code == 200
        assert calls[-1][-3:] == ["timed-run", "--trials", "400"]
        assert client.get(API + "runs/reference/fitted.pkl").status_code == 404


def test_bundled_binary_study_is_auditable_and_matched(tmp_path):
    report = lp.read_json(REF / "report.json")
    old = ROOT / "binary_reference"
    base = lp.read_json(old / "report.json")
    assert compare.identity(REF, report) == compare.identity(old, base)
    assert report["parity"]["arm"]["verified"]
    assert 0 < report["parity"]["arm"]["linked_bytes"] <= 20480
    assert report["parity"]["integer_mismatches"] == 0
    assert report["parity"]["frames"] == base["parity"]["frames"]
    assert report["candidates"] == encoder.DIM == 100
    assert report["chosen"]["timing"]["score"] == pytest.approx(
        report["timing"]["development"]["score"]
    )
    assert report["baseline"]["number"] == 1
    assert report["baseline"]["params"] == dict(
        base["chosen"]["params"], rest_weight=1.0, recovery_weight=1.0, history_gain=1.0
    )
    assert report["baseline"]["orientation"] == base["refit"]["orientation"]
    trials = lp.read_json(REF / "trials.json")["completed"]
    assert len(trials) == report["completed"] == report["trials"] == 400
    assert min(trials, key=lambda t: t["loss"]) == report["chosen"]
    for t in trials:
        assert t["loss"] == pytest.approx(
            timing.objective(
                t["rmse"],
                t["pooled_utility"],
                t["orientation"],
                t["timing"],
                report["baseline"]["timing"],
            )
        )
    summary = report["timing"]
    assert summary["reference"]["header_sha256"] == base["parity"]["header_sha256"]
    for hz, pair in [
        (150, summary),
        (50, summary["other_rates"]["50"]),
        (46, summary["other_rates"]["46"]),
    ]:
        assert pair["test"]["hz"] == pair["reference"]["hz"] == hz
        assert pair["test"]["events"] == pair["reference"]["events"] == summary["test"]["events"]
        for k, group in pair["test"]["groups"].items():
            assert group["n"] == pair["reference"]["groups"][k]["n"]
            assert group["files"] == sum(pair["paired_files"][k].values())
            assert group["n"] == sum(group[s] for s in ("early", "on_time", "late", "unseen"))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    with TestClient(app) as client:
        header = client.get(API + "runs/reference/LP_ACTIVITY.h")
        assert header.headers["X-LP-Activity-Pipeline"] == TIMED_SCHEMA
        assert header.content == export.validate(REF, binary=True, timed=True).read_bytes()
        assert b"lp_activity_predict_probabilities" in header.content
        assert b"lp_activity_v10_update" in header.content
        assert all(
            k not in header.content.lower() for k in (b"fit_check", b"pointerstate", b"tap_prob")
        )
    with pytest.raises(ValueError):
        export.validate(REF, binary=True)
    with pytest.raises(ValueError):
        export.validate(old, binary=True, timed=True)
