"""End-to-end checks for the opt-in V10.2 paired bench workflow."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import labels, pipeline, timing, zero, zero_runtime, versions
from event_workstation.tests.test_activity_v9 import build_snapshot

API = "/api/muscle-activity/experimental/"


def workstation(directory, no_auth=True):
    app = FastAPI()
    lp_activity_web.register(app, directory, [], no_auth, show_v2=False)
    return TestClient(app)


@pytest.mark.parametrize("no_auth", [True, False])
def test_experiment_is_a_separate_job_and_download(tmp_path, monkeypatch, no_auth):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    with workstation(tmp_path, no_auth) as client:
        html = client.get("/muscle-activity/experimental")
        assert html.status_code == 200 and "{{" not in html.text
        assert "Train experimental from snapshot" in html.text
        assert "Rebuild &amp; train experimental" in html.text
        assert "fetch('" + API in html.text
        assert 'href="/muscle-activity/experimental"' in client.get("/muscle-activity/v10.2").text
        assert client.get(API + "status").json()["runs"] == []
        assert client.get(API + "runs/reference/LP_ACTIVITY.h").status_code == 404
        assert client.post(API + "jobs/train").status_code == 409
        assert client.post(API + "jobs/run", json={"trials": 0}).status_code == 422
        assert client.post(API + "jobs/run").status_code == 200
        assert calls[-1][-3:] == ["zero-run", "--trials", "400"]
        assert client.post(API + "jobs/train", json={"trials": 1}).status_code == 409


def test_zero_runtime_reset_duplicate_and_channel_independence():
    params = {k: (a + b) / 2 for k, (a, b) in zero_runtime.PARAMETERS.items()}
    data = np.zeros((100, 3, 7), dtype="f4")
    data[:, :, 0] = 0.85
    data[:, :, 1:6] = 8
    data[:, :, 6] = 1
    data[0, :, 0] = -1
    data[42:60, 0, 0] = -1
    data[50:, 1, 1:6] = 0
    data[60:, 1, 0] = 0
    q = zero_runtime.apply(data, params)
    assert (q[25] == 85).all()
    assert (q[42:60, 0] == -1).all() and q[-1, 1] == 0
    assert (q[1:, 2] == 85).all()
    extra = data.repeat(2, axis=0)
    extra[1::2, :, 6] = 0
    np.testing.assert_array_equal(zero_runtime.apply(extra, params), q.repeat(2, axis=0))
    np.testing.assert_array_equal(
        zero_runtime.apply(np.ascontiguousarray(data[:, ::-1]), params), q[:, ::-1]
    )


def test_experimental_training_replay_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    state = tmp_path / "lp_activity_v9"
    root = state / "snapshots" / "sample"
    build_snapshot(root)
    manifest = lp.read_json(root / "manifest.json")
    kinds = ["MID_LONG_PRESS", "STRONG_LONG_PRESS", "SOFT_LONG_PRESS", "DRAG_AND_DROP", "SWIPE"]
    for i, r in enumerate(manifest["records"]):
        if not r["quiet"]:
            r["kind"] = kinds[(i + r["fold"]) % len(kinds)]
    lp.atomic_json(root / "manifest.json", manifest)
    lp.atomic_json(state / "latest.json", dict(pipeline.summarize(*labels.load(root)), folder="sample"))
    seen = []

    def markers(m, test=False):
        selections = list((state / versions.EXPERIMENTAL.runs).glob("*/selection.json"))
        assert bool(selections) == test
        seen.append(test)
        return {
            i: [(1600.0, 3000.0, None)]
            for i, r in enumerate(m["records"])
            if not r["quiet"] and (r["fold"] == 0) == test
        }, {}

    monkeypatch.setattr(timing, "load_markers", markers)
    pipeline.execute(state, "zero-train", trials=2)
    assert seen == [False, True]
    folder = next((state / versions.EXPERIMENTAL.runs).iterdir())
    report = lp.read_json(folder / "report.json")
    frozen = lp.read_json(folder / "manifest.json")
    assert len(frozen["records"]) == len(manifest["records"])
    assert frozen["id"] == report["snapshot"]
    assert lp.read_json(folder / "reviews.json") == []
    assert report["integer_mismatches"] == 0 and report["base_trial"] == 246
    assert report["files"] == 5 and report["trials"] == 2
    assert report["candidate"]["exposure"]["quiet"]["files"] == 1
    assert report["base"]["timing"]["events"] == report["candidate"]["timing"]["events"] == 4
    assert report["arm"].get("linked_bytes", 0) <= 20480
    log = lp.read_json(folder / "trials.json")
    assert report["chosen"] == max(log["completed"], key=lambda r: r["utility"])["number"]
    with workstation(tmp_path) as client:
        run = client.get(API + "status").json()["runs"]
        assert run == [folder.name]
        route = API + "runs/" + folder.name + "/"
        assert client.get(route + "model.jl").status_code == 404
        r = client.get(route + "LP_ACTIVITY.h")
        assert r.headers["X-LP-Activity-Pipeline"] == zero.SCHEMA
        assert "#define LP_ACTIVITY_ZERO_CANDIDATE 1" in r.text
        assert "lp_activity_get_zero_candidate(" in r.text
        assert "lp_activity_predict_probabilities(" in r.text
        assert "fit_check" not in r.text.lower()
        assert client.get(route.replace("experimental", "v10.2") + "LP_ACTIVITY.h").status_code == 404
        (folder / "LP_ACTIVITY.h").write_bytes(r.content + b"// changed")
        assert client.get(route + "LP_ACTIVITY.h").status_code == 409


def test_zero_quiet_examples_respect_reviews_and_keep_reserved_files_out():
    # The four files are a quiet training file, a test file, a diagnostic and a warmup.
    meta = dict(
        fold=np.array([1, 0, 3, 2]),
        stress=np.array([False, False, True, False]),
        file=np.arange(4),
        quiet=np.ones(4, bool),
        kinds=["NOTHING"],
        protocol=np.zeros(4, int),
    )
    y = np.full((4, 3), labels.REST)
    y[0] = [labels.ACTIVE, labels.UNCERTAIN, labels.REST]
    a = dict(t=np.array([2000, 2000, 2000, 200]), manual=np.ones_like(y, bool), y=y)
    x = np.zeros((4, 3, 105), "f4")
    _, _, active, files, quiet, folds = zero.examples(
        {}, a, meta, x, np.ones_like(y, bool), timing.Replay([], a["t"], {})
    )
    assert files.tolist() == [0, 0] and folds.tolist() == [1, 1]
    assert active.tolist() == [True, False] and quiet.tolist() == [False, True]
