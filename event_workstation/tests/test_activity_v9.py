import re

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8.inventory import fingerprint
from event_workstation.activity_v9 import (
    ROOT,
    MODEL_SCHEMA,
    data,
    pipeline,
    SCHEMA,
    TEACHER,
    FEATURES,
    encoder,
    export,
    labels,
    metrics,
    oracle,
    train,
)

REF = ROOT / "reference"
API = "/api/muscle-activity/v9/"


@pytest.mark.parametrize("no_auth", [True, False])
def test_workstation_default_is_v9_and_legacy_pages_are_separate(tmp_path, no_auth):
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], no_auth, show_v2=False)
    with TestClient(app) as client:
        home = client.get("/muscle-activity")
        assert home.status_code == 200
        assert home.content == client.get("/muscle-activity/v9").content
        assert "Muscle activity · V9" in home.text
        assert "Rebuild &amp; train V9" in home.text
        assert "Download V9 LP_ACTIVITY.h" in home.text
        assert f"fetch('{API}'" in home.text
        assert "fetch('/api/muscle-activity/'" not in home.text
        assert 'id="trials" value="40"' in home.text
        assert 'LightGBM regression' in home.text
        assert "Older versions" in home.text
        for version in (7, 8):
            route = f"/muscle-activity/v{version}"
            assert f'href="{route}"' in home.text
            legacy = client.get(route)
            assert legacy.status_code == 200
            assert f"Muscle activity · V{version}" in legacy.text
            assert re.search(r'href="/muscle-activity"[^>]*>Back to V9', legacy.text)
        for version in (5, 6):
            assert f"V{version} · Header only" in home.text
        assert client.get(API + "status").json()["runs"] == ["reference"]
        header = client.get(API + "runs/reference/LP_ACTIVITY.h")
        assert header.headers["X-LP-Activity-Pipeline"] == MODEL_SCHEMA
        assert "#define LP_ACTIVITY_RUNTIME_VERSION 9" in header.text


def test_reference_and_fold_integrity():
    header = export.validate(REF).read_text()
    assert "lp_activity_predict_probabilities(" in header
    assert "lp_activity_pair_step" not in header and "fit_check" not in header
    report = lp.read_json(REF / "report.json")
    manifest = lp.read_json(REF / "manifest.json")
    assert report["selection_evidence"] == "provisional"
    assert report["parity"]["arm"]["linked_bytes"] <= 20480
    assert report["parity"]["integer_mismatches"] == 0
    assert report["trials"] == 40 and report["completed"] == 40
    assert report["candidates"] == 100 and len(report["inputs"]) in train.WIDTHS
    assert report["snapshot"]["split"] == "sha256-file-v1"
    assert report["chosen"]["number"] == lp.read_json(REF / "trials.json")["completed"][0]["number"]
    assert "#define LP_ACTIVITY_REGRESSION_REVISION 2" in header
    assert manifest["queue_sha"] == fingerprint(lp.read_json(REF / "queue.json"))
    ids = set()
    for sha, fold, *_ in manifest["records"]:
        assert data.file_fold(sha) == fold and sha not in ids
        ids.add(sha)
    for name, rows in lp.read_json(REF / "curves.json").items():
        assert len(rows) == 101
        for k, threshold in metrics.thresholds(rows).items():
            assert report["historical"]["models"][name][k]["threshold"] == threshold


def test_local_stream_oracle_and_invariance(tmp_path):
    rng = np.random.default_rng(9321)
    raw = rng.integers(795, 805, (3300, 3, 5), "u2")
    raw[64:3064, 0, 1:] += 15000
    raw[45:80, 2] = 65535
    raw[130:250, 0] = raw[129, 0]
    reset = np.zeros(len(raw), bool)
    reset[[0, 3100]] = True
    counted = np.zeros_like(reset)
    model = lp.read_json(REF / "model.json")
    x, valid = encoder.encode(raw, reset, counted)
    import lightgbm
    from types import SimpleNamespace

    booster = lightgbm.Booster(model_file=str(REF / "model.txt"))
    reg = SimpleNamespace(booster_=booster, n_features_in_=booster.num_feature())
    selected = x.reshape(-1, encoder.DIM)[:, model["inputs"]]
    py = oracle.predict(reg, selected).clip(0, 1)
    np.testing.assert_allclose(
        py, booster.predict(selected, num_threads=1).clip(0, 1), atol=2e-6, rtol=0
    )
    values = np.where(valid, py.reshape(valid.shape), -1)
    compiled = export.compile_stream(export.validate(REF), tmp_path)
    y, q = compiled(raw, reset)
    np.testing.assert_array_equal(q, metrics.quantize(values))
    assert (q[:32] < 0).all() and (q[3100:3132] < 0).all() and (q[45:112, 2] < 0).all()
    assert q[64:3064, 0].mean() > q[3064:3100, 0].mean()
    for c in range(3):
        altered = np.zeros_like(raw)
        altered[:, c] = raw[:, c]
        np.testing.assert_array_equal(compiled(altered, reset)[0][:, c], y[:, c])
    raw[:] = 850
    assert (compiled(raw, reset)[1] < 0).all()
    assert (compiled(raw, reset, True)[1][32] >= 0).all()


@pytest.mark.parametrize("width", train.WIDTHS)
def test_regression_export_width(tmp_path, width):
    rng = np.random.default_rng(5)
    raw = rng.integers(500, 15000, (320, 3, 5), "u2")
    reset = np.arange(len(raw)) % 80 == 0
    x, v = encoder.encode(raw, reset)
    features = np.sort(rng.choice(encoder.DIM, width, replace=False)).tolist()
    xx = x.reshape(-1, encoder.DIM)[:, features]
    model = train.common._fit(
        xx, rng.random(len(xx)), np.ones(len(xx)), 1, dict(n_estimators=6, num_leaves=10)
    )
    export.write_header(tmp_path, model, features)
    build = tmp_path / "build"
    build.mkdir()
    run = export.compile_stream(tmp_path / "LP_ACTIVITY.h", build)
    target = oracle.predict(model, xx).clip(0, 1).reshape(v.shape)
    np.testing.assert_array_equal(run(raw, reset)[1], metrics.quantize(np.where(v, target, -1)))


def test_local_psd_differences_fresh_frame_and_reset():
    raw = np.random.default_rng(91).integers(500, 9000, (110, 3, 5), "u2")
    raw[40:51, 0] = raw[39, 0]
    reset = np.arange(len(raw)) % 55 == 0
    x, v = encoder.encode(raw, reset)
    assert len(set(encoder.NAMES)) == x.shape[-1] == 100
    np.testing.assert_array_equal(x[40:51, 0], np.repeat(x[39:40, 0], 11, axis=0))
    for lag in (1, 2, 4, 8):
        for band in range(5):
            db = x[:, 0, encoder.NAMES.index(f"db_zone{band}")]
            diff = x[:, 0, encoder.NAMES.index(f"diff_zone{band}_lag{lag}")]
            assert diff[51] == db[51] - db[40 - lag]
    np.testing.assert_array_equal(x[55:], encoder.encode(raw[55:], reset[55:])[0])
    assert (v[55:87] == 0).all()


def test_file_split_does_not_depend_on_people_or_cached_fold():
    rows = [dict(sha=f"{f:016x}" + "a" * 48, fold=2, user="one") for f in range(5)]
    m = data.partition(dict(records=rows))
    assert [r["fold"] for r in m["records"]] == list(range(5))
    renamed = data.partition(dict(records=[dict(r, user=str(i)) for i, r in enumerate(rows[::-1])]))
    assert [r["fold"] for r in renamed["records"]] == list(reversed(range(5)))
    with pytest.raises(ValueError, match="Duplicate"):
        data.partition(dict(records=rows + [rows[1]]))


def test_regression_targets_continuous_and_masked():
    a = dict(y=np.array([[0, 1, 1], [1, -1, -2], [-3, 1, 1]]), z=np.arange(9).reshape(3, 3).astype("f4"))
    valid = np.ones((3, 3), bool)
    valid[2, 2] = False
    t = train.targets(a, valid)
    assert t[0] == t[6] == 0 and 0 < t[1] < t[2] < t[3] < t[7] < 1
    assert t[4] == t[5] == t[8] == -1


def test_trial_request_reaches_worker(tmp_path, monkeypatch):
    from event_workstation.activity_v8 import web

    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    with TestClient(app) as client:
        for n in [0, 100001, False, 2.2, "3"]:
            assert client.post(API + "jobs/run", json={"trials": n}).status_code == 422
        for body, n in [({}, 40), ({"trials": 500}, 500)]:
            response = client.post(API + "jobs/run", json=body)
            assert response.json() == {"started": "run", "trials": n}
            assert calls[-1][-3:] == ["run", "--trials", str(n)]
            assert "event_workstation.activity_v9.pipeline" in calls[-1]
    assert len(calls) == 2


def arrays():
    n = 200
    raw = np.random.default_rng(55).integers(450, 5000, (n, 3, 5), "u2")
    t = np.arange(n, dtype=float) * 20
    gap = t == 0
    return dict(raw=raw, t=t, gap=gap, **labels.propose(raw, t, gap))


def test_local_metric_no_neighbor_credit_and_very_short_events():
    a = arrays()
    a["y"][:] = 0
    a["y"][66, 2] = a["y"][69:75, 2] = 1
    a["manual"] = np.ones_like(a["y"], bool)
    a["faint"] = a["y"] == 1
    n = len(a["t"])
    ids = np.arange(n)
    meta = dict(file=ids * 0, protocol=ids * 0, kinds=["ARCHIVE"], reverse=ids < 0)
    bench = metrics.Local(a, meta, ids, reviewed=True)
    q = np.zeros((n, 3), int)
    q[:, 0] = 100
    r = bench.report(q, 50, -100, True)
    assert r["weak"]["events"] == 2 and r["missed"] == 2 and r["single"]["events"] == 1
    assert r["longest_missed_ms"] == 120 and r["isolated"]["hits"] == 0
    q[66, 2] = 50
    assert bench.report(q, 50, -100)["reviewed_faint"]["hits"] == 1
    a["y"][:] = 0
    empty = metrics.Local(a, meta, ids, reviewed=True)
    assert empty.report(q, 50, 1, True)["weak"]["macro"] is None


def test_blind_web_and_human_overrides(tmp_path):
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    client = TestClient(app)
    assert "/muscle-activity/v9" in client.get("/muscle-activity").text
    assert "Blind review" in client.get("/muscle-activity/v9").text
    assert client.get(API + "runs/reference/LP_ACTIVITY.h").content == export.validate(REF).read_bytes()
    assert client.post(API + "jobs/train").status_code == 409
    assert client.post(API + "jobs/hold").status_code == 404
    assert client.get(API + "runs/reference/TAP_HOLD.h").status_code == 404
    state = tmp_path / "lp_activity_v9"
    folder = state / "snapshots" / "test"
    folder.mkdir(parents=True)
    a = arrays()
    for k, v in a.items():
        np.save(folder / (k + ".npy"), v)
    task = dict(sha="3" * 64, id="blind", channel=2, reason="weak", fold=1, start=0, end=3000)
    queue = fingerprint([task])
    lp.atomic_json(folder / "queue.json", [task])
    m = dict(
        schema=SCHEMA,
        teacher=TEACHER,
        features=FEATURES,
        frames=200,
        queue_id=queue,
        records=[dict(sha="3" * 64, frames=200, offset=0, fold=1, stress=False, quiet=False)],
    )
    lp.atomic_json(folder / "manifest.json", m)
    lp.atomic_json(state / "latest.json", dict(schema=SCHEMA, folder="test", queue_sha=queue))
    # A V9.1 snapshot may still carry an older fold. Keep its review key.
    expected = data.file_fold(task["sha"])
    assert expected != task["fold"]
    view = client.get(API + "snapshot/manifest.json").json()
    tasks = client.get(API + "snapshot/queue.json").json()
    assert view["records"][0]["fold"] == tasks[0]["fold"] == expected
    assert view["source_queue_id"] == queue and view["queue_id"] == fingerprint(tasks)
    assert client.get(API + "status").json()["snapshot"]["folds"][str(expected)]["files"] == 1
    clip = client.get(API + "clip?reviewer=A").json()
    assert not {"reason", "fold", "scores", "y", "old", "z"} & set(clip)
    vote = dict(
        id="blind",
        event="first",
        reviewer="A",
        source="human",
        confidence="high",
        reason="local rise",
        channel=2,
        label="ACTIVE",
        faint=True,
        revision=0,
        queue=queue,
        onset_min=600,
        start=700,
        end=800,
        offset_max=900,
    )
    assert client.post(API + "review", json=vote).status_code == 200
    assert client.post(API + "review", json=vote).status_code == 409
    assert not client.get(API + "clip?reviewer=B").json()["peers"]
    rows = client.get(API + "snapshot/reviews.json").json()
    result = labels.adjudicate(m, a, rows)
    assert result["faint"][35:41, 2].all() and (result["y"][30:35, 2] == labels.UNCERTAIN).all()
    vote.update(reviewer="B", revision=1, label="ARTIFACT", reason="interference")
    assert client.post(API + "review", json=vote).status_code == 200
    result = labels.adjudicate(m, a, client.get(API + "snapshot/reviews.json").json())
    assert result["conflict"][35:41, 2].all() and not result["faint"].any()


def build_snapshot(root):
    rng = np.random.default_rng(199)
    rec = []
    root.mkdir(exist_ok=True, parents=True)
    for f in range(5):
        for k in range(5):
            raw = rng.integers(780, 1020, (285, 3, 5), "u2")
            if k < 4:
                for j in range(6):
                    raw[45 + j * 37 : 55 + j * 37, j % 3, 1:] += 250 + j * 320
            sha = f"{f:016x}{k:048x}"
            t = np.arange(len(raw)) * 20.0
            np.savez(root / (sha + ".npz"), t=t, raw=raw, gap=t == 0)
            rec.append(
                dict(
                    user="same-person",
                    sha=sha,
                    fold=f,
                    clock="changed PSD",
                    frames=len(raw),
                    minutes=0.095,
                    kind="CONNECTED" if k == 4 else "ARCHIVE",
                    quiet=k == 4,
                    stress=False,
                    pose="horizontal",
                )
            )
    m = dict(
        records=rec,
        files=len(rec),
        exclusions={},
        seed=9091,
        id=fingerprint(rec),
        features=FEATURES,
        schema=SCHEMA,
        teacher=TEACHER,
    )
    lp.atomic_json(root / "inventory.json", m)
    return labels.prepare(root)


def test_file_regression_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    root = tmp_path / "snapshot"
    build_snapshot(root)
    folder = tmp_path / "run"
    r = pipeline.run_train(root, folder, [], trials=1)
    assert r["completed"] == 1 and r["historical"]["files"] == 5
    assert r["snapshot"]["folds"]["0"]["files"] == 5
    assert set(lp.read_json(folder / "rfe_report.json")["by_validation_fold"]) == {"1", "2", "3", "4"}
    assert r["regression"]["n"] > 0
    assert export.validate(folder).is_file()
    assert r["parity"]["integer_mismatches"] == 0
