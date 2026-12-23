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
    evaluate,
    export,
    labels,
    metrics,
    oracle,
    orientation,
    replay as field_replay,
    train,
    soft,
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
        assert "Rebuild &amp; train V9.5" in home.text
        assert "Train V9.5 from snapshot" in home.text
        assert "V9.2 · Previous regression" in home.text
        assert "V9.4 · Previous regression" in home.text
        assert "Orientation consistency" in home.text
        assert "Mostly relaxed recordings" in home.text
        assert "Test files at the same cutoff" in home.text
        assert "Download V9.5 LP_ACTIVITY.h" in home.text
        assert f"fetch('{API}'" in home.text
        assert "fetch('/api/muscle-activity/'" not in home.text
        assert 'id="trials" value="400"' in home.text
        assert "LightGBM regression" in home.text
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
    assert report["sampling"]["soft_rows"] > 0.08 * report["search_rows"]
    assert report["sampling"]["recovered_rows"] > report["sampling"]["bridged_rows"] > 0
    assert report["previous_test"]["target_sha256"] == report["snapshot"]["target_sha256"]
    assert report["previous_test"]["frame_sha256"] == report["historical"]["frame_sha256"]
    for source, points in (
        (report["historical"], report["historical"]["models"]["regression"]),
        (report["previous_test"], report["previous_test"]["points"]),
    ):
        replay = source["fixed"]
        assert replay["quiet_files"] > 0
        for p in points.values():
            t = p["threshold"]
            assert replay["occupancy"][t] == pytest.approx(p["occupancy"])
            assert replay["motion_rest_high"][t] == pytest.approx(p["motion_rest_high"])
            for level in ("soft", "mid", "strong"):
                assert replay["hits"][level][t] == pytest.approx(p["effort"][level]["recall"])
                assert replay["coverage"][level][t] == pytest.approx(p["hold_coverage"][level])
    assert report["snapshot"]["priority_clips"] > 0
    assert report["refit"]["weights"] == train.REFIT_WEIGHTS
    study = lp.read_json(REF / "trials.json")
    assert study["objective"] == report["objective"] == "orientation-v9.5"
    assert study["completed"][0]["orientation"] == report["refit"]["orientation"]
    assert report["chosen"]["loss"] == min(t["loss"] for t in study["completed"])
    for t in study["completed"]:
        assert t["orientation"]["score"] is not None
        assert t["loss"] == pytest.approx(
            orientation.loss(t["rmse"], t["pooled_utility"], t["orientation"])
        )
    assert set(report["field"]) == set(orientation.POSES)
    for pose in orientation.POSES:
        assert report["previous_test"]["field"][pose]["sha256"] == report["field"][pose]["sha256"]
    assert set(report["historical"]["orientation"]["measures"]) == set(orientation.WEIGHTS)
    assert lp.read_json(REF / "model.json")["refit_weights"] == train.REFIT_WEIGHTS
    for i, k in enumerate(metrics.BUDGETS):
        trial = report["refit"]
        point = report["development"]["regression"][str(k)]
        assert point["threshold"] == trial["thresholds"][i]
        assert point["weak"]["macro"] == pytest.approx(trial["weak"][i])
        assert point["effort"]["soft"]["recall"] == trial["soft"][i]
        assert np.mean(list(point["hold_coverage"].values())) == pytest.approx(trial["hold"][i])
        assert point["motion_rest_high"] == trial["motion_high"][i]
    assert report["candidates"] == 100 and len(report["inputs"]) in train.WIDTHS
    assert report["snapshot"]["split"] == "sha256-file-v1"
    assert report["chosen"]["number"] == lp.read_json(REF / "trials.json")["completed"][0]["number"]
    assert "#define LP_ACTIVITY_REGRESSION_REVISION 5" in header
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
    a = dict(
        y=np.array([[0, 1, 1], [1, -1, -2], [-3, 1, 1]]), z=np.arange(9).reshape(3, 3).astype("f4")
    )
    valid = np.ones((3, 3), bool)
    valid[2, 2] = False
    t = train.targets(a, valid)
    assert t[0] == t[6] == 0 and 0 < t[1] < t[2] < t[3] < t[7] < 1
    assert t[4] == t[5] == t[8] == -1


def test_refit_keeps_positive_ratios_and_increases_early_rest_after_balancing():
    rows = np.array([0, 1, 3, 4, 5])
    meta = dict(file=np.array([0, 1]))
    plan = dict(
        target=np.array([0, 0.7, -1, 0, 1, 0], dtype="f4"),
        release=np.array([False, False, False, True, False, False]),
        weak=np.array([False, True, False, False, False, False]),
        mass=np.array([1, 2]),
        soft_file=np.array([True, False]),
    )
    config = dict(weak_boost=2.0, soft_mass=5.0)
    base = train.weights(plan["target"][rows], meta["file"][rows // 3], plan, rows, **config)
    tuned = train.refit_weights(plan, meta, rows, config)
    relative = tuned / base
    assert tuned.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(relative / relative[1], [1.12, 1, 1.40, 1, 1.12], rtol=1e-6)


def test_trial_request_reaches_worker(tmp_path, monkeypatch):
    from event_workstation.activity_v8 import web

    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    with TestClient(app) as client:
        for n in [0, 100001, False, 2.2, "3"]:
            assert client.post(API + "jobs/run", json={"trials": n}).status_code == 422
        for body, n in [({}, 400), ({"trials": 500}, 500)]:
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


def test_fixed_cutoff_keeps_missing_scores_and_tracks_quiet_file_contributions():
    a = arrays()
    a["y"][:] = labels.REST
    a["manual"] = np.ones_like(a["y"], bool)
    ids = np.arange(len(a["t"]))
    files = np.where(ids < 100, 4, 17)
    meta = dict(file=files, protocol=ids * 0, kinds=["ARCHIVE"], reverse=ids < 0)
    bench = metrics.Local(a, meta, ids, reviewed=True)
    q = np.full_like(a["y"], -1, dtype="i2")
    q[:20, 1] = q[100:160, 0] = 50
    result = evaluate.fixed_cutoffs(bench, q, files)
    assert result["quiet_files"] == 2
    assert result["top_quiet"][50] == {"file": 17, "share": 0.75}
    assert result["top_quiet"][51] is None
    assert result["occupancy"][0] == result["occupancy"][50] == pytest.approx(80 / (199 * 3))
    assert result["occupancy"][51] == 0
    assert result["motion_rest_high"] == [None] * 101
    bench.rest[:] = False
    missing = evaluate.fixed_cutoffs(bench, q, files)
    assert missing["quiet_files"] == 0 and missing["occupancy"] == [None] * 101


def test_blind_web_and_human_overrides(tmp_path):
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    client = TestClient(app)
    assert "/muscle-activity/v9" in client.get("/muscle-activity").text
    assert "Blind review" in client.get("/muscle-activity/v9").text
    assert (
        client.get(API + "runs/reference/LP_ACTIVITY.h").content
        == export.validate(REF).read_bytes()
    )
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
    assert r["chosen"]["orientation"]["score"] is None
    assert r["chosen"]["loss"] == pytest.approx(
        r["chosen"]["rmse"] + 0.65 * (1 - r["chosen"]["pooled_utility"])
    )
    assert r["snapshot"]["folds"]["0"]["files"] == 5
    assert set(lp.read_json(folder / "rfe_report.json")["by_validation_fold"]) == {
        "1",
        "2",
        "3",
        "4",
    }
    assert r["regression"]["n"] > 0
    assert "previous_test" not in r
    assert r["sampling"]["soft_rows"] == 0
    assert export.validate(folder).is_file()
    assert r["parity"]["integer_mismatches"] == 0


def evidence_arrays():
    n = 100
    raw = np.full((n, 3, 5), 800, dtype="u2")
    raw[40:60, 0, 1:3] += 350
    y = np.full((n, 3), labels.REST, dtype="i1")
    y[40:60, 0] = labels.UNCERTAIN
    z = np.zeros_like(y, dtype="f4")
    z[40:60, 0] = 1.05
    t = np.arange(n, dtype=float) * 20
    a = dict(raw=raw, t=t, y=y, z=z, gap=t == 0, manual=np.zeros_like(y, bool))
    r = dict(
        sha="1" * 64,
        frames=n,
        offset=0,
        kind=soft.SOFT,
        fold=1,
        clock="SpectrumCounter",
        quiet=False,
        stress=False,
    )
    return dict(records=[r]), a, np.ones_like(y, dtype="u1")


def test_soft_support_needs_local_fresh_spectra_and_preserves_scoring_intervals():
    m, a, valid = evidence_arrays()
    original = train.targets(a, valid)
    y = a["y"].copy()
    plan = soft.prepare(m, a, valid, original)
    recovered = plan["recovered"].reshape(y.shape)
    assert np.flatnonzero(recovered[:, 0]).tolist() == list(range(43, 57))
    assert not recovered[:, 1:].any()
    assert (plan["target"][recovered.ravel()] > 0).all()
    np.testing.assert_array_equal(a["y"], y)
    np.testing.assert_array_equal(original, train.targets(a, valid))
    assert (original[recovered.ravel()] == -1).all()
    # Changes on another channel cannot support a repeated observation.
    a["raw"][:, 1, 1] += np.arange(len(y), dtype="u2")
    m["records"][0]["clock"] = "changed PSD"
    assert not soft.prepare(m, a, valid, original)["recovered"].any()
    m["records"][0]["clock"] = "SpectrumCounter"
    a["raw"][:, 0, 2] = 800
    assert not soft.prepare(m, a, valid, original)["recovered"].any()


@pytest.mark.parametrize("block", ["quiet", "stress", "test", "manual", "invalid", "warmup", "gap"])
def test_training_evidence_respects_boundaries(block):
    m, a, v = evidence_arrays()
    r = m["records"][0]
    if block in ("quiet", "stress"):
        r[block] = True
    elif block == "test":
        r["fold"] = 0
    elif block == "manual":
        a["manual"][49, 0] = True
    elif block == "invalid":
        a["y"][49, 0] = labels.INVALID
    elif block == "warmup":
        v[49, 0] = 0
    elif block == "gap":
        a["gap"][49] = True
    plan = soft.prepare(m, a, v, train.targets(a, v))
    assert not plan["recovered"].reshape(-1, 3)[47:52, 0].any()


def test_dip_requires_activity_on_both_sides_and_preserves_release():
    m, a, v = evidence_arrays()
    a["y"][40:60, 0] = labels.ACTIVE
    a["y"][45:47, 0] = labels.UNCERTAIN
    a["z"][45:47, 0] = 0.52
    a["y"][56:60, 0] = labels.UNCERTAIN
    a["z"][56:60, 0] = 0.52
    orig = train.targets(a, v)
    plan = soft.prepare(m, a, v, orig)
    assert plan["bridges"] == 2
    assert np.flatnonzero(plan["recovered"].reshape(-1, 3)[:, 0]).tolist() == [45, 46]
    assert (plan["target"].reshape(-1, 3)[60:, 0] == 0).all()
    assert plan["release"].reshape(-1, 3)[60, 0]
    assert not plan["release"].reshape(-1, 3)[64, 0]
    a["gap"][46] = True
    assert soft.prepare(m, a, v, orig)["bridges"] == 0
    a["gap"][46] = False
    a["y"][46, 0] = labels.REST
    assert soft.prepare(m, a, v, train.targets(a, v))["bridges"] == 0


def test_soft_selection_keeps_manual_examples_and_excludes_test_files():
    rec = [
        dict(sha=f"{i:016x}" + "0" * 48, offset=200 * i, frames=200, fold=i, kind=k)
        for i, k in enumerate((soft.SOFT, soft.SOFT, "MID_LONG_PRESS", "TAP"))
    ]
    m = dict(records=rec)
    manual = np.zeros((800, 3), bool)
    manual[200:205] = True
    a = dict(manual=manual)
    y = np.tile(np.array([0.0, 1.0, 0.5]), 800)
    plan = dict(
        target=y,
        weak=y == 0.5,
        release=y == 0,
        mass=np.array([8, 8, 2, 1]),
        soft_file=np.array([True, True, False, False]),
    )
    rows = soft.select(m, a, plan)
    assert np.array_equal(rows, soft.select(m, a, plan))
    assert np.unique(rows).size == len(rows)
    assert np.bincount(rows // 600).tolist() == [0, 384 + 15, 96, 48]
    assert np.isin(np.flatnonzero(manual), rows).all()
    assert plan["weak"][rows[(rows // 600) == 1]].sum() >= 128
    for ix in [rows, np.arange(600, len(y))]:
        fid = ix // 600
        w = train.weights(y[ix], fid, plan, ix, 1.0, 5.0)
        assert np.isclose(w[y[ix] > 0].sum(), w[y[ix] == 0].sum())
        assert w[fid == 1].sum() > w[fid == 3].sum() * 3


def test_priority_review_uses_old_journal_and_hides_model_and_fold(tmp_path):
    state = tmp_path / "lp_activity_v9"
    root = state / "snapshots" / "old"
    m = build_snapshot(root)
    for r in m["records"]:
        if not r["quiet"]:
            r["kind"] = soft.SOFT
    lp.atomic_json(root / "manifest.json", m)
    source = (root / "queue.json").read_bytes()
    lp.atomic_json(
        state / "latest.json", dict(pipeline.summarize(*labels.load(root)), folder="old")
    )
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    with TestClient(app) as client:
        queue = client.get(API + "snapshot/queue.json").json()
        added = [t for t in queue if t.get("priority")]
        assert added and all(data.file_fold(t["sha"]) for t in added)
        assert queue[len(added) :] == lp.read_json(root / "queue.json")
        clip = client.get(API + "clip?reviewer=alpha").json()
        assert clip["queue"] == m["queue_id"] and clip["id"] == added[0]["id"]
        assert not {"priority", "reason", "fold", "scores", "z", "y"} & set(clip)
        lo, hi = clip["start"], clip["end"]
        vote = dict(
            id=clip["id"],
            event=clip["id"],
            reviewer="alpha",
            source="human",
            confidence="high",
            channel=clip["channel"],
            label="UNCERTAIN",
            reason="",
            revision=0,
            queue=clip["queue"],
            onset_min=lo,
            start=lo,
            end=hi,
            offset_max=hi,
        )
        assert client.post(API + "review", json=vote).status_code == 200
        assert client.get(API + "status").json()["snapshot"]["reviewed"] == 1
        assert len(lp.read_json(state / (m["queue_id"] + ".json"))) == 1
        assert (root / "queue.json").read_bytes() == source


def test_matched_quiet_curve_interpolates_discrete_scores_without_selecting_a_cutoff():
    from types import SimpleNamespace
    from event_workstation.activity_v9.evaluate import matched_quiet

    # One 10% quiet-time step, with the event tied at the same integer score.
    # Interpolated hits rise from 10% to 50% over 1–5% quiet occupancy.
    quiet = np.arange(11) < 10
    b = SimpleNamespace(
        rest=quiet,
        dt=np.ones(11),
        rest_time=10,
        pos=~quiet,
        b=np.array([10]),
        strength=np.array([1.0]),
        faint=np.array([False]),
        owner=np.array([2]),
        effort={"soft": np.array([True])},
        motion_rest=np.zeros(11, bool),
    )
    q = np.zeros((11, 1), "i2")
    q[[0, -1]] = 60
    result = matched_quiet(b, q, 1.2)
    assert result["effort"]["soft"] == pytest.approx(0.3)
    assert result["weak"] == pytest.approx(0.3)
    assert result["motion_rest_high"] is None
    q[quiet] = -1
    assert matched_quiet(b, q, 1.2) == {}


def test_orientation_loss_favors_consistency_without_rewarding_uniform_failure():
    def candidate(rates, n=2):
        return orientation.summarize({"mid": dict(
            rates={p: [r] * 3 for p, r in zip(orientation.POSES, rates)},
            files=dict(horizontal=4, vertical=3, reverse=n),
        )})

    steady = candidate([0.7, 0.7, 0.7])
    uneven = candidate([1, 1, 0.1])
    assert steady["mean"] == pytest.approx(uneven["mean"])
    assert steady["gap"] == 0 and uneven["gap"] == pytest.approx(0.9)
    loss = lambda s: orientation.loss(0.2, 0.5, s)
    assert loss(steady) < loss(uneven) < loss(candidate([0, 0, 0]))
    # Equal means and floors: a wider gap must cost more. Reducing just the
    # best result to manufacture consistency must never earn a better rank.
    narrow = candidate([0.5, 0.8, 0.8])
    wide = candidate([0.5, 0.6, 1.0])
    assert loss(narrow) < loss(wide) < loss(candidate([0.5, 0.6, 0.9]))
    assert wide["score"] == pytest.approx(0.5 * 0.7 + 0.5 * 0.5 - 0.15 * 0.5)
    assert candidate([0.7] * 3, n=1)["score"] is None
    assert loss(candidate([1] * 3, n=1)) == pytest.approx(0.2 + 0.65 * 0.5)


def test_orientation_file_means_fixed_cutoffs_unknown_and_invalid_scores():
    from types import SimpleNamespace

    # Horizontal has one long high file and one short low file, each worth half.
    owner = np.array([0] * 10 + [1, 2, 3, 4, 5, 6])
    n = len(owner)
    b = SimpleNamespace(
        frame_file=owner, file_pose=np.array([0, 0, 1, 1, 2, 2, -1]), n=n,
        pos=np.ones(n, bool), dt=np.ones(n), effort={"mid": np.ones(n, bool)},
        duration=np.full(n, 600), length=np.ones(n, dtype=int),
        hold_rest=np.zeros(n, bool), motion_rest=np.ones(n, bool),
    )
    cells, assess = orientation.prepare(b)
    q = np.array([60] * 10 + [0, 25, 40, -1, 60, 100])
    summary = assess(q[cells])
    high = summary["measures"]["mid"]
    low = summary["measures"]["motion_rest"]
    assert high["files"] == dict(horizontal=2, vertical=2, reverse=2)
    assert high["rates"]["horizontal"] == pytest.approx([0.5] * 3)
    assert high["rates"]["vertical"] == pytest.approx([1, 0.5, 0])
    assert high["rates"]["reverse"] == pytest.approx([0.5] * 3)
    assert low["rates"]["reverse"] == pytest.approx([0] * 3)
    assert low["rates"]["vertical"] == pytest.approx([0, 0.5, 1])
    assert summary["measures"]["strong"]["rates"]["reverse"] is None


def test_pose_weighting_uses_only_files_in_the_current_training_partition():
    files = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    pose = np.array([0, 0, 1, 2, -1, 1, 2, 2])
    kinds = np.array([0, 0, 0, 0, 0, 1, 1, 0])
    adjusted = orientation.balance(files, pose, kinds)
    np.testing.assert_allclose(adjusted, [2/3, 2/3, 2/3, 4/3, 4/3, 1, 1, 1])
    pose[-1] = 0
    np.testing.assert_array_equal(orientation.balance(files, pose, kinds), adjusted)


def test_frozen_field_files_replay_on_export_without_entering_the_snapshot(tmp_path):
    import gzip

    manifest = lp.read_json(REF / "manifest.json")
    sources = {row[0] for row in manifest["records"]}
    checks = field_replay.checks(export.compile_stream(export.validate(REF), tmp_path))
    assert checks == lp.read_json(REF / "report.json")["field"]
    for pose, summary in checks.items():
        assert summary["sha256"] not in sources
        assert summary["valid_electrode_ms"] > 0
        assert summary["high"] == sorted(summary["high"], reverse=True)
        with gzip.open(ROOT / "orientation_checks" / (pose + ".csv.gz"), "rt") as f:
            columns = f.readline().strip().split(",")
            assert len(columns) == 16 and columns[0] == "Timestamp"
            assert all(col.startswith("p_core->emg_psd[0]") for col in columns[1:])
            assert f.readline().split(",")[0] == "0"


def test_orientation_search_ignores_test_files_and_wearers(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    root = tmp_path / "snapshot"
    build_snapshot(root)
    m, a = labels.load(root)
    for i, r in enumerate(m["records"]):
        r["pose"] = orientation.POSES[i % 3]
        if not r["quiet"]:
            r["kind"] = "MID_LONG_PRESS"
    meta = train.index(m, a)
    x, v = encoder.encode(a["raw"], meta["reset"], meta["counted"])
    y = train.targets(a, v)
    plan = soft.prepare(m, a, v, y)

    stages = []

    def run(name):
        dest = tmp_path / name
        dest.mkdir()
        return train.search(
            m, a, train.index(m, a), x, v, y, dest, 2, False, lambda stage, *_: stages.append(stage), plan
        )

    study = run("before")
    assert "orientation" in stages[-1] and "gap" in stages[-1]
    assert all(row["orientation"]["score"] is not None for row in study["completed"])
    for i, r in enumerate(m["records"]):
        r["user"] = "new" + str(i)
        if r["fold"] == 0:
            r["pose"] = None
    x[meta["fold"] == 0] = -999
    assert run("after") == study
