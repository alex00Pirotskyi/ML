import re

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8.inventory import fingerprint
from event_workstation.activity_v9 import (
    ROOT,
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
        assert "trialCount" not in home.text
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
        assert header.headers["X-LP-Activity-Pipeline"] == SCHEMA
        assert "#define LP_ACTIVITY_RUNTIME_VERSION 9" in header.text


def test_reference_and_fold_integrity():
    header = export.validate(REF).read_text()
    assert "lp_activity_predict_probabilities(" in header
    assert "lp_activity_pair_step" not in header and "fit_check" not in header
    report = lp.read_json(REF / "report.json")
    manifest = lp.read_json(REF / "manifest.json")
    assert report["selection_evidence"] == "provisional"
    assert report["parity"]["arm"]["linked_bytes"] <= 20480
    assert report["parity"]["numpy_error"] == 0
    assert manifest["queue_sha"] == fingerprint(lp.read_json(REF / "queue.json"))
    people = {}
    ids = set()
    for sha, user, fold, *_ in manifest["records"]:
        assert people.setdefault(user, fold) == fold and sha not in ids
        ids.add(sha)
    for name, rows in lp.read_json(REF / "curves.json").items():
        assert len(rows) == 101
        for k, threshold in metrics.thresholds(rows).items():
            assert report["historical"]["models"][name][k]["threshold"] == threshold
            assert report["orientation"]["models"][name][k]["threshold"] == threshold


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
    values = np.where(valid, train.predict(model, x.reshape(-1, 32)).reshape(valid.shape), -1)
    np.testing.assert_array_equal(oracle.replay(model, raw, reset, counted), values)
    compiled = export.compile_stream(export.validate(REF), tmp_path)
    y, q = compiled(raw, reset)
    np.testing.assert_array_equal(q, metrics.quantize(values))
    assert (q[:32] < 0).all() and (q[3100:3132] < 0).all() and (q[45:112, 2] < 0).all()
    assert (q[64:3064, 0] > 80).all() and q[3064, 0] < 50
    for c in range(3):
        altered = np.zeros_like(raw)
        altered[:, c] = raw[:, c]
        np.testing.assert_array_equal(compiled(altered, reset)[0][:, c], y[:, c])
    raw[:] = 850
    assert (compiled(raw, reset)[1] < 0).all()
    assert (compiled(raw, reset, True)[1][32] >= 0).all()


@pytest.mark.parametrize("name", train.SPECS)
def test_each_possible_export(tmp_path, name):
    rng = np.random.default_rng(5)
    raw = rng.integers(500, 15000, (320, 3, 5), "u2")
    reset = np.arange(len(raw)) % 80 == 0
    features = train.SPECS[name]
    model = dict(
        inputs=features, weights=rng.normal(size=len(features)).astype("f4").tolist(), bias=-0.75
    )
    x, v = encoder.encode(raw, reset)
    expected = np.where(v, train.predict(model, x.reshape(-1, 32)).reshape(v.shape), -1)
    p = tmp_path / "tmp.h"
    p.write_text(export.header(model))
    run = export.compile_stream(p, tmp_path)
    np.testing.assert_array_equal(run(raw, reset)[1], metrics.quantize(expected))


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
    meta = dict(person=ids * 0, protocol=ids * 0, kinds=["ARCHIVE"], reverse=ids < 0)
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
    task = dict(sha="test", id="blind", channel=2, reason="weak", fold=1, start=0, end=3000)
    queue = fingerprint([task])
    lp.atomic_json(folder / "queue.json", [task])
    m = dict(
        schema=SCHEMA,
        teacher=TEACHER,
        features=FEATURES,
        frames=200,
        queue_id=queue,
        records=[dict(sha="test", frames=200, offset=0, fold=1, stress=False, quiet=False)],
    )
    lp.atomic_json(folder / "manifest.json", m)
    lp.atomic_json(state / "latest.json", dict(schema=SCHEMA, folder="test", queue_sha=queue))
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
