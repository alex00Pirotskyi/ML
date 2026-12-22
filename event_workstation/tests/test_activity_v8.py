import shutil
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8 import ROOT, SCHEMA, FEATURES, TEACHER
from event_workstation.activity_v8 import inventory, labels, models, export, review, scoring, encoder
from event_workstation.activity_v8.pipeline import summarize

REF = ROOT / "reference"
API = "/api/muscle-activity/v8/"


def synthetic():
    # Flat rest, one minute of local activation, slow gain drift, clipping, reset.
    raw = np.full((3350, 3, 5), 800, "u2")
    raw[55:3055, 1, 1:] = 24000
    raw[80:280, 0, 1:] += np.arange(200, dtype="u2")[:, None]
    raw[140:150, 2] = 65535
    gap = np.zeros(len(raw), bool)
    gap[[0, 3200]] = True
    return raw, gap


def test_streaming_header_oracle_and_locality(tmp_path):
    p = lp.validate_detection_header(REF)
    model = lp.read_json(REF / "model.json")
    raw, gap = synthetic()
    x, valid = encoder.encode(raw, gap)
    a = dict(x=x, valid=valid, raw=raw, gap=gap)
    q, stats = export.verify(p, model, models.BASE, 88, a, np.arange(len(raw)))
    assert stats["independent_python_max_error"] <= 1e-6
    assert np.all(q[:46] == -1) and np.all(q[46] >= 0)
    assert np.all(q[140:196, 2] == -1) and np.all(q[196] >= 0)
    assert np.all(q[3200:3246] == -1)
    assert q[55, 1] == q[3054, 1] and q[55, 1] > 88
    assert np.all(q[55:3055, 0] < 88) and q[3055, 1] < 88
    replay = export.compile_stream(p, tmp_path)
    raw[:, 1:] = 0
    np.testing.assert_array_equal(q[:, 0], replay(raw, gap)[1][:, 0])
    assert np.all(replay(raw, gap, False)[1][:46] == -1)


@pytest.mark.parametrize("name", ["local_labels", "filtered", "quality", "adaptive_logistic"])
def test_alternate_export(name, tmp_path):
    rng = np.random.default_rng(54)
    raw = rng.integers(50, 16000, (500, 3, 5), dtype="u2")
    gap = np.zeros(len(raw), bool)
    gap[[0, 244]] = True
    x, valid = encoder.encode(raw, gap)
    flat = x.reshape(-1, 32)
    pool = (
        np.arange(len(flat)),
        (flat[:, 16] > 0).astype(int),
        np.zeros(len(flat), int),
        np.ones(len(flat)),
    )
    artifact = models.fit(models.VARIANTS.get(name, name), flat, pool, np.ones(len(x)), [1])
    header = tmp_path / "check.h"
    header.write_text(export.header(artifact, name, 55))
    export.verify(
        header, artifact, name, 55, dict(x=x, valid=valid, raw=raw, gap=gap), np.arange(len(x))
    )


def test_episodes_gap_and_invalid_are_censored():
    gap = np.zeros(12, bool)
    gap[[0, 3, 7]] = True
    on, off = scoring.episodes(np.array([60, 60, 0, 60, 60, -1, 60, 60, 60, 0, 0, 0]), gap, 60)
    assert list(on) == [1, 4, 8] and list(off) == [-3, -5, 10]
    alarm = scoring.alarms(np.full(12, 99), gap, np.ones(12, bool), np.full(12, 20.0), 60)
    assert alarm["alarms"] == 3 and alarm["longest_ms"] == 80
    assert scoring.choose_threshold([dict(threshold=0, per_min=0, false_fraction=0.5)]) == 101
    assert scoring.choose_threshold([dict(threshold=0, per_min=None, false_fraction=None)]) == 101


def test_hash_split_and_freshness():
    raw = np.random.default_rng(21).integers(100, 16000, (100, 3, 5), dtype="u2")
    frame = pd.DataFrame({"SpectrumCounter": [1, 1, 2, 3]})
    assert inventory.transitions(frame, np.zeros((4, 3, 5)))[0].tolist() == [0, 2, 3]
    assert inventory.transitions(pd.DataFrame(), np.repeat(raw, 3, axis=0))[0].tolist() == list(
        range(0, 300, 3)
    )
    assert set(inventory.signatures(raw)[::8]) & set(inventory.signatures(raw[15:] ^ 1))
    assert encoder.breaks(np.array([0, 20, 80, 141, 140]), np.zeros(5, bool)).tolist() == [
        True,
        False,
        False,
        True,
        True,
    ]


def test_wrong_schema_or_header_rejected(tmp_path):
    lp.atomic_json(tmp_path / "manifest.json", dict(schema=SCHEMA, features=FEATURES, teacher="old"))
    with pytest.raises(ValueError):
        labels.open_cache(tmp_path)
    for name in ("report.json", "LP_ACTIVITY.h"):
        shutil.copyfile(REF / name, tmp_path / name)
    assert lp.validate_detection_header(tmp_path).name == "LP_ACTIVITY.h"
    with (tmp_path / "LP_ACTIVITY.h").open("a") as h:
        h.write(" ")
    with pytest.raises(ValueError):
        lp.validate_detection_header(tmp_path)


def snapshot(root):
    root.mkdir(parents=True)
    raw, gap = synthetic()
    records = []
    for i in range(5):
        sha = str(i) * 64
        records.append(
            dict(
                sha=sha,
                frames=110,
                kind="MID_LONG_PRESS",
                user=str(i),
                fold=i,
                stress=False,
                minutes=0.037,
                ms=2200,
            )
        )
        np.savez(
            root / (sha + ".npz"),
            t=np.arange(110) * 20.0,
            raw=raw[:110],
            gap=gap[:110],
            presses=np.empty((0, 2)),
        )
    lp.atomic_json(
        root / "inventory.json",
        dict(schema=SCHEMA, teacher=TEACHER, features=FEATURES, records=records, id="unit", files=5),
    )
    labels.prepare(root)
    return labels.open_cache(root)


def vote(**kw):
    item = dict(
        id="test",
        schema=SCHEMA,
        sha="0" * 64,
        channel=0,
        event="1",
        reviewer="a",
        label="ACTIVE",
        confidence="high",
        source="human",
        reason="",
        start=1200,
        end=1220,
        onset_min=1160,
        offset_max=1240,
    )
    return dict(item, **kw)


def test_review_override_disagreement_abstention_and_short_event(tmp_path):
    m, a = snapshot(tmp_path / "x")
    info = models.layout(m)
    idx = np.flatnonzero(info["fold"] == 0)
    rows = [vote(), vote(channel=2), vote(channel=2, reviewer="b", label="REST")]
    data = review.apply(m, a, rows)
    assert data["y"][60, 0] == labels.ACTIVE and data["conflict"][60, 2]
    assert data["y"][60, 2] == data["y"][59, 0] == labels.UNCERTAIN
    assert data["manual"][60, 0] and not data["manual"][60, 1]
    bench = scoring.Bench(data, info, idx, reviewed=True)
    assert bench.report(np.full(len(idx), -1), 50, 1)["short"] == dict(hits=0, events=1, recall=0.0)
    q = np.zeros(len(idx))
    q[58:60] = 90
    result = bench.report(q, 50, 1)
    assert result["overall"]["hits"] == 1 and result["onset_uncertainty_ms"] == [40.0, 40.0]
    assert result["onset_ms"] == [-20.0, -20.0]
    data = review.apply(m, a, rows + [vote(label="REST")])
    assert data["y"][60, 0] == labels.REST
    assert len(models.training_pool(m, data, manual_only=True)[0]) == 0
    assert not np.any(info["fold"][models.training_pool(m, data)[0] // 3] == 0)


def test_blind_review_api_and_resume(tmp_path):
    m, a = snapshot(tmp_path / "lp_activity_v8/snapshots/job")
    lp.atomic_json(tmp_path / "lp_activity_v8/latest.json", dict(summarize(m, a), folder="job"))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    c = TestClient(app)
    assert "/muscle-activity/v8" in c.get("/muscle-activity").text
    assert "const OPEN_ACCESS = true" in c.get("/muscle-activity/v8").text
    assert c.get(API + "runs/reference/LP_ACTIVITY.h").content == (REF / "LP_ACTIVITY.h").read_bytes()
    assert c.get(API + "runs/reference/page.html").status_code == 404
    clip = c.get(API + "clip?reviewer=a").json()
    assert {"reason", "scores", "y", "z", "fold", "kind", "old"}.isdisjoint(clip)
    data = vote(
        queue=clip["queue"],
        revision=0,
        id=clip["id"],
        start=clip["start"],
        end=clip["end"],
        onset_min=clip["start"],
        offset_max=clip["end"],
    )
    assert c.post(API + "review", json=dict(data, label="ARTIFACT")).status_code == 422
    assert c.post(API + "review", json=data).json() == dict(revision=1)
    assert c.post(API + "review", json=data).status_code == 409
    assert c.get(API + "clip?reviewer=a").json()["index"] == 1
    assert c.get(API + "clip?reviewer=b").json()["own"] == []
    assert c.get(API + "clip?reviewer=a&index=0").json()["own"][0]["revision"] == 1
    assert c.get(API + "status").json()["snapshot"]["reviewed"] == 1
