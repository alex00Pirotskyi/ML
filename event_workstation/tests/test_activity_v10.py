"""Paired training and device-score regression tests."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.special import expit

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import (
    BINARY_RUNS, BINARY_SCHEMA, BINARY_TARGET, MODEL_SCHEMA, ROOT, RUNS, SCHEMA,
    compare, encoder, export, labels, oracle, pipeline, train,
)
from event_workstation.tests.test_activity_v9 import build_snapshot

BASE = "/api/muscle-activity/"
REG = ROOT / "reference"
BIN = ROOT / "binary_reference"


def test_binary_preserves_eligible_cells_and_logistic_link():
    truth = np.array([-1.0, 0, .002, .15, .58, 1], "f4")
    np.testing.assert_array_equal(train.binary_targets(truth), [-1, 0, 1, 1, 1, 1])
    margin = np.linspace(-80, 80, 100001, dtype="f4")
    scores = oracle.probability(margin)
    np.testing.assert_allclose(scores, expit(margin), atol=1e-6, rtol=0)
    assert scores.dtype == np.float32 and scores[len(scores) // 2] == .5


@pytest.mark.parametrize("no_auth", [True, False])
def test_separate_pages_and_paired_job(tmp_path, monkeypatch, no_auth):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], no_auth, show_v2=False)
    with TestClient(app) as client:
        for name, action in (("v9", "run"), ("v10", "binary-run"), ("compare", "pair-run")):
            page = client.get("/muscle-activity/" + name)
            api = BASE + name + "/"
            assert page.status_code == 200 and "{{" not in page.text
            assert 'value="400"' in page.text and 'href="/muscle-activity/compare"' in page.text
            if name == "v10":
                assert "Download V10 LP_ACTIVITY.h" in page.text and "LightGBM binary" in page.text
                assert "LP_ACTIVITY_BINARY_REVISION 1" in page.text
                assert "Download V9.5 LP_ACTIVITY.h" not in page.text
            assert client.get(api + "status").json()["default_trials"] == 400
            assert client.post(api + "jobs/train").status_code == 409
            assert client.post(api + "jobs/run", json={"trials": 0}).status_code == 422
            assert client.post(api + "jobs/run").status_code == 200
            assert calls[-1][-3:] == [action, "--trials", "400"]
            assert client.post(api + "jobs/run", json={"trials": 5}).status_code == 200
            assert calls[-1][-3:] == [action, "--trials", "5"]
        assert client.post(BASE + "compare/jobs/label").status_code == 404
        header = client.get(BASE + "v10/runs/reference/LP_ACTIVITY.h")
        assert header.headers["X-LP-Activity-Pipeline"] == BINARY_SCHEMA
        assert header.content == export.validate(BIN, binary=True).read_bytes()
        assert client.get(BASE + "v10/runs/reference/fitted.pkl").status_code == 404
        response = client.get(BASE + "compare?regression=reference&binary=reference")
        assert response.status_code == 200
        assert [r["run"] for r in response.json()["models"]] == ["reference", "reference"]
        assert client.get(BASE + "compare?regression=bad&binary=reference").status_code == 404


def test_reference_models_use_same_examples_and_frozen_cutoffs():
    with pytest.raises(ValueError):
        export.validate(BIN)
    with pytest.raises(ValueError):
        export.validate(REG, binary=True)
    pair = compare.pair(REG, BIN)
    assert [r["model"] for r in pair["models"]] == ["regression", "binary"]
    assert all(r["completed"] == 40 for r in pair["models"])
    for folder in (BIN, REG):
        report = lp.read_json(folder / "report.json")
        frozen = lp.read_json(folder / "selection.json")["coverage_points"]
        assert report["parity"]["integer_mismatches"] == 0
        assert 0 < report["parity"]["arm"]["linked_bytes"] <= 20480
        for target, point in report["matched"].items():
            t = point["threshold"]
            assert t == frozen[target]["threshold"]
            assert min(point["development"].values()) >= int(target) / 100
            for k in ("mid", "strong", "soft"):
                assert point["coverage"][k] == report["historical"]["fixed"]["coverage"][k][t]
            assert point["motion_rest_high"] == report["historical"]["fixed"]["motion_rest_high"][t]
    text = (BIN / "LP_ACTIVITY.h").read_text()
    for item in ("lp_activity_v10_update", "BINARY_CLASSIFIER", "lp_activity_predict_probabilities"):
        assert item in text
    assert "fit_check" not in text.lower() and "LP_ACTIVITY_REGRESSION_REVISION" not in text
    assert "objective=binary" in (BIN / "model.txt").read_text()


def test_coverage_floor_uses_both_strengths(monkeypatch):
    class Bench:
        frame_file = None

    curves = dict(mid=[.99] * 71 + [.7] * 30, strong=[.90] * 25 + [.84] * 76)
    monkeypatch.setattr(compare.evaluate, "fixed_cutoffs", lambda *args: dict(coverage=curves))
    points = compare.freeze(Bench(), None)
    assert points["85"]["threshold"] == 24
    assert points["80"]["threshold"] == 70
    assert "95" not in points
    del curves["mid"]
    assert compare.freeze(Bench(), None) == {}


def test_paired_training_then_reject_different_files_or_reviews(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    root = tmp_path / "snapshots" / "demo"
    build_snapshot(root)
    summary = pipeline.summarize(*labels.load(root))
    lp.atomic_json(tmp_path / "latest.json", dict(summary, folder="demo", schema=SCHEMA))
    calls = []
    original = encoder.encode

    def encode(raw, *args):
        calls.append(len(raw))
        return original(raw, *args)

    monkeypatch.setattr(encoder, "encode", encode)
    pipeline.execute(tmp_path, "pair-train", trials=1)
    assert calls.count(summary["frames"]) == 1
    reg = next((tmp_path / RUNS).iterdir())
    binary = tmp_path / BINARY_RUNS / reg.name
    assert lp.read_json(tmp_path / "job.json")["status"] == "done"
    assert lp.read_json(reg / "report.json")["schema"] == MODEL_SCHEMA
    report = lp.read_json(binary / "report.json")
    assert report["schema"] == BINARY_SCHEMA and report["target"] == BINARY_TARGET
    assert report["classification"]["brier"] == pytest.approx(report["classification"]["rmse"] ** 2)
    assert report["parity"]["integer_mismatches"] == 0
    assert set(lp.read_json(binary / "rfe_report.json")["by_validation_fold"]) == {"1","2","3","4"}
    assert export.validate(binary, binary=True)
    assert compare.pair(reg, binary)["models"][1]["test_files"] == 5
    assert (reg / "manifest.json").read_bytes() == (binary / "manifest.json").read_bytes()
    path = binary / "manifest.json"
    manifest = lp.read_json(path)
    manifest["review_sha256"] = "changed"
    lp.atomic_json(path, manifest)
    with pytest.raises(ValueError, match="reviews"):
        compare.pair(reg, binary)
    manifest["records"][0][1] = 4
    lp.atomic_json(path, manifest)
    with pytest.raises(ValueError, match="manifest"):
        compare.pair(reg, binary)
