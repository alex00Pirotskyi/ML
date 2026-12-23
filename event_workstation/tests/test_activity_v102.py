"""PSD Lite arithmetic, file split, matched V10.1 replay and firmware versioning."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp, lp_activity_web
from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import (
    compare,
    encoder,
    export,
    labels,
    pipeline,
    timing,
    train,
)
from event_workstation.activity_v9.versions import V101, V102
from event_workstation.tests.test_activity_v9 import build_snapshot

API = "/api/muscle-activity/v10.2/"


def stream(raw, counted=True):
    return encoder.encode(raw, np.arange(len(raw)) == 0, counted, lite=True)


def test_lite_features_follow_independent_block_extrema_and_ema():
    rng = np.random.default_rng(102)
    raw = rng.integers(550, 2000, size=(1200, 3, 5), dtype="u2")
    raw[:33] = 1024
    raw[45, 1, 1:] = 16384
    raw[46:461, 1, 1:] = 1024
    old, valid = encoder.encode(raw, np.arange(len(raw)) == 0, True)
    x, mask = stream(raw)
    assert x.shape == (1200, 3, 105)
    assert encoder.LITE_NAMES[:100] == encoder.NAMES
    assert encoder.PSD_LITE == (
        "psd_lite_rise10",
        "psd_lite_fall10",
        "psd_lite_range10",
        "psd_lite_dev3",
        "psd_lite_xm",
    )
    np.testing.assert_array_equal(mask, valid)
    np.testing.assert_array_equal(x[:, :, :100], old)
    assert not mask[:32].any() and mask[32:].all()
    # Recover the input from V10.1's four independent per-band dB columns.
    bands = old[:, :, 33:37].copy()
    bands[:32] = bands[32]
    db = ((bands[:, :, 0] + bands[:, :, 3]) + 2 * (bands[:, :, 1] + bands[:, :, 2])) / 6
    expected = np.empty_like(x[:, :, 100:])
    mean = db[0].copy()
    mad = np.zeros(3, dtype="f4")
    for i, sample in enumerate(db):
        window = db[max(0, i // 46 - 9) * 46 : i + 1]
        lo, hi = window.min(axis=0), window.max(axis=0)
        mean += (sample - mean) / 128
        xm = sample - mean
        mad += (np.abs(xm) - mad) / 128
        expected[i] = np.column_stack((sample - lo, hi - sample, hi - lo, 8 * mad, xm))
    np.testing.assert_allclose(x[32:, :, 100:], expected[32:], atol=1e-5, rtol=0)
    assert x[459, 1, 101] > 10 and x[460, 1, 101] == 0
    assert x[45, 1, 104] > 0 and x[46, 1, 104] < 0
    # A constant sustained high level ages out of the window without an artificial fall.
    held = raw.copy()
    held[100:] = 4096
    feats, _ = stream(held)
    assert feats[100, 0, 100] > 1
    assert (feats[600:, :, 100:103] == 0).all()


def test_lite_channel_freshness_reset_and_invalid_input():
    raw = np.random.default_rng(77).integers(700, 3800, size=(670, 3, 5), dtype="u2")
    x, v = stream(raw)
    twice = raw.repeat(2, axis=0)
    twice[1::2, 1, 1] += 1
    doubled, mask = stream(twice, False)
    for c in (0, 2):
        np.testing.assert_array_equal(doubled[:, c], x[:, c].repeat(2, axis=0))
        np.testing.assert_array_equal(mask[:, c], v[:, c].repeat(2))
    restarted, ready = stream(raw[301:])
    reset = np.isin(np.arange(len(raw)), [0, 301])
    result, validity = encoder.encode(raw, reset, True, lite=True)
    np.testing.assert_array_equal(result[301:], restarted)
    np.testing.assert_array_equal(validity[301:], ready)
    raw[300, 0, 1] = 65535
    invalid, live = stream(raw)
    assert not live[300:333, 0].any()
    np.testing.assert_array_equal(invalid[301:, 0], restarted[:, 0])
    np.testing.assert_array_equal(invalid[:, 1:], x[:, 1:])
    # Identical spectra still advance time when the device counter confirms freshness.
    frozen = np.repeat(raw[:1], 64, axis=0)
    assert stream(frozen, True)[1][-1].all()
    assert not stream(frozen, False)[1].any()


@pytest.mark.parametrize("no_auth", [False, True])
def test_new_page_keeps_older_jobs_and_exports_separate(tmp_path, monkeypatch, no_auth):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kwargs: calls.append(cmd))
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], no_auth, show_v2=False)
    with TestClient(app) as client:
        page = client.get("/muscle-activity/v10.2")
        assert page.status_code == 200 and "{{" not in page.text
        assert page.content == client.get("/muscle-activity/v102").content
        assert 'href="/muscle-activity/v10.2"' in client.get("/muscle-activity").text
        assert "Rebuild &amp; train V10.2" in page.text
        assert "105 PSD candidates" in page.text
        assert "Download V10.2 LP_ACTIVITY.h" in page.text
        assert "LP_ACTIVITY_BINARY_REVISION 3" in page.text
        assert "fetch('" + API + "'" in page.text
        assert client.get(API + "status").json()["default_trials"] == 400
        assert client.post(API + "jobs/train").status_code == 409
        assert client.post(API + "jobs/run", json={"trials": 0}).status_code == 422
        assert client.post(API + "jobs/run").status_code == 200
        assert calls[-1][-3:] == ["lite-run", "--trials", "400"]
        assert client.get(API + "runs/reference/fitted.pkl").status_code == 404
        assert (
            client.get("/api/muscle-activity/v10.1/runs/reference/LP_ACTIVITY.h").headers[
                "X-LP-Activity-Pipeline"
            ]
            == V101.schema
        )


def test_automatic_local_v101_comparison_and_feature_integrity(tmp_path, monkeypatch):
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
    calls = []

    def markers(m, test=False):
        calls.append(test)
        if test:
            version = V101 if len(calls) == 2 else V102
            assert next((tmp_path / version.runs).glob("*/selection.json")).is_file()
        return {
            i: [(1600.0, 3000.0, None)]
            for i, r in enumerate(m["records"])
            if not r["quiet"] and (r["fold"] == 0) == test
        }, {}

    monkeypatch.setattr(timing, "load_markers", markers)
    pipeline.execute(tmp_path, "timed-train", trials=1)
    pipeline.execute(tmp_path, "lite-train", trials=2)
    assert calls == [False, True, False, True]
    old = next((tmp_path / V101.runs).iterdir())
    folder = next((tmp_path / V102.runs).iterdir())
    report = lp.read_json(folder / "report.json")
    prior = lp.read_json(old / "report.json")
    assert report["schema"] == V102.schema and report["features"] == V102.features
    assert report["objective"] == V102.objective and report["trials"] == 2
    assert report["timing"]["reference"]["run"] == old.name
    assert report["timing"]["reference"]["version"] == "V10.1"
    assert report["timing"]["reference"]["groups"] == prior["timing"]["test"]["groups"]
    assert report["timing"]["comparison"]["fixed"] == prior["historical"]["fixed"]
    assert report["timing"]["persistence"]["groups"]["strong"]["n"] == 4
    assert report["sampling"] == prior["sampling"]
    assert report["timing"]["development"]["events"] == 16 and report["timing"]["test"]["events"] == 4
    assert report["candidates"] == 105 and report["parity"]["integer_mismatches"] == 0
    assert pipeline.comparison_key(folder, report) == compare.identity(old, prior)
    with pytest.raises(ValueError):
        pipeline.comparison_key(folder, dict(report, features="unknown"))
    path = export.validate(folder, binary=True, timed=True, lite=True)
    assert "LP_ACTIVITY_BINARY_REVISION 3" in path.read_text()
    with pytest.raises(ValueError):
        export.validate(folder, binary=True, timed=True)
    with pytest.raises(ValueError):
        export.validate(old, binary=True, timed=True, lite=True)
    model = lp.read_json(folder / "model.json")
    model["input_names"][0] = "wrong"
    lp.atomic_json(folder / "model.json", model)
    with pytest.raises(ValueError, match="feature map"):
        export.validate(folder, binary=True, timed=True, lite=True)


def test_sustained_replay_repeats_only_the_hold_and_respects_resets():
    from event_workstation.activity_v9 import persistence

    raw = np.full((145, 3, 5), 1024, dtype="u2")
    t = np.arange(len(raw)) * 20.0
    raw[65:120] = 4096
    reset = t == 0
    counted = np.ones(len(t), bool)
    pair = persistence.extend(raw, reset, counted, t, 65, 120)
    assert pair.shape == (2, 55, 3, 105)
    assert pair[0, 0, 0, 100] > 1.0
    assert pair[-1, -1, 0, 100] == 0
    expected, _ = stream(raw)
    np.testing.assert_array_equal(pair[0], expected[65:120])
    # Later release activity must not enter this table.
    raw[120:] = 65535
    np.testing.assert_array_equal(persistence.extend(raw, reset, counted, t, 65, 120), pair)
    reset[70] = True
    assert persistence.extend(raw, reset, counted, t, 65, 120) is None
    assert persistence.extend(raw, reset, counted, t, 15, 30) is None


def test_all_five_inputs_run_in_exported_firmware(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    rng = np.random.default_rng(2840)
    raw = rng.integers(480, 2900, size=(1800, 3, 5), dtype="u2")
    raw[650, 0] = 65535
    raw[1051:1100, 2] = raw[1050, 2]
    reset = np.isin(np.arange(len(raw)), [0, 830])
    counted = np.arange(len(raw)) < 830
    x, v = encoder.encode(raw, reset, counted, lite=True)
    inputs = list(range(100, 105))
    matrix = x[:, :, 100:].reshape(-1, 5)
    keep = v.ravel().astype(bool)
    y = (matrix[keep] > np.median(matrix[keep], axis=0)).sum(axis=1) >= 3
    config = dict(n_estimators=30, num_leaves=15, min_child_samples=10)
    model = train.common._fit(matrix[keep], y.astype(int), np.ones(len(y)), 1, config, binary=True)
    assert (model.booster_.feature_importance() > 0).all()
    export.write_header(tmp_path, model, inputs, binary=True, timed=True, lite=True)
    _, check = export.verify(
        tmp_path,
        model,
        inputs,
        dict(raw=raw),
        dict(reset=reset, counted=counted),
        np.arange(len(raw)),
        matrix,
        v,
        binary=True,
    )
    assert check["integer_mismatches"] == 0
    assert all(check[k] for k in ("permutation", "reset", "isolation", "duplicates"))
    if check["arm"]["verified"]:
        assert check["arm"]["linked_bytes"] <= train.MAX_BYTES


def test_v102_bundled_trial_log_and_c_replay(tmp_path):
    ref = V102.reference
    old = lp.read_json(V101.reference / "report.json")
    new = lp.read_json(ref / "report.json")
    assert pipeline.comparison_key(ref, new) == compare.identity(V101.reference, old)
    assert new["sampling"] == old["sampling"]
    assert new["candidates"] == 105
    assert new["parity"]["frames"] == old["parity"]["frames"]
    assert new["parity"]["integer_mismatches"] == 0
    assert new["parity"]["arm"]["verified"]
    assert 0 < new["parity"]["arm"]["linked_bytes"] <= 20480
    assert new["baseline"]["params"] == old["chosen"]["params"] == new["lite"]["first"]["params"]
    assert new["baseline"]["timing"]["groups"] == old["timing"]["development"]["groups"]
    assert new["timing"]["reference"]["header_sha256"] == old["parity"]["header_sha256"]
    assert new["timing"]["reference"]["run"] == "reference"
    assert new["timing"]["reference"]["version"] == "V10.1"
    assert new["timing"]["comparison"]["fixed"] == old["historical"]["fixed"]
    for hz in ("150", "50", "46"):
        a = old["timing"] if hz == "150" else old["timing"]["other_rates"][hz]
        b = new["timing"] if hz == "150" else new["timing"]["other_rates"][hz]
        assert b["reference"]["groups"] == a["test"]["groups"]
        assert b["test"]["events"] == a["test"]["events"]
        for k, g in b["test"]["groups"].items():
            assert sum(b["paired_files"][k].values()) == g["files"]
            assert g["n"] == a["test"]["groups"][k]["n"]
    assert new["timing"]["persistence"]["simulated"]
    assert new["timing"]["persistence"]["events"] > 0
    assert new["timing"]["development"]["score"] == pytest.approx(new["chosen"]["timing"]["score"])
    rfe = lp.read_json(ref / "rfe_report.json")
    assert tuple(rfe["feature_names"]) == encoder.LITE_NAMES
    assert set(rfe["by_validation_fold"]) == {"1", "2", "3", "4"}
    selected = [encoder.LITE_NAMES[i] for i in rfe["selected"] if i >= 100]
    assert new["lite"]["selected"] == selected
    from lightgbm import Booster
    model = Booster(model_file=str(ref/"model.txt"))
    splits = dict(zip(new["inputs"], model.feature_importance("split")))
    for i, name in enumerate(encoder.PSD_LITE, start=100):
        width = str(new["chosen"]["params"]["width"])
        assert new["lite"]["folds"][name] == [int(k) for k,v in rfe["by_validation_fold"].items()
                                                if i in v[width]]
        assert new["lite"]["splits"][name] == splits.get(name, 0)
    assert new["lite"]["candidates"] == list(encoder.PSD_LITE)
    assert [encoder.LITE_NAMES[i] for i in rfe["selected"]] == new["inputs"]
    trials = lp.read_json(ref / "trials.json")["completed"]
    assert new["completed"] == len(trials) == new["trials"] == 400
    assert new["chosen"] == min(trials, key=lambda r: r["loss"])
    assert new["lite"]["first"] == next(r for r in trials if r["number"] == 1)
    for trial in trials:
        assert trial["loss"] == pytest.approx(
            timing.objective(
                trial["rmse"],
                trial["pooled_utility"],
                trial["orientation"],
                trial["timing"],
                new["baseline"]["timing"],
            )
        )
    app = FastAPI()
    lp_activity_web.register(app, tmp_path, [], True, show_v2=False)
    with TestClient(app) as client:
        response = client.get(API + "runs/reference/LP_ACTIVITY.h")
        assert response.headers["X-LP-Activity-Pipeline"] == V102.schema
        assert response.content == export.validate(ref, binary=True, timed=True, lite=True).read_bytes()
        assert b"lp_activity_v10_update" in response.content
        assert b"lp_activity_predict_probabilities" in response.content
        assert b"core->emg_psd" in response.content
        assert all(
            t not in response.content.lower()
            for t in [b"->cload_lite", b"->wl", b"fit_check", b"pointerstate", b"tap_prob"]
        )
