"""End-to-end checks for the V11 regression, file-only selection and embedded export."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_workstation import lp_activity as lp
from event_workstation import lp_activity_web
from event_workstation.activity_v8 import web
from event_workstation.activity_v9 import (
    effort,
    labels,
    level,
    pipeline,
    regression,
    timing,
    versions,
)
from event_workstation.tests.test_activity_v9 import build_snapshot

API = "/api/muscle-activity/v11/"


def workstation(directory, no_auth=True):
    app = FastAPI()
    lp_activity_web.register(app, directory, [], no_auth, show_v2=False)
    return TestClient(app)


@pytest.mark.parametrize("spec", [versions.V11, versions.V111, versions.V12])
def test_v11_training_replay_and_integrity(tmp_path, monkeypatch, spec):
    api = f"/api/muscle-activity/{spec.view}/"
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
        selections = list((state / spec.runs).glob("*/selection.json"))
        assert bool(selections) == test
        seen.append(test)
        return {
            i: [(1600.0, 3000.0, None)]
            for i, r in enumerate(m["records"])
            if not r["quiet"] and (r["fold"] == 0) == test
        }, {}

    monkeypatch.setattr(timing, "load_markers", markers)
    pipeline.execute(state, spec.prefix + "train", trials=2)
    assert seen == [False, True]
    folder = next((state / spec.runs).iterdir())
    report = lp.read_json(folder / "report.json")
    frozen = lp.read_json(folder / "manifest.json")
    assert len(frozen["records"]) == len(manifest["records"])
    assert frozen["id"] == report["snapshot"]
    assert lp.read_json(folder / "reviews.json") == []
    assert report["files"] == 5 and report["trials"] == 2
    assert report["parity"]["integer_mismatches"] == 0
    assert report["parity"]["isolation"] and report["parity"]["duplicates"]
    assert report["sampling"]["quiet_files"] == 4
    assert report["sampling"]["files"] <= 20
    assert report["parity"]["arm"].get("linked_bytes", 0) <= 20480
    log = lp.read_json(folder / "trials.json")
    assert report["chosen"] == min(log["completed"], key=lambda r: r["loss"])
    if spec in (versions.V111, versions.V12):
        if spec is versions.V12:
            assert set(report["models"]) == {"v11", "v11.1", "v12"}
            assert len(report["models"]["v12"]["bent_wrist"]) == 9
            assert log["completed"][0]["params"]["refine"] is False
            assert log["completed"][1]["params"]["refine"] is True
            assert all("stability" in model["timing"] for model in report["models"].values())
            with pytest.raises(ValueError):
                regression.validate(folder, versions.V111)
        else:
            assert set(report["models"]) == {"v10.2", "v11", "v11.1"}
        assert "effort_counts" in report["sampling"]
        with pytest.raises(ValueError):
            regression.validate(folder, versions.V11)
        for result in report["models"].values():
            assert sum(result["relaxed"]["fractions"]) == pytest.approx(1)
            for zone in result["timing"]["zones"].values():
                assert sum(zone["fractions"]) == pytest.approx(1)
    else:
        assert set(report["models"]) == {"v9", "v10.2", "v11"}
    for r in report["models"].values():
        assert r["exposure"]["quiet"]["files"] == 1 and r["timing"]["events"] == 4
        assert r["other_rates"]["46"]["events"] == 4
    with workstation(tmp_path) as client:
        runs = client.get(api + "status").json()["runs"]
        assert runs[0] == folder.name and runs[1:] in ([], ["reference"])
        route = api + "runs/" + folder.name + "/"
        assert client.get(route + "model.jl").status_code == 404
        assert client.get(route + "LP_ACTIVITY.h").status_code == 200
        header = regression.validate(folder, spec)
        header.write_bytes(header.read_bytes() + b"// changed")
        assert client.get(route + "LP_ACTIVITY.h").status_code == 409


def test_v11_off_threshold_only_preserves_an_existing_level_and_resets():
    p = {k: (a + b) / 2 for k, (a, b) in level.RANGES.items()}
    n = 80
    raw = np.zeros((n, 3, 5), dtype="u2")
    counted = np.ones(n, bool)
    reset = np.zeros(n, bool)
    reset[[0, 42]] = True
    values = np.zeros((n, 3), "f4")
    values[1:30, 0] = 0.94
    values[30:60, 0] = 0.28
    values[1:, 1] = 0.28
    values[1:30, 2] = 0.94
    change = np.zeros_like(values)
    change[30, 2] = -10.0
    v = np.broadcast_to(~reset[:, None], values.shape)
    stream = level.Stream(raw, reset, counted, v, change, np.zeros_like(change))
    pred = stream.apply(values, p)
    assert (pred[reset] == -1).all()
    assert (pred[~reset, 1] == 0).all()
    assert pred[35, 0] > 0 and pred[35, 2] == 0
    assert (pred[43:] == 0).all()
    repeated = lambda a: a.repeat(2, axis=0)
    twice = level.Stream(
        repeated(raw),
        np.column_stack((reset, np.zeros(n, bool))).ravel(),
        np.column_stack((counted, np.zeros(n, bool))).ravel(),
        repeated(v),
        repeated(change),
        repeated(np.zeros_like(change)),
    )
    np.testing.assert_array_equal(twice.apply(repeated(values), p), repeated(pred))


@pytest.mark.parametrize("no_auth", [True, False])
def test_v11_separate_worker(tmp_path, monkeypatch, no_auth):
    calls = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    with workstation(tmp_path, no_auth) as client:
        assert 'href="/muscle-activity/v11"' in client.get("/muscle-activity").text
        html = client.get("/muscle-activity/v11").text
        assert "{{" not in html and "Train V11 from snapshot" in html and 'value="400"' in html
        assert client.post(API + "jobs/train").status_code == 409
        assert client.post(API + "jobs/run", json={"trials": 0}).status_code == 422
        assert client.post(API + "jobs/run").status_code == 200
        assert calls[-1][-3:] == ["v11-run", "--trials", "400"]


def test_quiet_negatives_exclude_reserved_files_and_manual_uncertainty():
    # Same wearer in every fold. Verify that protocol labels cannot override a review.
    records = []
    for f in (0, 1, 2, 3, 4):
        records.append(
            dict(
                user="same",
                offset=f * 5,
                frames=5,
                fold=f,
                stress=False,
                kind="CONNECTED",
                sha=f"{f:016x}",
                quiet=True,
            )
        )
    records.append(
        dict(offset=25, frames=5, fold=2, stress=True, kind="DISCONNECTED", sha="12", quiet=True)
    )
    n = 30
    f = np.repeat([r["fold"] for r in records], 5)
    meta = dict(file=np.arange(n) // 5, fold=f, quiet=np.ones(n, bool), stress=np.arange(n) >= 25)
    a = dict(
        t=np.tile(np.arange(5) * 20 + 1000, 6),
        gap=np.zeros(n, bool),
        rise=np.zeros((n, 3), "f4"),
        z=np.zeros((n, 3), "f4"),
        y=np.full((n, 3), labels.UNCERTAIN),
        manual=np.zeros((n, 3), bool),
    )
    a["manual"][6] = True
    a["y"][6, 0] = labels.ACTIVE
    a["z"][7] = 6
    a["rise"][8] = 7
    valid = np.ones((n, 3), bool)
    valid[5] = False
    plan = dict(target=np.full(n * 3, -1, "f4"), release=np.zeros(n * 3, bool))
    plan["target"][18] = 1
    rows, targets, audit = regression.training_rows(dict(records=records), a, meta, valid, plan)
    assert audit["quiet_files"] == 3
    assert min(rows) == 18 and targets[0] == 1
    assert not np.any((rows >= 19) & (rows < 30)) and max(rows) < 25 * 3
    assert (targets[1:] == 0).all() and (plan["target"] == 0).sum() == 0
    assert (a["y"] == labels.UNCERTAIN).sum() == n * 3 - 1


def test_calibration_protects_quiet_time_and_hold_survival():
    import copy

    row = dict(timely=0.65, survival=0.86, coverage=0.92)
    base = dict(
        exposure=dict(quiet=dict(high=0.04, zero=0.92), between=dict(high=0.08)),
        groups={k: row.copy() for k in ("strong", "mid", "soft", "drag", "swipe")},
    )
    better = copy.deepcopy(base)
    better["exposure"]["quiet"]["zero"] = 0.94
    assert regression.eligible(better, base)
    bad = copy.deepcopy(better)
    bad["groups"]["mid"]["survival"] -= 0.02
    assert not regression.eligible(bad, base)
    capped = copy.deepcopy(better)
    capped["params"] = dict(tracking=0.4)
    capped["groups"]["mid"]["coverage"] -= 0.025
    assert not regression.eligible(capped, base)
    capped["exposure"]["between"]["high"] -= 0.02
    assert regression.eligible(capped, base)
    capped["groups"]["mid"]["survival"] -= 0.01
    assert not regression.eligible(capped, base)
    better["exposure"]["quiet"]["high"] = 0.05
    assert not regression.eligible(better, base)


def test_v11_falling_evidence_can_only_reduce_output():
    raw = np.zeros((80, 3, 5), dtype="u2")
    reset = np.arange(80) == 0
    valid = np.tile(~reset[:, None], (1, 3))
    change = np.zeros((80, 3), "f4")
    change[23:40, 0] = -2
    stream = level.Stream(raw, reset, np.ones_like(reset), valid, change, np.zeros_like(change))
    values = np.full((80, 3), 0.9, "f4")
    values[23:40] = 0.28
    values[50:] = 0
    p = dict(
        attack=0.35, release=0.08, fast=0.55, fall=4.0, on=0.65, off_ratio=0.3, offset_ratio=0.4, gain=1.3
    )
    ref = stream.apply(values, p)
    out = stream.apply(values, dict(p, tracking=0.5, trend=0.05, linear=0.18, curve=8.0))
    assert np.all(out <= ref)
    assert out[22, 0] == ref[22, 0] > 0.9
    assert out[30, 0] < out[30, 1] < ref[30, 1]
    assert np.array_equal(out[:, 1], out[:, 2])
    assert (out[-1] == 0).all()


def test_v11_local_rise_only_needed_to_enter_activity():
    raw = np.zeros((80, 3, 5), dtype="u2")
    reset = np.arange(80) == 0
    valid = np.tile(~reset[:, None], (1, 3))
    values = np.full((80, 3), 0.8, "f4")
    values[36:60] = 0.0
    rise = np.zeros_like(values)
    rise[10:22, 1] = 8.0
    rise[10, 2] = 8.0
    stream = level.Stream(raw, reset, np.ones_like(reset), valid, np.zeros_like(values), rise)
    p = {k: (lo + hi) * 0.5 for k, (lo, hi) in level.RANGES.items()}
    out = stream.apply(values, dict(p, rise_rate=0.25, rise_db=5.0))
    assert (out[1:, [0, 2]] == 0).all()
    assert (out[1:12, 1] == 0).all()
    assert (out[15:36, 1] > 0).all()
    assert (out[60:] == 0).all()


def test_duration_checks_separate_one_active_electrode_from_early_release():
    # Two channels can be quiet throughout a perfectly continuous one-electrode signal.
    t = np.arange(0, 3000, 20.0)
    events = timing.Replay([(0, "mid", "vertical", 0.0, 2000.0, 14, 125)], t, {})
    q = np.zeros((len(events.frames), 3), "i2")
    q[:, 0] = 65
    result = regression.duration_checks(events, q)["groups"]["mid"]
    assert result["coverage"] == 1 and result["gaps_100ms"] == 0 and result["early"] == 1
    q[(t[events.frames] >= 800) & (t[events.frames] < 940), 0] = 0
    assert regression.duration_checks(events, q)["groups"]["mid"]["gaps_100ms"] == 1


@pytest.mark.parametrize("spec", [versions.V11, versions.V111, versions.V12])
def test_v11_reference_scores_and_folds(tmp_path, spec):
    from event_workstation.activity_v9 import data, encoder, export, train

    stable = spec is versions.V12
    graded = spec is versions.V111
    api = f"/api/muscle-activity/{spec.view}/"
    root = spec.reference
    header = export.validate(root, timed=True, lite=True, graded=graded, stable=stable).read_bytes()
    assert b"lp_activity_predict_probabilities(" in header and b"lp_activity_v11_update(" in header
    assert b"Task: REGRESSOR" in header
    assert b"fit_check" not in header.lower() and b"lp_activity_get_zero_candidate" not in header
    r = lp.read_json(root / "report.json")
    original = lp.read_json(root / "trials.json")["completed"]
    assert r["trials"] == len(original) == 400
    assert r["chosen"] == min(original, key=lambda x: x["loss"])
    for row in original:
        score = regression.score(**{k: row[k] for k in ("exposure", "groups", "worst", "poses", "mae")})
        if graded or stable:
            score = effort.objective(score, row["exposure"], row["groups"], row["zones"])
        if stable:
            from event_workstation.activity_v9 import stability
            score = stability.loss(score, row["stability"], row["zones"], row["relaxed"])
            assert row["penalty"] == pytest.approx(stability.penalty(row, original[0]))
            score += row["penalty"]
        assert row["loss"] == pytest.approx(score)
    assert r["calibration"]["loss"] <= r["chosen"]["loss"] + 1e-7
    original, final = r["chosen"], r["calibration"]
    if graded or stable:
        if graded:
            assert original["groups"] == final["groups"] and original["exposure"] == final["exposure"]
        if stable:
            assert b"lp_activity_v12_update(" in header
            assert r["parity"]["arm"]["verified"]
            assert final["penalty"] <= original["penalty"]
            assert final["groups"] == original["groups"] and final["exposure"] == original["exposure"]
            assert all(final["decisions"][k] == 0 for k in ("active", "release", "exact_zero"))
            assert 0 < r["models"]["v11.1"]["changes_in_v12"]["valid"] <= r["frames"] * 3
            assert final["exposure"]["quiet"]["zero"] >= original["exposure"]["quiet"]["zero"]
        for result in r["models"].values():
            quiet = result["exposure"]["quiet"]
            assert result["relaxed"]["fractions"][0] == pytest.approx(1 - quiet["high"])
            for replay in [result["timing"], *result["other_rates"].values()]:
                for k, zone in replay["zones"].items():
                    assert 0 <= zone["median"] <= 100
                    assert sum(zone["fractions"]) == pytest.approx(1)
                    assert 1 - zone["fractions"][0] == pytest.approx(replay["groups"][k]["coverage"])
    else:
        assert regression.eligible(final, original)
    assert 0 < r["parity"]["arm"]["linked_bytes"] <= train.MAX_BYTES
    assert r["parity"]["integer_mismatches"] == 0 and r["parity"]["isolation"]
    rfe = lp.read_json(root / "rfe_report.json")
    assert tuple(rfe["feature_names"]) == encoder.LITE_NAMES
    assert set(rfe["by_validation_fold"]) == {"1", "2", "3", "4"}
    assert rfe["selected"] == r["inputs"]
    if stable:
        assert set(rfe["recipes"]) == {"original", "refined"}
        key = "refined" if original["params"]["refine"] else "original"
        assert rfe["recipes"][key]["sampling"] == r["sampling"]
        assert rfe["recipes"][key]["by_validation_fold"] == rfe["by_validation_fold"]
    manifest = lp.read_json(root / "manifest.json")
    assert r["snapshot"] == manifest["id"]
    files = [dict(zip(manifest["columns"], rec)) for rec in manifest["records"]]
    assert len({f["sha"] for f in files}) == len(files)
    assert all(data.file_fold(f["sha"]) == f["fold"] for f in files)
    held = [f for f in files if f["fold"] == 0 and not f["stress"]]
    assert len(held) == r["files"] and sum(f["frames"] for f in held) == r["frames"]
    assert len({v["timing"]["events"] for v in r["models"].values()}) == 1
    with workstation(tmp_path) as client:
        assert client.get(api + "status").json()["runs"] == ["reference"]
        response = client.get(api + "runs/reference/LP_ACTIVITY.h")
        assert response.headers["X-LP-Activity-Pipeline"] == spec.schema and response.content == header
