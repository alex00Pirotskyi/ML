"""Regression checks for the channel-shared activity training path."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from event_workstation import activity_labels as labels, activity_training as trainer
from event_workstation import lp_activity as activity, lp_activity_web as web
from event_workstation import simple_web, engine


def test_target_has_a_soft_shoulder_and_is_relative_to_each_electrode():
    # PSD gains in dB differ per electrode. All should give the same relative level.
    rise = np.repeat([0., 0., 4.875, 6.25, 9., 16., 28., 32.], 100)
    db = np.array([-18., -8., 1.]) + rise[:, None]
    y, w, floors = labels.intensity_targets(db, np.ones_like(db, bool), np.arange(len(db))*20.)
    assert (y[:50] == -1).all() and (w[:50] == 0).all()
    np.testing.assert_allclose(floors, [-18., -8., 1.])
    for c in range(3):
        np.testing.assert_allclose(y[150::100, c], [0., .075, .15, .25, .6, 1., 1.], atol=1e-6)


def test_quality_mask_is_channel_local_and_excludes_uncertain_neighbors():
    a = np.full((610, 3), -10.)
    valid = np.ones_like(a, bool)
    valid[:, 0] = False
    valid[300:, 1] = False
    a[300:, 1] = 9.5
    a[270, 1:] = -9.5
    a[250, 2] = np.nan
    y, w, floors = labels.intensity_targets(a, valid, np.arange(len(a))*20.)
    assert floors == [None, -10., -10.]
    assert (y[:, 0] == -1).all() and (w[:, 0] == 0).all()
    assert (y[50:300, 1] == 0).all() and (y[300:, 1] == -1).all()
    assert w[250, 2] == 0 and w[251, 2] > 0 and y[251, 2] == 0


def test_fold_aliases_and_channel_specific_inputs():
    assert labels.participant("Ohad.right_run") == labels.participant("Ohad_LeftHand_recording")
    groups = list(labels.contact_spec()["person_group_fold"])
    rows = activity.assign_subject_folds([dict(user=g) for g in groups])
    assert all(r["fold"] == labels.contact_spec()["person_group_fold"][r["user"]] for r in rows)
    raw = [f"p_core->activity_psd[CH{ch}][0]" for ch in (1, 2, 3)]
    legacy = [f"p_core->{field}[CH{ch}]" for ch in (1, 2, 3)
              for field in ("wl", "wl_head", "wl_tail", "cload_lite.rise10")]
    with pytest.raises(ValueError, match="PSD"):
        trainer.candidates(legacy)
    cols = raw + legacy + ["PointerState", "class_id", "p_core->invented[CH1]", "p_core->emg_psd[0][CH1][1]"]
    names = trainer.candidates(cols)
    assert names == [raw[0]]
    x = np.arange(len(cols)*2, dtype=np.float32).reshape(2, -1)
    m = trainer.channel_matrix(x, cols, names, np.array([0, 1, 1]), np.array([2, 0, 1]))
    np.testing.assert_array_equal(m.ravel(), [2, len(cols), len(cols)+1])


def test_group_metrics_do_not_count_rest_in_soft_recall():
    y = np.array([.02, .12, .15, .35, .4, .7])
    pred = np.array([.04, .17, .14, .15, .22, .8])
    m = trainer.slices(y, pred, np.ones_like(y), np.array(["SOFT_LONG_PRESS"]*3+["TAP"]*3))
    assert m["soft_active"]["samples"] == 1 and m["soft_active"]["above_threshold"] == 0.
    assert m["weak"]["above_threshold"] == .5 and m["rest"]["above_threshold"] == 0.
    assert m["strong"]["samples"] == 1 and m["connected"] is None


def _fixture(state):
    run = activity.run_id()
    folder = state / "labels" / run
    folder.mkdir(parents=True)
    cols = [f"p_core->activity_psd[CH{i}][0]" for i in (1, 2, 3)]
    rng = np.random.default_rng(1)
    records = []
    for fold in range(5):
        sha = f"{fold:064x}"
        records.append(dict(sha=sha, fold=fold, user=f"g{fold}", kind="SOFT_LONG_PRESS"))
        x = rng.integers(0, 900, (300, 3)).astype(np.float32)
        y = np.clip(x / 750 - .12, 0, 1)
        y[:, fold % 3] = -1
        np.savez(folder / (sha+".npz"), x=x, cols=cols, y=y, w=(y >= 0).astype(np.float32))
    activity.atomic_json(state / "latest_labels.json",
                         dict(version=activity.LABEL_VERSION, pipeline=activity.PIPELINE, run=run,
                              teacher_version=labels.VERSION, recordings=records))


def test_train_on_partial_only_and_download_verified_header(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_ACTIVITY_THREADS", "1")
    jobs = web.LPActivityJobs(tmp_path)
    _fixture(jobs.path)
    report = activity.train(jobs.path, trials=1)
    assert report["training_rows"] == 4*300*2
    assert report["complete_development_rows"] == 0
    assert report["heldout_participants"] == 1
    assert report["holdout"]["rmse"] < report["constant_baseline"]["rmse"]
    assert report["model_bytes"] < activity.MAX_BYTES == 20480
    assert report["c_parity"]["status"] == "passed"
    assert jobs.status()["model"]["run"] == report["run"]
    assert len(jobs.status()["labels"]["development_recordings"]) == 4
    path = jobs.artifact(report["run"], "LP_ACTIVITY.h")
    assert path == Path(report["folder"]) / "LP_ACTIVITY.h"
    old = dict(report, export=dict(report["export"], runtime_version=5))
    activity.atomic_json(path.parent / "report.json", old)
    activity.atomic_json(jobs.path / "latest_model.json", old)
    assert jobs.status()["model"] is None and "export V6" in jobs.status()["notice"]
    with pytest.raises(ValueError, match="export V6"):
        jobs.artifact(old["run"], "LP_ACTIVITY.h")
    activity.atomic_json(path.parent / "report.json", report)
    activity.atomic_json(jobs.path / "latest_model.json", report)
    path.write_text(path.read_text() + "\n// modified after validation")
    with pytest.raises(ValueError, match="invalid"):
        jobs.artifact(report["run"], "LP_ACTIVITY.h")
    assert jobs.status()["model"] is None


def test_run_route_and_legacy_cache(tmp_path, monkeypatch):
    st = engine.State(tmp_path)
    jobs = web.LPActivityJobs(st.path)
    activity.atomic_json(jobs.path / "latest_labels.json", {"version": 1, "pipeline": "lp-activity-v1"})
    with TestClient(simple_web.create_app(st, "secret")) as c:
        url = "/api/muscle-activity/"
        auth = {"Authorization": "Bearer secret"}
        assert c.post(url+"run", json={}).status_code == 401
        assert c.get(url+"status", headers=auth).json()["labels"] is None
        assert c.post(url+"train", headers=auth, json={}).status_code == 409
        assert c.post(url+"run", headers=auth, json={"trials": 1.1}).status_code == 422
        monkeypatch.setattr(web.LPActivityJobs, "start", lambda self, action, trials: [action, trials])
        assert c.post(url+"run", headers=auth, json={"trials": 3}).json() == ["run", 3]


def test_replay_deduplicates_before_selecting_the_fold(tmp_path, monkeypatch):
    from event_workstation import activity_replay as replay
    import gzip
    header = tmp_path / "model.h"
    header.write_text("fixture")
    monkeypatch.setattr(replay, "compile_replay", lambda *args: None)
    folder = tmp_path / "SOFT_LONG_PRESS"
    folder.mkdir()
    for name in ("kirilleft", "s"):
        (folder / (name+"_copy.csv.gz")).write_bytes(gzip.compress(b"development data"))
    result = replay.evaluate(header, tmp_path)
    assert result["groups"]["SOFT_LONG_PRESS"]["recordings"] == 0


def test_replay_rejects_spikes_or_alternating_channels():
    from event_workstation.activity_replay import response
    t = np.array([0, 20, 40, 60, 160])
    p = np.array([[.25, 0., 0.], [0., .8, 0.], [.2, 0., 0.], [0., .5, 0.], [0., .25, 0.]])
    assert response(t, p, 0) is False
    p[2, 1] = .16
    assert response(t, p, 0) is True
    assert response(t, p, 170) is None


def test_temporal_targets_require_same_recording_electrode_and_contiguous_frames():
    t = np.arange(10) * 40.
    y = np.full((10, 3), .3)
    y[5:] = 0.
    w = np.ones_like(y)
    w[3, 1] = 0
    records = np.zeros(10, int)
    kinds = np.array(["MID_LONG_PRESS", "STRONG_LONG_PRESS"])
    held, returned = trainer.phase_masks(y, w, records, t, kinds)
    assert held[4].tolist() == [True, False, True] and held.sum() == 2
    assert returned.sum() == 15 and not returned[:5].any()
    # The earliest link in the window is missing.
    gap = t.copy()
    gap[1:] += 50
    assert not trainer.phase_masks(y, w, records, gap, kinds)[0].any()
    gap = t.copy()
    gap[5:] += 50
    assert not trainer.phase_masks(y, w, records, gap, kinds)[1].any()
    records[5:] = 1
    assert not trainer.phase_masks(y, w, records, t, kinds)[1].any()
    assert not trainer.phase_masks(y, w, records, None, kinds)[0].any()
    assert not trainer.phase_masks(y, w, records, t, np.array(["TAP", "SWIPE"]))[0].any()


def test_search_sample_balances_protocols_and_never_duplicates_short_strata():
    kinds = np.array(["MID_LONG_PRESS"] * 30 + ["TAP"] * 80)
    for data in (kinds, kinds[:31], kinds[29:], kinds[30:]):
        sample = trainer.search_sample(data, 20)
        np.testing.assert_array_equal(sample, trainer.search_sample(data, 20))
        assert len(np.unique(sample)) == len(sample) == 20
    assert (kinds[trainer.search_sample(kinds, 20)] == "MID_LONG_PRESS").sum() == 10
