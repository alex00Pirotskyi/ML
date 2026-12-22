"""Upgrade a workstation with saved waveform-length labels and model in place."""

from fastapi.testclient import TestClient
import pytest

from event_workstation import engine, lp_activity as activity, lp_activity_web as web, simple_web


@pytest.mark.parametrize("version,pipeline", [(2, "lp-activity-v2"), (3, "lp-activity-v3")])
def test_psd_routes_reject_old_teacher_even_with_new_pipeline_tag(tmp_path, version, pipeline):
    state = engine.State(tmp_path)
    jobs = web.LPActivityJobs(state.path)
    old = dict(version=version, pipeline=pipeline, run=activity.run_id(),
               teacher_version="contact-fold0-wl-db-v2", recordings=[])
    model = dict(label_version=version, pipeline=pipeline, run=activity.run_id(),
                 label_run=old["run"], teacher_version=old["teacher_version"])
    activity.atomic_json(jobs.path / "latest_labels.json", old)
    activity.atomic_json(jobs.path / "latest_model.json", model)
    activity.atomic_json(jobs.status_file, dict(status="complete", action="run"))
    jobs.log.write_text("WL training finished")
    saved = jobs.path / "models" / model["run"] / "LP_ACTIVITY.h"
    saved.parent.mkdir(parents=True)
    saved.write_text("Legacy model")

    with TestClient(simple_web.create_app(state, "", no_auth=True)) as client:
        url = "/api/muscle-activity/"
        page = client.get("/muscle-activity/v7")
        status = client.get(url + "status").json()
        assert status["pipeline"] == "lp-activity-v3" and activity.LABEL_VERSION == 3
        assert "const PIPELINE='lp-activity-v3'" in page.text
        assert "lp_activity_reset()" in page.text
        assert "LP_ACTIVITY_RUNTIME_VERSION 7" in page.text
        assert "lp_activity_predict_probabilities(" in page.text
        assert "sustained_responses" in page.text and "median_level" in page.text
        assert status["job"] == {"status": "idle"}
        assert status["model"] is None and status["labels"] is None
        assert "PSD" in status["notice"]
        assert client.post(url + "train", json={"trials": 1}).status_code == 409
        assert client.get(url + "models/" + model["run"] + "/LP_ACTIVITY.h").status_code == 404
    assert saved.read_text() == "Legacy model"


def test_current_job_and_log_survive_without_finished_labels(tmp_path):
    jobs = web.LPActivityJobs(tmp_path)
    activity.atomic_json(jobs.status_file, dict(status="failed", action="run", pipeline=activity.PIPELINE))
    jobs.log.write_text("Missing raw PSD fields")
    job = jobs.status()["job"]
    assert job["status"] == "failed" and job["log"] == "Missing raw PSD fields"


def test_reference_download_without_training_preserves_auth_and_checks_hash(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    state = engine.State(tmp_path)
    source = Path(activity.__file__).parent / "reference"
    root = tmp_path / "copy"
    shutil.copytree(source, root / "reference")
    monkeypatch.setattr(web, "WEB", root / "lp_activity.html")
    url = "/api/muscle-activity/reference/LP_ACTIVITY.h"
    with TestClient(simple_web.create_app(state, "secret")) as client:
        assert client.get(url).status_code == 401
        auth = {"Authorization": "Bearer secret"}
        status_url = "/api/muscle-activity/status"
        replay = client.get(status_url, headers=auth).json()["reference_replay"]
        assert set(replay) == {"V5", "V6", "V7"}
        for model in replay.values():
            for group in ("MID_STRONG", "DRAG_AND_DROP"):
                assert model["groups"][group]["trials"] == replay["V7"]["groups"][group]["trials"]
                assert 0 < model["clean"][group]["trials"] <= model["groups"][group]["trials"]
        result = client.get(url, headers=auth)
        assert result.status_code == 200
        assert result.content == (source / "LP_ACTIVITY.h").read_bytes()
        assert result.headers["X-LP-Activity-Pipeline"] == activity.PIPELINE
        (root / "reference" / "LP_ACTIVITY.h").write_text("wrong build")
        assert client.get(url, headers=auth).status_code == 409
        assert client.get(status_url, headers=auth).json()["reference_replay"] is None
