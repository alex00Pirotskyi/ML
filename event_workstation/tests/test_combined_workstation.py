"""Exercise the real CLI and HTTP routes without launching training workers."""
import json
import sys

from fastapi.testclient import TestClient
import pytest

from event_workstation import binary_f1, engine, fit_check, lp_activity, selflearn_review
from event_workstation import simple_web, tap_contacts, web

PAGES = ("/", "/muscle-activity", "/fit-check")
STATUS = ("/api/status", "/api/muscle-activity/status", "/api/fit-check/status")


def launch(monkeypatch, *args, port=8765):
    servers = []
    monkeypatch.setattr(sys, "argv", ["event_workstation", *map(str, args)])
    monkeypatch.setattr(web.uvicorn, "run", lambda app, **kw: servers.append((app, kw)))
    web.main()
    (app, options), = servers
    assert options == {"host": "127.0.0.1", "port": port}
    return TestClient(app)


def test_default_workstation_reuses_all_three_stores(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "ROOT", tmp_path)
    root = tmp_path / "event_workstation"
    tap = engine.State(root / "tap_v10_state")
    tap.set("tap_contacts", tap_contacts.POLICY)
    saved = selflearn_review.open_session(tap, name="Review 1")
    old = engine.State(root / "state")
    selflearn_review.open_session(old, name="Previous row review")
    (old.path / "access-token").write_text("shared-token\n")
    for folder, labels in (
        ("fit_check", dict(version=fit_check.LABEL_VERSION)),
        ("lp_activity", dict(version=lp_activity.LABEL_VERSION, pipeline=lp_activity.PIPELINE,
                             teacher_version=lp_activity.teacher.VERSION)),
    ):
        directory = old.path / folder
        directory.mkdir()
        (directory / "latest_labels.json").write_text(json.dumps(dict(labels, run=folder, recordings=[])))

    with launch(monkeypatch) as client:
        for page, status in zip(PAGES, STATUS):
            html = client.get(page).text
            assert html.count('aria-current="page"') == 1
            assert f'href="{page}" aria-current="page"' in html
            assert all(f'href="{route}"' in html for route in PAGES)
            assert "/tap-score-v2" not in html
            assert "sessionStorage.getItem('v10-token')" in html
            assert client.get(status).status_code == 401
        assert client.get("/tap-score-v2").status_code == 404
        assert client.get("/api/tap-score-v2/status").status_code == 404
        assert client.post("/api/start", json={"name":"Rejected"}).status_code == 401
        assert client.post("/api/muscle-activity/run", json={}).status_code == 401
        assert client.post("/api/fit-check/label").status_code == 401

        client.headers["Authorization"] = "Bearer shared-token"
        review, activity, fit = (client.get(url).json() for url in STATUS)
        assert "TAP center" in client.get("/").text
        assert [s["id"] for s in review["sessions"]] == [saved["id"]]
        assert review["final_config"]["trials_per_family"] == binary_f1.CONTACT_TRIALS
        assert activity["pipeline"] == "lp-activity-v3" and activity["budget_bytes"] == 20 * 1024
        assert activity["labels"]["run"] == "lp_activity"
        assert fit["pipeline"] == "export_plus-v2" and fit["labels"]["run"] == "fit_check"
        assert fit_check.MAX_BYTES == 4096

    assert not old.get("tap_contacts")
    assert not (tap.path / "fit_check").exists()
    assert not (tap.path / "lp_activity").exists()


def test_custom_worktree_and_standalone_share_only_tap(monkeypatch, tmp_path):
    reviews = tmp_path / "existing-tap"
    models = tmp_path / "models"
    launched = []
    monkeypatch.setattr(simple_web.Jobs, "start",
                        lambda self, action, options: launched.append((self.st.path, action)))
    with launch(monkeypatch, "--state", models, "--tap-state", reviews, "--no-auth") as client:
        for route in PAGES:
            assert "const OPEN_ACCESS = true;" in client.get(route).text
        session = client.post("/api/start", json={"name": "Alex"}).json()["session"]
        assert launched == [(reviews, "selflearn")]
        assert (models / "lp_activity").is_dir() and (models / "fit_check").is_dir()
        assert not (models / "events.sqlite3").exists()
    with launch(monkeypatch, "--tap-only", "--state", reviews, "--no-auth", port=8768) as client:
        assert client.get("/api/status").json()["sessions"][0]["id"] == session["id"]
        assert '<nav aria-label="Workstation">' not in client.get("/").text
        for route in PAGES[1:] + STATUS[1:]:
            assert client.get(route).status_code == 404


def test_custom_root_and_previous_mode(monkeypatch, tmp_path):
    with launch(monkeypatch, "--state", tmp_path, "--no-auth") as client:
        assert "TAP center" in client.get("/").text
        assert (tmp_path / "tap_v10_state" / "events.sqlite3").exists()
    with launch(monkeypatch, "--state", tmp_path, "--selflearn-ui", "--no-auth") as client:
        assert "TAP center" not in client.get("/").text
        assert client.get("/tap-score-v2").is_success
        assert 'href="/tap-score-v2"' in client.get("/fit-check").text
    with pytest.raises(SystemExit):
        launch(monkeypatch, "--state", tmp_path, "--tap-state", tmp_path)
