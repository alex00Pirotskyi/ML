import json
import logging
import socket
import sqlite3
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from event_workstation import engine as E, selflearn_review as H, tap_report as R, web
from event_workstation.tests.test_tap_contacts import fixture_state


def test_overhang_detached_and_negative_are_disjoint():
    t = np.arange(12) * 10
    seed = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    passed = [0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    assert R.extra_rows(t, seed, passed) == dict(overhang=2, detached_near=2, detached_far=2)
    assert R.extra_rows(t, seed, passed, near_ms=20) == dict(overhang=2, detached_far=4)
    assert R.extra_rows(t, np.zeros(12), passed, locked=True) == dict(locked_negative=8)


def test_no_matching_across_recording_discontinuities():
    assert R.extra_rows([0, 5, 65, 70], [0,1,0,0], [1,1,1,1], near_ms=100) == dict(
        overhang=1, detached_far=2)
    assert R.extra_rows([4, 8, 4], [0,1,0], [0,1,1]) == dict(detached_far=1)
    with pytest.raises(ValueError, match="Unaligned"):
        R.extra_rows([1], [0,1], [1,1])


def test_completed_cycle_is_read_only_and_does_not_open_validation(tmp_path, monkeypatch):
    st, run, records = fixture_state(tmp_path, monkeypatch)
    root = st.path / "selflearn"
    folder = root / run
    for _, row in records:
        path = folder / "labels" / (row["sha"]+".npz")
        if row["fold"] == 4:
            path.unlink()  # Only precomputed validation metrics should be read.
            continue
        with np.load(path) as data:
            arrays = dict(data)
        np.savez(path, **arrays, input_state=arrays["original"], disagreed=arrays["state"] < 0)
    report = json.loads((root/"latest.json").read_text())
    scores = dict(rows=dict(f1=.7), negative=dict(finger=dict(clicks=3)), v10_event_proxy={})
    report.update(cycle=2, selflearn_review_revision=0, validation=dict(v10=scores,selflearn=scores))
    parent = "20261216-110000-1"
    (root/parent).mkdir()
    E.atomic_json(root/parent/"report.json", dict(report, cycle=1, run=parent))
    E.atomic_json(root/"latest.json", dict(report, parent_run=parent))
    E.atomic_json(root/"progress.json", dict(run="20261216-180000-1", stage="fitting"))
    sid = H.open_session(st, name="review")["id"]
    H.save(st,sid,run,records[0][1],10,1,6,1,[(3,4)],"test",contact_peak=4)
    before = H.snapshot(st, run)
    result = R.summarize(st.path)
    assert result["newer_job_stage"] == "fitting" and result["previous_cycle"]["cycle"] == 1
    assert result["development"]["samples"] == 30
    assert result["development"]["ever_flagged"] == 12
    assert result["development"]["extra_vs_v10"] == 3
    assert result["extra_samples"]["locked_negative"] == 1
    assert result["current_review"]["tap_centers_above_threshold"] == 1
    assert result["current_review"]["pending_contacts"] == 1
    assert result["current_review"]["edge_samples"] == 4
    assert result["fold4"]["selflearn"]["negative_clicks"]["finger"] == 3
    assert before == H.snapshot(st, run)
    with R.ReadOnlyState(st.path).connect() as c, pytest.raises(sqlite3.OperationalError):
        c.execute("CREATE TABLE should_fail (id INTEGER)")


def test_startup_shows_only_real_destinations(monkeypatch):
    def entry(ip):
        return SimpleNamespace(family=socket.AF_INET,address=ip)
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
        "lo":[entry("127.0.0.1")], "eth0":[entry("10.3.4.8")], "docker0":[entry("172.17.0.1")]})
    hint = web.connection_help("0.0.0.0", 8768)
    assert "http://10.3.4.8:8768/" in hint and "172.17.0.1" not in hint
    assert "http://0.0.0.0" not in hint and "SERVER_IP" not in hint
    assert "http://10.3.4.8" not in web.connection_help("127.0.0.1",8768)
    assert "127.0.0.1:8768:127.0.0.1:8768" in hint
    assert "http://[::1]:8800/" in web.connection_help("::",8800)
    record = logging.makeLogRecord(dict(msg="Uvicorn running on %s://%s:%d",args=("http","0.0.0.0",8768)))
    assert web._hide_wildcard_url(record)
    assert "0.0.0.0" not in record.getMessage()
