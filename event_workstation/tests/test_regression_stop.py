"""Stop targets the identified regression worker, not the web server."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from event_workstation import engine as E, simple_web as W
from event_workstation.jobs import Jobs


def test_stop_idle_and_stale_job(tmp_path, monkeypatch):
    st=E.State(tmp_path)
    jobs=Jobs(st)
    assert not jobs.status()["can_stop"]
    with pytest.raises(RuntimeError,match="No interruptible"):
        jobs.stop_regression(1234,1.)
    monkeypatch.setattr(jobs,"status",lambda:dict(can_stop=True,pid=1234,started=2.))
    with pytest.raises(RuntimeError,match="changed"):
        jobs.stop_regression(1234,1.)


@pytest.mark.skipif(not hasattr(os,"pidfd_open") or not hasattr(signal,"pidfd_send_signal"),
                    reason="Linux pidfd support required")
def test_stop_after_server_restart_with_real_disposable_worker(tmp_path):
    st=E.State(tmp_path/"state")
    # Use a tiny isolated module with the real command-line shape and lock,
    # rather than train a model or signal any pre-existing server process.
    package=tmp_path/"event_workstation"
    package.mkdir()
    (package/"__init__.py").write_text("")
    (package/"jobs.py").write_text("""
import argparse,fcntl,json,os,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--state')
p.add_argument('action')
a=p.parse_args()
state=Path(a.state)
with (state/'job.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    started=time.time()
    try:
        (state/'job.json').write_text(json.dumps(dict(status='running',action=a.action,pid=os.getpid(),started=started)))
        while True:
            time.sleep(.1)
    except KeyboardInterrupt:
        (state/'job.json').write_text(json.dumps(dict(status='stopped',action=a.action)))
""")
    proc=subprocess.Popen([sys.executable,"-u","-m","event_workstation.jobs",
                           "--state",str(st.path),"regression"],cwd=tmp_path,
                          start_new_session=True)
    try:
        jobs=Jobs(st)  # new instance, no local Popen handle
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            current=jobs.status()
            if current.get("can_stop"):
                break
            time.sleep(.05)
        assert current["can_stop"]
        assert current["pid"]==proc.pid
        assert jobs.stop_regression(proc.pid,current["started"])["stop_requested"]
        assert proc.wait(timeout=10)==0
        assert jobs.status()["status"]=="stopped"
        assert not jobs.busy()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_stop_api_auth_and_regression_progress(tmp_path, monkeypatch):
    st=E.State(tmp_path)
    monkeypatch.setattr(Jobs,"status",lambda self:dict(status="running",action="regression",
                                                       pid=1234,started=100.,can_stop=True))
    called=[]
    monkeypatch.setattr(Jobs,"stop_regression",lambda self,pid,started:
                        called.append((pid,started)) or {"stop_requested":True})
    run="20261215-123456-123"
    st.set("active_student",run)
    folder=st.path/"students"/run
    folder.mkdir(parents=True)
    E.atomic_json(folder/"training_status.json",dict(stage="optuna",completed=7,total=30,updated=101.))
    with TestClient(W.create_app(st,"secret")) as client:
        assert "Stop training" in client.get("/tap-score-v2").text
        body=dict(pid=1234,started=100.)
        assert client.post("/api/tap-score-v2/stop",json=body).status_code==401
        assert not called
        auth={"Authorization":"Bearer secret"}
        data=client.get("/api/tap-score-v2/status",headers=auth).json()
        assert data["progress"]["stage"]=="optuna"
        assert data["progress"]["current"]==7
        assert data["progress"]["total"]==30
        assert client.post("/api/tap-score-v2/stop",headers=auth,json=body).json()["stop_requested"]
        assert called==[(1234,100.)]
