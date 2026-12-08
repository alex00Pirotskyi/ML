"""Separate authenticated FIT CHECK page and persistent worker jobs."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from . import fit_check as F

WEB = Path(__file__).with_name("fit_check.html")
RUN_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{12}")
PIPELINE = "export_plus-v2"
ARTIFACTS = ("FIT_3CH.h","report.json","model.pkl","model_info.json","feature_schema.json","rfe_report.json")


class FitJobs:
    def __init__(self, path):
        self.path = Path(path) / "fit_check"
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = self.path / "job.lock"
        self.status_file = self.path / "job.json"
        self.log = self.path / "job.log"
        self.mutex = threading.Lock()
        self.process = None

    def busy(self):
        if self.process is not None and self.process.poll() is None:
            return True
        with self.lock.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def status(self):
        job = F.read_json(self.status_file, {"status":"idle"})
        if not self.busy() and job.get("status") == "running":
            job = dict(job, status="interrupted", error="Worker exited; see log and retry.")
        if self.log.exists():
            with self.log.open("rb") as f:
                f.seek(max(0, self.log.stat().st_size-10000))
                job["log"] = f.read().decode("utf-8", errors="replace")
        labels = F.read_json(self.path/"latest_labels.json")
        model = F.read_json(self.path/"latest_model.json")
        notice = None
        if labels and labels.get("version")!=F.LABEL_VERSION:
            labels=None
            notice="Old feature cache detected. Run Auto-label again, then Train model."
        if labels:
            # Do not expose held-out per-recording labels before selection.
            records = labels["recordings"]
            labels = dict(labels, total_recordings=len(records),
                          heldout_recordings=sum(r["fold"]==0 for r in records),
                          recordings=[r for r in records if r["fold"]!=0])
        if model:
            try:
                self.validate_model(model, labels)
            except (ValueError,OSError,TypeError,KeyError) as e:
                model=None
                notice=notice or str(e)
        if job.get("status")=="running":
            model=None
        return dict(job=job, labels=labels, model=model, pipeline=PIPELINE, notice=notice)

    def start(self, action):
        if action not in ("label","train"):
            raise ValueError("Unknown FIT CHECK job")
        with self.mutex, self.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError("A FIT CHECK job is already running") from e
            if action=="train":
                labels=F.read_json(self.path/"latest_labels.json",{})
                if labels.get("version")!=F.LABEL_VERSION:
                    raise RuntimeError("Run Auto-label first (standard feature schema required)")
            F.atomic_json(self.status_file,dict(status="running",action=action,started=time.time(),stage="Starting"))
            try:
                # The child inherits the locked descriptor; the lock survives a
                # web server restart and is released when the worker exits.
                with self.log.open("wb") as log:
                    self.process = subprocess.Popen(
                        [sys.executable,"-u","-m","event_workstation.fit_check",
                         "--state",str(self.path),action,"--lock-fd",str(lock.fileno())],
                        cwd=F.ROOT,stdout=log,stderr=subprocess.STDOUT,
                        start_new_session=True,pass_fds=(lock.fileno(),))
            except OSError as e:
                F.atomic_json(self.status_file,dict(status="failed",action=action,error=str(e)))
                raise
            return dict(started=action)

    def validate_model(self, model, labels):
        """Fail closed even if an old UI retains a run ID or a file was replaced."""
        error = "Legacy or invalid FIT CHECK model. Auto-label and train with export_plus."
        if not isinstance(model,dict) or not isinstance(labels,dict):
            raise ValueError(error)
        run=model.get("run","")
        if (not RUN_ID.fullmatch(run) or labels.get("version")!=F.LABEL_VERSION
                or model.get("label_version")!=F.LABEL_VERSION
                or model.get("label_run")!=labels.get("run")):
            raise ValueError(error)
        path=self.path/"models"/run
        if any(not (path/name).is_file() for name in ARTIFACTS):
            raise ValueError(error)
        report=F.read_json(path/"report.json",{})
        export=report.get("export") or {}
        size=export.get("total_static_data_bytes")
        if (report.get("run")!=run or report.get("label_run")!=labels.get("run")
                or report.get("label_version")!=F.LABEL_VERSION
                or export.get("task")!="MULTI_OUTPUT_REGRESSOR"
                or export.get("output_count")!=3
                or not isinstance(size,int) or not 0<size<=F.MAX_BYTES
                or report.get("model_bytes")!=size):
            raise ValueError(error)
        header=(path/"FIT_3CH.h").read_text(encoding="utf-8")
        if ("Task: MULTI_OUTPUT_REGRESSOR" not in header
                or not re.search(r"(?m)^#define FIT_3CH_STATIC_MODEL_BYTES\s+"+str(size)+r"u?\s*$",header)
                or not re.search(r"(?m)^#define FIT_3CH_NUM_OUTPUTS\s+3u?\s*$",header)
                or "fit_3ch_predict_probabilities_array(" not in header
                or "FIT_3CH_FORCE_INLINE void fit_3ch_predict_probabilities(" not in header
                or "Auto-generated FIT CHECK silver-label regression" in header):
            raise ValueError(error)
        return path

    def artifact(self, run, name):
        if not RUN_ID.fullmatch(run) or name not in ARTIFACTS:
            raise ValueError("Unknown FIT CHECK artifact")
        if self.busy():
            raise ValueError("FIT CHECK training or labeling is running; no model download yet")
        model=F.read_json(self.path/"latest_model.json")
        labels=F.read_json(self.path/"latest_labels.json")
        if not model or model.get("run")!=run:
            raise ValueError("This is not the current FIT CHECK model. Refresh the page.")
        return self.validate_model(model,labels)/name


def register(app, st, protected, no_auth):
    jobs = FitJobs(st.path)

    @app.get("/fit-check", response_class=HTMLResponse)
    def fit_home():
        html = WEB.read_text()
        if no_auth:
            html = html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/fit-check/status", dependencies=protected)
    def fit_status():
        return jobs.status()

    @app.post("/api/fit-check/label", dependencies=protected)
    def fit_label():
        try:
            return jobs.start("label")
        except (RuntimeError, OSError, ValueError) as e:
            raise HTTPException(409,str(e)) from e

    @app.post("/api/fit-check/train", dependencies=protected)
    def fit_train():
        try:
            return jobs.start("train")
        except (RuntimeError, OSError, ValueError) as e:
            raise HTTPException(409,str(e)) from e

    @app.get("/api/fit-check/export-plus/{run}/{name}", dependencies=protected)
    @app.get("/api/fit-check/models/{run}/{name}", dependencies=protected)
    def fit_download(run: str, name: str):
        try:
            path = jobs.artifact(run,name)
            return FileResponse(path,filename=name,headers={"Cache-Control":"no-store","X-Fit-Check-Pipeline":PIPELINE})
        except (ValueError,OSError) as e:
            raise HTTPException(404,str(e)) from e

    return jobs
