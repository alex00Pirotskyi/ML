"""Authenticated routes and persistent jobs for the three-channel LP activity model."""
from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from fastapi import HTTPException
from fastapi.responses import FileResponse,HTMLResponse
from pydantic import BaseModel,Field

from .navigation import render_page
from . import lp_activity as A

WEB=Path(__file__).with_name("lp_activity.html")
RUN_ID=re.compile(r"\d{8}-\d{6}-[a-f0-9]{12}")
PSD_FEATURES=frozenset(A.psd.COLUMNS[:A.psd.COUNT])


def current_labels(labels):
    return (isinstance(labels,dict) and labels.get("version")==A.LABEL_VERSION
            and labels.get("pipeline")==A.PIPELINE and labels.get("teacher_version")==A.teacher.VERSION)


class TrainRequest(BaseModel):
    trials:int=Field(default=A.TRIALS,strict=True,ge=1,le=A.MAX_TRIALS)


class LPActivityJobs:
    def __init__(self,state_path):
        state_path=Path(state_path)
        self.path=(state_path/"lp_activity").resolve()
        self.path.mkdir(parents=True,exist_ok=True)
        # Serialize with FIT CHECK regression to share CPU and compiler resources.
        self.lock=state_path/"fit_check"/"job.lock"
        self.lock.parent.mkdir(parents=True,exist_ok=True)
        self.status_file=self.path/"job.json"
        self.log=self.path/"job.log"
        self.mutex=threading.Lock()
        self.process=None

    def busy(self):
        if self.process is not None and self.process.poll() is None:return True
        with self.lock.open("a") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return True
            fcntl.flock(f,fcntl.LOCK_UN)
        return False

    def status(self):
        job=A.read_json(self.status_file,{"status":"idle"})
        # Older releases did not tag job.json. Avoid presenting their completed
        # run or log as a PSD result after a server upgrade.
        current_job=job.get("pipeline")==A.PIPELINE
        if not current_job:
            if job.get("status")=="running" and self.busy():
                job=dict(status="running",stage="Waiting for the previous job to finish")
            else:
                job=dict(status="idle")
        elif job.get("status")=="running" and not self.busy():
            job=dict(job,status="interrupted",error="Worker exited. See log and retry.")
        if current_job and self.log.exists():
            with self.log.open("rb") as f:
                f.seek(max(0,self.log.stat().st_size-12000))
                job["log"]=f.read().decode("utf-8",errors="replace")
        labels=A.read_json(self.path/"latest_labels.json")
        model=A.read_json(self.path/"latest_model.json")
        notice=None
        if labels is not None and not current_labels(labels):
            labels=None
            notice="These saved labels use an older method. Choose Auto-label & train to build PSD labels."
        if labels:
            raw_labels=labels
            records=raw_labels["recordings"]
            visible=("sha","path","kind","user","rows","samples","coverage","mean_activity","complete_fraction","fold")
            labels={k:raw_labels[k] for k in ("version","pipeline","teacher_version","run","source_files","participants",
                "labeled_samples","complete_samples","groups","folds") if k in raw_labels}
            labels.update(total_recordings=len(records),
                heldout_recordings=sum(r["fold"]==0 for r in records),
                heldout_participants=len({r["user"] for r in records if r["fold"]==0}),
                development_recordings=[{k:r[k] for k in visible if k in r}
                    for r in records if r["fold"]!=0],
                duplicates=raw_labels.get("duplicates",[])[:50],
                conflicts=raw_labels.get("conflicts",[])[:50],
                failed=raw_labels.get("failed",[])[:50])
        if isinstance(model,dict) and labels and model.get("label_run")!=labels.get("run"):
            model=None
            notice="New PSD labels are ready. Choose Train from saved labels to build a model."
        if model:
            try:self.validate_model(model,labels)
            except (ValueError,OSError,TypeError,KeyError) as exc:
                model=None;notice=notice or str(exc)
        if job.get("status") in ("running", "failed", "interrupted"):model=None
        if job.get("status")=="running":notice=None
        return dict(job=job,labels=labels,model=model,pipeline=A.PIPELINE,notice=notice,
                    trials=A.TRIALS,max_trials=A.MAX_TRIALS,
                    budget_bytes=A.MAX_BYTES)

    def start(self,action,trials=None):
        if action not in ("label","train","run"):raise ValueError("Unknown LP activity job")
        trials=A.TRIALS if trials is None else trials
        if isinstance(trials,bool) or not isinstance(trials,int) or not 1<=trials<=A.MAX_TRIALS:
            raise ValueError(f"Trials must be 1..{A.MAX_TRIALS}")
        with self.mutex,self.lock.open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise RuntimeError("FIT CHECK or LP activity regression job is already running") from exc
            if action=="train":
                labels=A.read_json(self.path/"latest_labels.json",{})
                if not current_labels(labels):
                    raise RuntimeError("Run LP activity Auto-label first")
            A.atomic_json(self.status_file,dict(status="running",pipeline=A.PIPELINE,action=action,started=time.time(),stage="Starting"))
            try:
                with self.log.open("wb") as log:
                    self.process=subprocess.Popen(
                        [sys.executable,"-u","-m","event_workstation.lp_activity",
                         "--state",str(self.path),action,"--lock-fd",str(lock.fileno()),
                         "--trials",str(trials)],
                        cwd=A.ROOT,stdout=log,stderr=subprocess.STDOUT,
                        env={**os.environ, "OMP_WAIT_POLICY":"PASSIVE", "OPENBLAS_NUM_THREADS":"1"},
                        start_new_session=True,pass_fds=(lock.fileno(),))
            except OSError as exc:
                A.atomic_json(self.status_file,dict(status="failed",pipeline=A.PIPELINE,action=action,error=str(exc)))
                raise
            return dict(started=action,trials=trials if action!="label" else None)

    def validate_model(self,model,labels):
        error="Legacy or invalid LP activity model. Run Auto-label & train."
        if not isinstance(model,dict) or not current_labels(labels):raise ValueError(error)
        run=model.get("run","")
        if (not isinstance(run,str) or not RUN_ID.fullmatch(run)
                or model.get("label_version")!=A.LABEL_VERSION
                or model.get("teacher_version")!=A.teacher.VERSION
                or model.get("pipeline")!=A.PIPELINE or model.get("label_run")!=labels.get("run")):
            raise ValueError(error)
        path=self.path/"models"/run
        if any(not (path/name).is_file() for name in A.ARTIFACTS):raise ValueError(error)
        report=A.read_json(path/"report.json",{})
        export=report.get("export") or {}
        if export.get("runtime_version") != 7:
            raise ValueError("A previous activity header is saved. Choose Train from saved labels to export V7.")
        size=export.get("total_static_data_bytes")
        features=report.get("features")
        if (report.get("run")!=run or report.get("label_run")!=labels.get("run")
                or report.get("pipeline")!=A.PIPELINE or report.get("output_names")!=list(A.OUTPUT_NAMES)
                or not isinstance(features,list) or not features or features!=export.get("selected_feature_names")
                or not all(isinstance(k,str) and k in PSD_FEATURES for k in features)
                or export.get("task")!="MULTI_OUTPUT_REGRESSOR" or export.get("output_count")!=3
                or not isinstance(size,int) or not 0<size<=A.MAX_BYTES or report.get("model_bytes")!=size):
            raise ValueError(error)
        parity=report.get("c_parity") or {}
        footprint=parity.get("cortex_m4f_bytes") or parity.get("object_bytes")
        if (parity.get("status")!="passed" or not export.get("shared_scalar")
                or not isinstance(footprint,int) or not size<=footprint<=A.MAX_BYTES
                or report!=model):
            raise ValueError(error)
        header=(path/"LP_ACTIVITY.h").read_text(encoding="utf-8")
        if hashlib.sha256(header.encode()).hexdigest()!=report.get("header_sha256"):
            raise ValueError(error)
        if ("Task: MULTI_OUTPUT_REGRESSOR" not in header
                or not re.search(r"(?m)^#define LP_ACTIVITY_STATIC_MODEL_BYTES\s+"+str(size)+r"u?\s*$",header)
                or not re.search(r"(?m)^#define LP_ACTIVITY_NUM_OUTPUTS\s+3u?\s*$",header)
                or not re.search(r"(?m)^#define LP_ACTIVITY_RUNTIME_VERSION 7\s*$",header)
                or "lp_activity_predict_with_fit(" not in header
                or "lp_activity_reset(" not in header
                or "lp_activity_predict_with_state(" not in header
                or "lp_activity_predict_probabilities_array(" not in header
                or "LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_probabilities(" not in header
                or "LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_activity(" not in header):
            raise ValueError(error)
        return path

    def artifact(self,run,name):
        if not RUN_ID.fullmatch(run) or name not in A.ARTIFACTS:raise ValueError("Unknown LP activity artifact")
        if self.busy():raise ValueError("LP activity labeling/training is running; no model download yet")
        model=A.read_json(self.path/"latest_model.json")
        labels=A.read_json(self.path/"latest_labels.json")
        if not model or model.get("run")!=run:raise ValueError("This is not the current LP activity model. Refresh the page.")
        return self.validate_model(model,labels)/name


def reference_header():
    """Verify the bundled C artifact independently of an operator's saved job."""
    folder = WEB.parent / "reference"
    header = folder / "LP_ACTIVITY.h"
    report = A.read_json(folder / "validation.json", {})
    parity = report.get("c_parity", {})
    flash = parity.get("cortex_m4f_bytes")
    if (report.get("export", {}).get("runtime_version") != 7
            or parity.get("status") != "passed" or not isinstance(flash, int)
            or not 0 < flash <= A.MAX_BYTES or not header.is_file()
            or hashlib.sha256(header.read_bytes()).hexdigest() != report.get("header_sha256")
            or not re.search(r"(?m)^#define LP_ACTIVITY_RUNTIME_VERSION 7\s*$", header.read_text())):
        raise ValueError("The bundled V7 header does not match its validation report.")
    return header


def register(app, directory, protected, no_auth, *, show_v2):
    from .activity_v8 import web as detection
    from .activity_v9 import web as local
    jobs = LPActivityJobs(directory)
    detection.register(app, directory, protected, no_auth, jobs, show_v2)
    local.register(app, directory, protected, no_auth, jobs, show_v2)

    @app.get("/muscle-activity/v7", response_class=HTMLResponse)
    def lp_activity_v7():
        return render_page(WEB, "/muscle-activity", no_auth, show_v2=show_v2)

    @app.get("/api/muscle-activity/status",dependencies=protected)
    def activity_status():
        result = jobs.status()
        try:
            reference = reference_header()
        except (ValueError, OSError):
            result["reference_replay"] = None
        else:
            report = A.read_json(reference.with_name("validation.json"), {})
            result["reference_replay"] = dict(
                V7=report.get("replay", {}).get("release_replay"),
                **report.get("release_baselines", {}))
        return result

    @app.post("/api/muscle-activity/label",dependencies=protected)
    def activity_label():
        try:return jobs.start("label")
        except (RuntimeError,OSError,ValueError) as exc:raise HTTPException(409,str(exc)) from exc

    @app.post("/api/muscle-activity/train",dependencies=protected)
    def activity_train(body:TrainRequest):
        try:return jobs.start("train",body.trials)
        except (RuntimeError,OSError,ValueError) as exc:raise HTTPException(409,str(exc)) from exc

    @app.post("/api/muscle-activity/run",dependencies=protected)
    def activity_run(body:TrainRequest):
        try:return jobs.start("run",body.trials)
        except (RuntimeError,OSError,ValueError) as exc:raise HTTPException(409,str(exc)) from exc

    @app.get("/api/muscle-activity/reference/LP_ACTIVITY.h", dependencies=protected)
    def activity_reference():
        try:
            path = reference_header()
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return FileResponse(path, filename=path.name, headers={
            "Cache-Control": "no-store", "X-LP-Activity-Pipeline": A.PIPELINE})

    @app.get("/api/muscle-activity/models/{run}/{name}",dependencies=protected)
    def activity_download(run:str,name:str):
        try:path=jobs.artifact(run,name)
        except (ValueError,OSError) as exc:raise HTTPException(404,str(exc)) from exc
        return FileResponse(path,filename=name,headers={"Cache-Control":"no-store","X-LP-Activity-Pipeline":A.PIPELINE})

    return jobs
