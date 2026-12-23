"""V8 has its own snapshot, review journal, experiment history and downloads."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
from pydantic import BaseModel, Field

from .. import lp_activity as lp
from ..navigation import render_page
from . import ROOT, SCHEMA, labels, review


class Decision(BaseModel):
    queue: str
    revision: int
    id: str
    event: str = Field(max_length=64)
    reviewer: str = Field(max_length=64)
    source: str
    reason: str = Field(max_length=200)
    label: str
    confidence: str
    channel: int
    onset_min: float
    start: float
    end: float
    offset_max: float


def register(app, directory, protected, no_auth, jobs, show_v2):
    from ..lp_activity_web import RUN_ID

    state = Path(directory).resolve() / "lp_activity_v8"
    state.mkdir(exist_ok=True)
    base = "/api/muscle-activity/v8"

    def snapshot():
        s = lp.read_json(state / "latest.json", {})
        if s.get("schema") != SCHEMA:
            raise HTTPException(409, "Rebuild V8 labels first")
        root = state / "snapshots" / s["folder"]
        path = state / (s["queue_sha"] + ".json")
        return root, path, lp.read_json(path, []), s

    def run_dir(run):
        if run == "reference":
            return ROOT / "reference"
        if RUN_ID.fullmatch(run) and (state / "runs" / run / "report.json").exists():
            return state / "runs" / run
        raise HTTPException(404, "Unknown run")

    @app.get("/muscle-activity/v8", response_class=HTMLResponse)
    def page():
        return render_page(ROOT / "page.html", "/muscle-activity", no_auth, show_v2=show_v2)

    @app.get(base + "/status", dependencies=protected)
    def status():
        job = lp.read_json(state / "job.json", dict(status="idle"))
        if job.get("status") == "running" and not jobs.busy():
            job = dict(status="interrupted", stage="Job interrupted. Check job.log and retry.")
        latest = lp.read_json(state / "latest.json", {})
        if latest.get("schema") != SCHEMA:
            latest = None
        else:
            _, _, rows, _ = snapshot()
            latest.update(revisions=len(rows), reviewed=len({r["id"] for r in rows}))
        runs = [
            p.parent.name
            for p in sorted((state / "runs").glob("*/report.json"), reverse=True)
            if RUN_ID.fullmatch(p.parent.name)
        ]
        holds = [
            p.parent.name for p in sorted((state / "hold_runs").glob("*/report.json"), reverse=True)
            if RUN_ID.fullmatch(p.parent.name)
        ]
        return dict(job=job, snapshot=latest, runs=runs + ["reference"], holds=holds + ["reference"])

    @app.get(base + "/hold/{run}/{file}", dependencies=protected)
    def hold_artifact(run: str, file: str):
        from ..tap_hold import ROOT as hold_root
        from ..tap_hold.pipeline import validate
        if file not in ("TAP_HOLD.h", "report.json") or (run != "reference" and not RUN_ID.fullmatch(run)):
            raise HTTPException(404)
        folder = hold_root / "reference" if run == "reference" else state / "hold_runs" / run
        if not (folder / "report.json").is_file():
            raise HTTPException(404)
        try:
            if file == "TAP_HOLD.h":
                validate(folder)
        except (ValueError, OSError, TypeError) as exc:
            raise HTTPException(409, "Invalid TAP hold export") from exc
        return FileResponse(folder / file, filename=file, headers={"Cache-Control": "no-store"})


    register_review(app, base, protected, state, snapshot, jobs, labels.open_cache, SCHEMA,
                    "event_workstation.activity_v8.pipeline", ("run", "label", "train", "hold"))

    @app.get(base + "/runs/{run}/miss/{case}", dependencies=protected)
    def miss(run: str, case: int):
        folder = run_dir(run)
        report = lp.read_json(folder / "report.json")
        misses = report["historical"]["misses"] + report["historical"].get("alarm_traces", [])
        if not 0 <= case < len(misses):
            raise HTTPException(404)
        root, _, _, s = snapshot()
        if report["snapshot"]["id"] != s["id"]:
            raise HTTPException(409, "This run needs its matching raw snapshot")
        m, a = labels.open_cache(root)
        item = misses[case]
        r = next(r for r in m["records"] if r["sha"] == item["sha"])
        task = dict(start=item["at"], end=item["at"] + item["ms"], sha=r["sha"], channel=0, id="audit")
        out = review.trace(m, a, task)
        # Post-selection inspection is isolated from the blind evaluation queue.
        from .export import compile_stream
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            run_c = compile_stream(lp.validate_detection_header(folder), Path(tmp))
            j = r["offset"]
            sl = slice(j, j + r["frames"])
            _, q = run_c(a["raw"][sl], a["gap"][sl])
            out["scores"] = q[np.searchsorted(a["t"][sl], out["t"])].tolist()
        return out

    @app.get(base + "/runs/{run}/{file}", dependencies=protected)
    def artifact(run: str, file: str):
        folder = run_dir(run)
        if (
            file
            not in (
                "report.json",
                "selection.json",
                "LP_ACTIVITY.h",
                "curves.json",
                "model.json",
                "reviews.json",
                "manifest.json",
            )
            or not (folder / file).is_file()
        ):
            raise HTTPException(404)
        if file == "LP_ACTIVITY.h":
            try:
                lp.validate_detection_header(folder)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(409, "Incompatible detection export") from exc
        return FileResponse(
            folder / file,
            filename=file,
            headers={"Cache-Control": "no-store", "X-LP-Activity-Pipeline": SCHEMA},
        )


class JobOptions(BaseModel):
    trials: int | None = Field(default=None, ge=1, le=100000, strict=True)


def register_jobs(app, base, protected, state, snapshot, jobs, schema, worker, actions,
                  *, trial_default=None, job_prefix=""):
    @app.post(base + "/jobs/{action}", dependencies=protected)
    def launch(action: str, options: JobOptions | None = None):
        if action not in actions:
            raise HTTPException(404)
        with jobs.mutex, jobs.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise HTTPException(409, "A fit or activity job is running")
            if action in ("train", "hold"):
                snapshot()
            extra = []
            config = {}
            if trial_default is not None and action in ("train", "run"):
                trials = options.trials if options and options.trials is not None else trial_default
                extra = ["--trials", str(trials)]
                config["trials"] = trials
            lp.atomic_json(state / "job.json", dict(schema=schema, status="running", stage="Starting", **config))
            with (state / "job.log").open("wb") as log:
                jobs.process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        worker,
                        str(state),
                        job_prefix + action if action in ("train", "run") else action,
                        *extra,
                    ],
                    cwd=lp.ROOT,
                    pass_fds=(lock.fileno(),),
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                        "OMP_WAIT_POLICY": "PASSIVE",
                    },
                )
        return dict(started=action, **config)


def register_review(
    app, base, protected, state, snapshot, jobs, open_cache, schema, worker, actions,
    decision_type=Decision, *, trial_default=None, snapshot_view=None, job_schema=None, job_prefix="",
):
    """Share job locking and blind review while keeping model data separate."""
    register_jobs(app, base, protected, state, snapshot, jobs, job_schema or schema, worker, actions,
                  trial_default=trial_default, job_prefix=job_prefix)

    def review_queue(root):
        if snapshot_view is not None:
            return snapshot_view(root, "queue.json")
        return lp.read_json(root / "queue.json")

    @app.get(base + "/clip", dependencies=protected)
    def clip(reviewer: str = "", index: int = -1):
        root, _, rows, s = snapshot()
        tasks = review_queue(root)
        if not tasks:
            raise HTTPException(409, "Empty review queue")
        own = [r for r in review.current(rows) if r["reviewer"] == reviewer.strip() and reviewer.strip()]
        done = {r["id"] for r in own}
        if index < 0:
            index = next((i for i, t in enumerate(tasks) if t["id"] not in done), 0)
        index %= len(tasks)
        task = tasks[index]
        # Reveal peer decisions only after this reviewer has committed a first pass.
        peers = (
            [
                r
                for r in review.current(rows)
                if r["id"] == task["id"] and r["reviewer"] != reviewer.strip()
            ]
            if task["id"] in done
            else []
        )
        return dict(
            review.trace(*open_cache(root), task),
            index=index,
            count=len(tasks),
            peers=peers,
            completed=len(done),
            queue=s["queue_sha"],
            revision=len(rows),
            own=[r for r in own if r["id"] == task["id"]],
        )

    @app.post(base + "/review", dependencies=protected)
    def save(body: decision_type):
        with (state / "review.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            root, path, rows, s = snapshot()
            if body.queue != s["queue_sha"] or body.revision != len(rows):
                raise HTTPException(409, "Review changed. Reload this clip before saving.")
            task = next((t for t in review_queue(root) if t["id"] == body.id), None)
            if not task:
                raise HTTPException(404)
            try:
                row = review.validate(body.model_dump(), task, rows, schema=schema)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            m, a = open_cache(root)
            r = next(r for r in m["records"] if r["sha"] == task["sha"])
            t = a["t"][r["offset"] : r["offset"] + r["frames"]]
            if not np.any((t >= body.start) & (t <= body.end)):
                raise HTTPException(422, "The interval contains no fresh frames")
            rows.append(row)
            lp.atomic_json(path, rows)
            return dict(revision=len(rows))

    @app.get(base + "/snapshot/{file}", dependencies=protected)
    def data(file: str):
        root, path, rows, _ = snapshot()
        if file == "reviews.json":
            return rows
        if file not in ("manifest.json", "queue.json"):
            raise HTTPException(404)
        if snapshot_view is not None:
            return snapshot_view(root, file)
        return FileResponse(root / file, filename=file)
