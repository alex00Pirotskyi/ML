"""V9 has its own snapshot, review journal, experiment history and downloads."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from .. import lp_activity as lp
from ..navigation import render_page
from ..activity_v8.web import register_review, Decision
from . import ROOT, SCHEMA, MODEL_SCHEMA, RUNS, DEFAULT_TRIALS, labels, data


class LocalDecision(Decision):
    faint: bool = False


def register(app, directory, protected, no_auth, jobs, show_v2):
    from ..lp_activity_web import RUN_ID

    state = Path(directory).resolve() / "lp_activity_v9"
    state.mkdir(exist_ok=True)
    base = "/api/muscle-activity/v9"

    def snapshot():
        s = lp.read_json(state / "latest.json", {})
        if s.get("schema") != SCHEMA:
            raise HTTPException(409, "Rebuild V9 labels first")
        root = state / "snapshots" / s["folder"]
        path = state / (s["queue_sha"] + ".json")
        return root, path, lp.read_json(path, []), s

    def run_dir(run):
        if run == "reference":
            return ROOT / "reference"
        if RUN_ID.fullmatch(run) and (state / RUNS / run / "report.json").exists():
            return state / RUNS / run
        raise HTTPException(404, "Unknown run")

    @app.get("/muscle-activity", response_class=HTMLResponse)
    @app.get("/muscle-activity/v9", response_class=HTMLResponse)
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
            root, _, rows, _ = snapshot()
            if "split" not in latest:
                m = data.partition(lp.read_json(root / "manifest.json"))
                latest.update(split=m["split"], folds=data.fold_summary(m))
            queue = data.snapshot_view(root, "queue.json")
            ids = {t["id"] for t in queue}
            latest.update(
                revisions=len(rows),
                reviewed=len({r["id"] for r in rows} & ids),
                queue=len(queue),
                priority_clips=sum("priority" in t for t in queue),
            )
        runs = [
            p.parent.name
            for p in sorted((state / RUNS).glob("*/report.json"), reverse=True)
            if RUN_ID.fullmatch(p.parent.name)
        ]
        return dict(
            job=job, snapshot=latest, runs=runs + ["reference"], default_trials=DEFAULT_TRIALS
        )

    register_review(
        app,
        base,
        protected,
        state,
        snapshot,
        jobs,
        labels.load,
        SCHEMA,
        "event_workstation.activity_v9.pipeline",
        ("run", "label", "train"),
        LocalDecision,
        trial_default=DEFAULT_TRIALS,
        snapshot_view=data.snapshot_view,
        job_schema=MODEL_SCHEMA,
    )

    @app.get(base + "/runs/{run}/{file}", dependencies=protected)
    def artifact(run: str, file: str):
        folder = run_dir(run)
        if (
            file
            not in (
                "report.json",
                "selection.json",
                "trials.json",
                "rfe_report.json",
                "feature_schema.json",
                "model.txt",
                "LP_ACTIVITY.h",
                "curves.json",
                "model.json",
                "reviews.json",
                "manifest.json",
                "queue.json",
            )
            or not (folder / file).is_file()
        ):
            raise HTTPException(404)
        if file == "LP_ACTIVITY.h":
            from .export import validate

            try:
                validate(folder)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(409, "Incompatible V9 header") from exc
        return FileResponse(
            folder / file,
            filename=file,
            headers={"Cache-Control": "no-store", "X-LP-Activity-Pipeline": MODEL_SCHEMA},
        )
