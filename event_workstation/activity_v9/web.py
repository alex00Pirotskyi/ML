"""Versioned model histories and one file split, snapshot, review journal and job lock."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from .. import lp_activity as lp
from ..navigation import render_page
from ..activity_v8.web import register_jobs, register_review, Decision
from . import (ROOT, SCHEMA, MODEL_SCHEMA, RUNS, DEFAULT_TRIALS, labels, data, BINARY_SCHEMA,
               BINARY_RUNS, TIMED_RUNS, TIMED_SCHEMA)

BINARY_REF = ROOT / "binary_reference"
TIMED_REF = ROOT / "timed_reference"
WORKER = "event_workstation.activity_v9.pipeline"
TABS = (("v10.1", "V10.1 Binary · Hold &amp; release"), ("v10", "V10 Binary"),
        ("v9", "V9.5 Regression"), ("compare", "V9.5 vs V10"))


def render(view, no_auth, show_v2):
    file = "compare.html" if view == "compare" else "page.html"
    template = render_page(ROOT / file, "/muscle-activity", no_auth, show_v2=show_v2)
    links = []
    for key, label in TABS:
        active = ' aria-current="true"' if key == view else ""
        links.append(f'<a href="/muscle-activity/{key}"{active}>{label}</a>')
    timed = view == "v10.1"
    binary = timed or view == "v10"
    values = dict(
        tabs="".join(links), trials=DEFAULT_TRIALS, version="V10.1" if timed else "V10" if binary else "V9.5",
        api=view,
        runtime=10 if binary else 9, name="binary" if binary else "regression",
        revision="BINARY_REVISION 2" if timed else "BINARY_REVISION 1" if binary else "REGRESSION_REVISION 5",
        goal=("Whole holds and the first release after movement drive selection. "
              "Only the PSD scores reach firmware. " if timed else ""),
        ranking=("55% hold and release, 20% orientation, 8% pooled performance and 17% RMSE. "
                 "Extra loss applies if hold survival drops over 2 percentage points or coverage drops "
                 "over 1 point against the V10 settings on these validation files." if timed else
                 "RMSE plus a performance term weighted 70% toward orientation consistency and 30% toward pooled results."),
        timing_head=("<th>Hold &amp; release</th><th>Strong survival</th><th>Mid survival</th>"
                     "<th>Swipe on time</th><th>Soft coverage</th>" if timed else ""),
        description=(
            "Each score estimates active versus rest. A high score can also reflect light contraction."
            if binary else "Higher scores mean stronger evidence of local activation."
        ),
    )
    html = template.body.decode()
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", str(value))
    return HTMLResponse(html)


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

    def run_dir(run, binary=False, timed=False):
        if run == "reference":
            return TIMED_REF if timed else BINARY_REF if binary else ROOT / "reference"
        folder = state / (TIMED_RUNS if timed else BINARY_RUNS if binary else RUNS) / run
        if RUN_ID.fullmatch(run) and (folder / "report.json").exists():
            return folder
        raise HTTPException(404, "Unknown run")

    @app.get("/muscle-activity", response_class=HTMLResponse)
    @app.get("/muscle-activity/regression", response_class=HTMLResponse)
    @app.get("/muscle-activity/v9", response_class=HTMLResponse)
    def page():
        return render("v9", no_auth, show_v2)

    @app.get("/muscle-activity/binary", response_class=HTMLResponse)
    @app.get("/muscle-activity/v10", response_class=HTMLResponse)
    def binary_page():
        return render("v10", no_auth, show_v2)

    @app.get("/muscle-activity/v10.1", response_class=HTMLResponse)
    @app.get("/muscle-activity/v101", response_class=HTMLResponse)
    def timed_page():
        return render("v10.1", no_auth, show_v2)

    @app.get("/muscle-activity/compare", response_class=HTMLResponse)
    def comparison():
        return render("compare", no_auth, show_v2)

    def history(directory):
        return [
            p.parent.name for p in sorted((state / directory).glob("*/report.json"), reverse=True)
            if RUN_ID.fullmatch(p.parent.name)
        ] + ["reference"]

    def status(binary, timed=False):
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
        return dict(job=job, snapshot=latest, runs=history(TIMED_RUNS if timed else BINARY_RUNS if binary else RUNS),
                    default_trials=DEFAULT_TRIALS)

    binary_base = "/api/muscle-activity/v10"
    timed_base = "/api/muscle-activity/v10.1"
    paired = "/api/muscle-activity/compare"

    @app.get(base + "/status", dependencies=protected)
    def regression_status():
        return status(False)

    @app.get(binary_base + "/status", dependencies=protected)
    def binary_status():
        return status(True)

    @app.get(timed_base + "/status", dependencies=protected)
    def timed_status():
        return status(True, True)

    @app.get(paired + "/status", dependencies=protected)
    def paired_status():
        return dict(**status(False), binary_runs=history(BINARY_RUNS))

    @app.get(paired, dependencies=protected)
    def comparison_data(regression: str, binary: str):
        from .compare import pair

        try:
            return pair(run_dir(regression), run_dir(binary, True))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    for route, schema, prefix in ((base, MODEL_SCHEMA, ""), (binary_base, BINARY_SCHEMA, "binary-"),
                                  (timed_base, TIMED_SCHEMA, "timed-")):
        register_review(
            app, route, protected, state, snapshot, jobs, labels.load, SCHEMA, WORKER,
            ("run", "label", "train"), LocalDecision, trial_default=DEFAULT_TRIALS,
            snapshot_view=data.snapshot_view, job_schema=schema, job_prefix=prefix,
        )
    register_jobs(app, paired, protected, state, snapshot, jobs, MODEL_SCHEMA, WORKER,
                  ("run", "train"), trial_default=DEFAULT_TRIALS, job_prefix="pair-")

    @app.get(base + "/runs/{run}/{file}", dependencies=protected)
    def regression_artifact(run: str, file: str):
        return artifact(run, file, False)

    @app.get(binary_base + "/runs/{run}/{file}", dependencies=protected)
    def binary_artifact(run: str, file: str):
        return artifact(run, file, True)

    @app.get(timed_base + "/runs/{run}/{file}", dependencies=protected)
    def timed_artifact(run: str, file: str):
        return artifact(run, file, True, True)

    def artifact(run, file, binary, timed=False):
        folder = run_dir(run, binary, timed)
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
                validate(folder, binary=binary, timed=timed)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(409, "Incompatible activity header") from exc
        return FileResponse(
            folder / file,
            filename=file,
            headers={"Cache-Control": "no-store",
                     "X-LP-Activity-Pipeline": TIMED_SCHEMA if timed else BINARY_SCHEMA if binary else MODEL_SCHEMA},
        )
