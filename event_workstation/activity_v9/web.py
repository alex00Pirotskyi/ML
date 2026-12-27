"""Versioned model histories and one file split, snapshot, review journal and job lock."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from .. import lp_activity as lp
from ..navigation import render_page
from ..activity_v8.web import register_jobs, register_review, Decision
from . import ROOT, SCHEMA, DEFAULT_TRIALS, labels, data, versions

WORKER = "event_workstation.activity_v9.pipeline"
TABS = (("v12", "V12 · Hold stability"), ("v11.1", "V11.1 · Four zones"), ("v11", "V11 Regression"),
        ("v10.2", "V10.2 Binary · PSD Lite"), ("experimental", "Experimental · Zero baseline"),
        ("v10.1", "V10.1 Binary · Hold &amp; release"), ("v10", "V10 Binary"),
        ("v9", "V9.5 Regression"), ("compare", "V9.5 vs V10"))


def render(view, no_auth, show_v2):
    file = f"{view}.html" if view in ("compare", "experimental", "v11") else "page.html"
    if view in ("v11.1", "v12"):
        file = "v11.html"
    template = render_page(ROOT / file, "/muscle-activity", no_auth, show_v2=show_v2)
    links = []
    for key, label in TABS:
        active = ' aria-current="true"' if key == view else ""
        links.append(f'<a href="/muscle-activity/{key}"{active}>{label}</a>')
    spec = versions.BY_VIEW.get(view, versions.V95)
    timed, binary = spec.timed, spec.binary
    baseline = "V10.1" if spec.lite else "V10"
    values = dict(
        tabs="".join(links), trials=DEFAULT_TRIALS, version=spec.label,
        api=view, schema=spec.schema,
        runtime=10 if binary else 9, name="binary" if binary else "regression",
        revision=spec.revision,
        previous=baseline,
        validation=("V10.1 settings with the original 100 features" if spec.lite else "V10 settings in trial 1"),
        pool=("105 PSD candidates including the five PSD-based cload_lite features (rise10, fall10, range10, dev3 and xm)" if spec.lite
              else "100 PSD features including differences"),
        goal=("Whole holds and the first release after movement drive selection. "
              "Only the PSD scores reach firmware. " if timed else ""),
        ranking=("55% hold and release, 20% orientation, 8% pooled performance and 17% RMSE. "
                 "Extra loss applies if hold survival drops over 2 percentage points or coverage drops "
                 f"over 1 point against the {baseline} settings on these validation files." if timed else
                 "RMSE plus a performance term weighted 70% toward orientation consistency and 30% toward pooled results."),
        timing_head=("<th>Hold &amp; release</th><th>Strong survival</th><th>Mid survival</th>"
                     "<th>Swipe on time</th><th>Soft coverage</th>" if timed else ""),
        description=(
            "Each score estimates active versus rest. A high score can also reflect light contraction."
            if binary else "Higher scores mean stronger evidence of local activation."
        ),
    )
    html = template.body.decode()
    if file == "v11.html":
        stable = spec is versions.V12
        graded = stable or spec is versions.V111
        if stable:
            comparisons = (versions.V11, versions.V111, spec)
            heading = "V12 Regression · Hold stability"
            note = "V12 compares the V11.1 labels with refined labels. It penalizes gaps and large changes in the strongest score during holds. "
        elif graded:
            comparisons = (versions.V102, versions.V11, spec)
            heading = "V11.1 Regression · Four zones"
            note = ("The strongest channel is scored against the four intended effort zones. "
                    "Labels are adjusted only inside confirmed holds. ")
        else:
            comparisons = (versions.V95, versions.V102, spec)
            heading, note = "V11 Regression", ""
        columns = "".join(f"<th>{v.label}</th>" for v in comparisons)
        options = "".join(
            f"<option{' selected' if v is spec else ''}>{v.label}</option>" for v in comparisons
        )
        values.update(
            heading=heading,
            runtime=12 if stable else 11,
            pose_open=" open" if stable else "",
            stability=(ROOT / "stability.html").read_text().replace("{{columns}}", columns) if stable else "",
            stability_script=(ROOT / "stability.js").read_text() if stable else "",
            columns=columns,
            comparators=f"{comparisons[0].label} and {comparisons[1].label}",
            model_keys=",".join(f"'{v.view}'" for v in comparisons),
            bands=(ROOT / "effort.html").read_text().replace("{{zone_options}}", options) if graded else "",
            band_script=(ROOT / "effort.js").read_text() if graded else "",
            objective_note=note,
        )
    if file in ("experimental.html", "v11.html"):
        html = html.replace("{{training_css}}", (ROOT / "training.css").read_text())
        html = html.replace("{{training_js}}", (ROOT / "training.js").read_text())
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", str(value))
    return HTMLResponse(html)


class LocalDecision(Decision):
    faint: bool = False


def register(app, directory, protected, no_auth, jobs, show_v2):
    from ..lp_activity_web import RUN_ID

    state = Path(directory).resolve() / "lp_activity_v9"
    state.mkdir(exist_ok=True)

    def snapshot():
        s = lp.read_json(state / "latest.json", {})
        if s.get("schema") != SCHEMA:
            raise HTTPException(409, "Rebuild V9 labels first")
        root = state / "snapshots" / s["folder"]
        path = state / (s["queue_sha"] + ".json")
        return root, path, lp.read_json(path, []), s

    def run_dir(run, spec):
        if run == "reference" and spec is not versions.EXPERIMENTAL:
            return spec.reference
        folder = state / spec.runs / run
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

    @app.get("/muscle-activity/v10.2", response_class=HTMLResponse)
    @app.get("/muscle-activity/v102", response_class=HTMLResponse)
    def lite_page():
        return render("v10.2", no_auth, show_v2)

    @app.get("/muscle-activity/v11.1", response_class=HTMLResponse)
    def effort_page():
        return render("v11.1", no_auth, show_v2)

    @app.get("/muscle-activity/v12", response_class=HTMLResponse)
    def stability_page():
        return render("v12", no_auth, show_v2)

    @app.get("/muscle-activity/v11", response_class=HTMLResponse)
    def regression_page():
        return render("v11", no_auth, show_v2)

    @app.get("/muscle-activity/experimental", response_class=HTMLResponse)
    def experimental_page():
        return render("experimental", no_auth, show_v2)

    @app.get("/muscle-activity/compare", response_class=HTMLResponse)
    def comparison():
        return render("compare", no_auth, show_v2)

    def history(spec):
        directory = spec.runs
        has_reference = spec is not versions.EXPERIMENTAL and (spec.reference / "report.json").is_file()
        return [
            p.parent.name for p in sorted((state / directory).glob("*/report.json"), reverse=True)
            if RUN_ID.fullmatch(p.parent.name)
        ] + (["reference"] if has_reference else [])

    def status(spec):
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
        return dict(job=job, snapshot=latest, runs=history(spec),
                    default_trials=DEFAULT_TRIALS)

    paired = "/api/muscle-activity/compare"

    @app.get(paired + "/status", dependencies=protected)
    def paired_status():
        return dict(**status(versions.V95), binary_runs=history(versions.V10))

    @app.get(paired, dependencies=protected)
    def comparison_data(regression: str, binary: str):
        from .compare import pair

        try:
            return pair(run_dir(regression, versions.V95), run_dir(binary, versions.V10))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    def register_version(spec):
        route = "/api/muscle-activity/" + spec.view

        @app.get(route + "/status", dependencies=protected)
        def model_status():
            return status(spec)

        @app.get(route + "/runs/{run}/{file}", dependencies=protected)
        def model_artifact(run: str, file: str):
            return artifact(run, file, spec)

        if spec in (versions.EXPERIMENTAL, versions.V11, versions.V111, versions.V12):
            register_jobs(app, route, protected, state, snapshot, jobs, spec.schema, WORKER,
                          ("run", "train"), trial_default=DEFAULT_TRIALS, job_prefix=spec.prefix)
            return

        register_review(
            app, route, protected, state, snapshot, jobs, labels.load, SCHEMA, WORKER,
            ("run", "label", "train"), LocalDecision, trial_default=DEFAULT_TRIALS,
            snapshot_view=data.snapshot_view, job_schema=spec.schema, job_prefix=spec.prefix,
        )

    def artifact(run, file, spec):
        folder = run_dir(run, spec)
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
                if spec is versions.EXPERIMENTAL:
                    from .zero import validate as validate_pair
                    validate_pair(folder)
                else:
                    validate(folder, binary=spec.binary, timed=spec.timed, lite=spec.lite,
                             graded=spec is versions.V111, stable=spec is versions.V12)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise HTTPException(409, "Incompatible activity header") from exc
        return FileResponse(
            folder / file,
            filename=file,
            headers={"Cache-Control": "no-store",
                     "X-LP-Activity-Pipeline": spec.schema},
        )

    for spec in (*versions.ALL, versions.EXPERIMENTAL):
        register_version(spec)
    register_jobs(app, paired, protected, state, snapshot, jobs, versions.V95.schema, WORKER,
                  ("run", "train"), trial_default=DEFAULT_TRIALS, job_prefix="pair-")
