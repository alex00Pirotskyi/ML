"""HTTP routes for V10 CHECK: prepare the V10 labels, check random samples, train.

No sessions and no TAP SCORE V2 dependency. The routes use the server's normal access check,
which is off when the workstation listens on this computer only (the default)."""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import v10_check as VC

WEB = Path(__file__).with_name("v10_check.html")
STUDENT_RE = re.compile(r"^\d{8}-\d{6}-\d+$")
DOWNLOADS = {"TAP_EVENT.h", "report.json", "feature_schema.json", "model_info.json", "models.zip"}
MAX_TRIALS = 200
RANK_FILES = {"TAP_EVENT.h", "model_info.json", "report.json", "feature_schema.json"}


def _worst_false(metrics):
    """Largest false activations per minute over the negative categories."""
    vals = [v.get("fp_min") for v in ((metrics or {}).get("by_kind") or {}).values() if v.get("fp_min") is not None]
    return max(vals) if vals else None


def _candidates(report):
    out = []
    for row in report.get("selected_models") or []:
        nominal, placement = row.get("nominal") or {}, row.get("placement") or {}
        worst = [x for x in (_worst_false(nominal), _worst_false(placement)) if x is not None]
        out.append(dict(rank=row.get("rank"), folder=row.get("folder"), trial=row.get("trial"), model=row.get("model"),
                        recall=nominal.get("recall"), placement_recall=placement.get("recall"),
                        double_both=nominal.get("double_both"), peak_near_one=nominal.get("peak_near_one_fraction"),
                        worst_false_per_min=max(worst) if worst else None,
                        passes_caps=row.get("passes_caps"), bytes=row.get("size_bytes", row.get("bytes")),
                        status=row.get("status")))
    return out


class Answer(BaseModel):
    key: str = Field(min_length=10, max_length=160)
    decision: int = Field(strict=True, ge=-1, le=1)
    request: str = Field(min_length=8, max_length=128)
    magnitude_mismatch: bool = False


class AnswersRequest(BaseModel):
    items: list[Answer] = Field(min_length=1, max_length=24)


class TrainRequest(BaseModel):
    trials: int = Field(default=60, strict=True, ge=1, le=MAX_TRIALS)
    budget_kib: int = Field(default=14, strict=True, ge=4, le=100)


class StopRequest(BaseModel):
    pid: int = Field(strict=True, gt=1)
    started: float = Field(gt=0, allow_inf_nan=False)


def _model(st):
    """The latest completed V10 CHECK model, if the latest model is one."""
    from . import student as REG
    run = st.get("latest_student")
    if not run or not STUDENT_RE.fullmatch(str(run)):
        return None
    report = VC.read_json(st.path / "students" / run / "report.json", {})
    if report.get("pipeline") != REG.V10_CHECK_POLICY:
        return None
    winner = report.get("winner") or {}
    nominal = winner.get("nominal") or {}
    placement = winner.get("placement") or {}
    folder = st.path / "students" / run
    by_kind = [dict(kind=k, recall=v.get("recall"), fp_min=v.get("fp_min"), events=v.get("ref"))
               for k, v in sorted((nominal.get("by_kind") or {}).items())]
    return dict(
        run=run, status=report.get("status"), readiness=report.get("readiness"),
        model=winner.get("model"), family=winner.get("family"), shape=winner.get("target_shape"),
        features=winner.get("feature_count"), bytes=winner.get("size_bytes", winner.get("bytes")),
        passes_caps=winner.get("passes_caps"),
        fold4_recall=nominal.get("recall"), placement_recall=placement.get("recall"),
        peak_near_one=nominal.get("peak_near_one_fraction"), observed_peak_support=nominal.get("four_fraction"),
        latency_p50_ms=nominal.get("latency_p50_ms"), by_kind=by_kind,
        check=report.get("v10_check"), folder=str(folder),
        downloads=sorted(n for n in DOWNLOADS if (folder / n).is_file()),
        budget_bytes=report.get("budget_bytes", 14 * 1024), trials_requested=(report.get("search") or {}).get("requested_trials"),
        trials_completed=(report.get("search") or {}).get("completed_trials"),
        candidates=_candidates(report),
    )


def register(app, st, protected, no_auth, jobs):
    @app.get("/v10-check", response_class=HTMLResponse)
    def home():
        html = WEB.read_text(encoding="utf-8")
        if no_auth:
            html = html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/v10-check/status", dependencies=protected)
    def status():
        job = jobs.status()
        try:
            check = VC.status(st)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            check = dict(prepared=False, error=str(exc), progress={})
        progress = {}
        action, running = job.get("action"), job.get("status") == "running"
        if action == "v10_check" and running:
            p = check.get("progress") or {}
            progress = p if p.get("status") == "running" else dict(stage="starting", current=0, total=1)
        elif action == "regression" and running:
            active = st.get("active_student")
            training = {}
            if active and STUDENT_RE.fullmatch(str(active)):
                training = VC.read_json(st.path / "students" / active / "training_status.json", {})
            if training.get("updated", 0) >= job.get("started", float("inf")):
                progress = dict(training, current=training.get("completed", 0))
            else:
                progress = dict(stage="preparing", current=0, total=1)
        return dict(check=check, job=job, progress=progress, model=_model(st), max_trials=MAX_TRIALS,
                    locked=bool(running))

    @app.post("/api/v10-check/prepare", dependencies=protected)
    def prepare():
        if jobs.busy():
            raise HTTPException(409, "Wait for the active workstation job to finish")
        if not st.get("scan_complete"):
            raise HTTPException(409, "Scan the recordings first on the V10 page")
        try:
            return jobs.start("v10_check", {})
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/v10-check/page", dependencies=protected)
    def page(kind: str | None = None, group: str | None = None):
        if group is not None and (group not in VC.GROUP_NAME or kind not in ("TAP", "SWIPE")):
            raise HTTPException(422, "Unknown check group")
        try:
            return VC.page(st, kind=kind, group=group)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v10-check/answers", dependencies=protected)
    def answers(body: AnswersRequest):
        if jobs.busy():
            raise HTTPException(409, "Checking is locked while V10 labels are prepared or a model is trained")
        try:
            saved = VC.save(st, [a.model_dump() for a in body.items])
            return dict(saved, status=VC.status(st))
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v10-check/undo", dependencies=protected)
    def undo():
        if jobs.busy():
            raise HTTPException(409, "Checking is locked while V10 labels are prepared or a model is trained")
        try:
            return dict(VC.undo(st), status=VC.status(st))
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v10-check/train", dependencies=protected)
    def train(body: TrainRequest):
        if jobs.busy():
            raise HTTPException(409, "Wait for the active workstation job to finish")
        try:
            s = VC.status(st)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        if not s.get("prepared"):
            raise HTTPException(409, "Prepare the V10 labels first")
        if not s.get("verified"):
            raise HTTPException(409, "Check the labels first: every group must be kept, left out or done")
        try:
            return jobs.start("regression", {"v10_check": True, "trials": body.trials, "budget_kib": body.budget_kib})
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v10-check/stop", dependencies=protected)
    def stop(body: StopRequest):
        try:
            return jobs.stop_regression(body.pid, body.started)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/v10-check/models/{run}/rank/{rank}/{name}", dependencies=protected)
    def download_rank(run: str, rank: int, name: str):
        if not STUDENT_RE.fullmatch(run) or name not in RANK_FILES or not 1 <= rank <= 99:
            raise HTTPException(404, "Unknown model file")
        if jobs.busy():
            raise HTTPException(409, "Training is still running")
        model = _model(st)
        if not model or model["run"] != run:
            raise HTTPException(404, "This is not the latest V10 CHECK model")
        path = st.path / "students" / run / f"rank_{rank:02d}" / name
        if not path.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(path, filename=f"rank{rank:02d}_{name}", headers={"Cache-Control": "no-store"})

    @app.get("/api/v10-check/models/{run}/{name}", dependencies=protected)
    def download(run: str, name: str):
        if not STUDENT_RE.fullmatch(run) or name not in DOWNLOADS:
            raise HTTPException(404, "Unknown model file")
        if jobs.busy():
            raise HTTPException(409, "Training is still running")
        model = _model(st)
        if not model or model["run"] != run:
            raise HTTPException(404, "This is not the latest V10 CHECK model")
        path = st.path / "students" / run / name
        if not path.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(path, filename=name, headers={"Cache-Control": "no-store"})
