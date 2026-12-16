"""Authenticated HTTP routes for the isolated TAP SCORE V2 workflow."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import tap_score_v2 as V
from .jobs import Jobs

WEB = Path(__file__).with_name("tap_score_v2.html")
STUDENT_RE = re.compile(r"^\d{8}-\d{6}-\d+$")
DOWNLOADS = {
    "TAP_EVENT.h", "report.json", "feature_schema.json",
    "model_info.json", "models.zip", "label_summary.json", "selected_features.json",
}


class SessionRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class GenerateRequest(BaseModel):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class ReviewRequest(BaseModel):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    run: str = Field(pattern=r"^\d{8}-\d{6}-[a-f0-9]{12}$")
    sha: str = Field(pattern=r"^[a-f0-9]{64}$")
    lo: int = Field(ge=0)
    hi: int = Field(ge=0)
    decision: int = Field(strict=True)
    positive: list[int] | None = None
    reason: str = "OTHER"
    mode: Literal["guided","audit","browse","manual","recheck"] = "browse"
    resolves: int | None = Field(default=None, strict=True, gt=0)
    request: str = Field(min_length=8, max_length=128)


class UndoRequest(BaseModel):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    revision: int | None = Field(default=None, strict=True, ge=0)


class TrainRequest(BaseModel):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    trials_per_family: int = Field(default=60, strict=True, ge=1, le=200)
    refresh_scores: bool = Field(default=False, strict=True)


class StopRequest(BaseModel):
    pid: int = Field(strict=True, gt=1)
    started: float = Field(gt=0, allow_inf_nan=False)


def register(app, st, protected, no_auth, *, tap_only=False):
    jobs = Jobs(st)

    @app.get("/tap-score-v2", response_class=HTMLResponse)
    def home():
        html = WEB.read_text(encoding="utf-8")
        if tap_only:
            html = re.sub(r"<nav .*?</nav>", "", html, count=1, flags=re.DOTALL)
        if no_auth:
            html = html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    if tap_only:
        app.add_api_route("/", home, methods=["GET"], response_class=HTMLResponse)

    @app.get("/api/tap-score-v2/status", dependencies=protected)
    def status(session_id: str | None = None):
        job = jobs.status()
        progress = V.read_json(V.root(st) / "progress.json", {})
        # Never display the previous scoring run's completed progress as
        # regression progress. The worker writes its own stage and count.
        if job.get("action") == "regression":
            progress = {}
            if job.get("status") == "running":
                active = st.get("active_student")
                training = {}
                if active and STUDENT_RE.fullmatch(str(active)):
                    training = V.read_json(st.path / "students" / active / "training_status.json", {})
                if training.get("updated", 0) >= job.get("started", float("inf")):
                    progress = dict(training, current=training.get("completed", 0), status="running")
                else:
                    progress = dict(stage="preparing", current=0, total=1, status="running")
                    scoring = V.read_json(V.root(st) / "progress.json", {})
                    if scoring.get("status") == "running":
                        progress = scoring
            elif job.get("status") == "complete":
                progress = dict(stage="complete", status="complete", current=1, total=1)
        latest = V._latest(st)
        score = None
        stale = False
        gate = None
        gate_error = None
        review_diagnostics = None
        if latest:
            try:
                full = V.manifest(st, latest["run"])
                score = {
                    key: full.get(key) for key in (
                        "run", "session_id", "review_revision", "created", "duration_s",
                        "development_recordings", "validation_recordings",
                        "score_recordings", "feature_count", "feature_policy",
                        "score_policy", "swipe_policy", "fold_policy", "queue",
                    )
                }
                if session_id and full.get("session_id") == session_id:
                    review_diagnostics = V.review_diagnostics(st, session_id, require_continuous=True)
                    try:
                        stale = review_diagnostics["scores_stale"]
                        gate = V.regression_training_gate(st, session_id, require_continuous=True)
                    except (ValueError, RuntimeError) as exc:
                        gate_error = str(exc)
                elif session_id:
                    gate_error = "Generate scores for this review session before training."
            except (ValueError, KeyError, OSError) as exc:
                gate_error = str(exc)

        student = None
        run = st.get("latest_student")
        if run and STUDENT_RE.fullmatch(str(run)):
            report = V.read_json(st.path / "students" / run / "report.json", {})
            from . import student as REG
            if (report.get("pipeline") == REG.REGRESSION_POLICY and session_id
                    and report.get("tap_score_v2_session")==session_id):
                winner = report.get("winner") or {}
                nominal = winner.get("nominal") or {}
                placement = winner.get("placement") or {}
                student = dict(
                    run=run, fold4_recall=nominal.get("recall"),
                    event_f1=nominal.get("event_f1_proxy"),
                    precision=nominal.get("event_precision_proxy"),
                    passes_caps=winner.get("passes_caps"),
                    features=report.get("feature_count"),
                    current=bool(score and (report.get("label_snapshot") or {}).get("run")==score["run"] and not stale),
                    placement_recall=placement.get("recall"),
                    peak_near_one=nominal.get("peak_near_one_fraction"),
                    observed_peak_support=nominal.get("four_fraction"),
                    strict_four_availability=nominal.get("strict_four_observed_availability"),
                    four_metric_mode=nominal.get("four_metric_mode"),
                    firmware_parity_verified=False,
                    bytes=winner.get("size_bytes", report.get("size_bytes")),
                    readiness=report.get("readiness"),
                    label_snapshot=report.get("label_snapshot"),
                    status=report.get("status"),
                    folder=str(st.path / "students" / run),
                )
        return dict(
            policy=V.POLICY, job=job, progress=progress, latest=latest, score=score,
            sessions=V.list_sessions(st), selected_session=session_id,
            scores_stale=stale, training_gate=gate, training_gate_error=gate_error,
            review_diagnostics=review_diagnostics,
            student=student, max_regression_trials=200,
        )

    @app.post("/api/tap-score-v2/sessions", dependencies=protected)
    def create_session(body: SessionRequest):
        try:
            return V.create_session(st, body.name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/tap-score-v2/generate", dependencies=protected)
    def generate(body: GenerateRequest):
        if jobs.busy():
            raise HTTPException(409, "Wait for the active workstation job to finish")
        try:
            with V.connect(st) as c:
                V._session(c, body.session_id)
            return jobs.start("tap_score_v2", {"session_id": body.session_id})
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/tap-score-v2/recordings", dependencies=protected)
    def get_recordings(run: str):
        try:
            return dict(recordings=V.recordings(st, run))
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/tap-score-v2/queue", dependencies=protected)
    def review_queue(session_id: str, run: str, mode: str = "guided", offset: int = 0):
        try:
            data = V.manifest(st, run)
            if (not data or data.get("session_id") != session_id or not data.get("queue")
                    or (V._latest(st) or {}).get("run") != run):
                raise ValueError("Generate current scores for this session before using the queue")
            reviews = V._all_reviews(st, session_id)
            if mode == "recheck":
                eligible = {r["sha"] for r in data["recordings"]
                            if r["fold"] in V.E.DEV and r["kind"] in V.E.POS}
                items = [dict(sha=r["sha"], peak=r["lo"], resolves=r["seq"], reason="recheck")
                         for r in reviews if r["decision"]==-1 and r["lo"]==r["hi"] and r["sha"] in eligible]
                return dict(total=len(items), remaining=len(items), items=items[max(0,offset):max(0,offset)+32])
            return V.tap_queue.pending(V._run_folder(st, run), reviews, mode,
                                       offset=max(0,offset))
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/tap-score-v2/plot/{sha}", dependencies=protected)
    def get_plot(sha: str, run: str, session_id: str):
        try:
            return V.plot(st, session_id, run, sha)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/tap-score-v2/review", dependencies=protected)
    def review(body: ReviewRequest):
        if jobs.busy():
            raise HTTPException(409, "Review is locked while scoring or training is running")
        try:
            data = V.manifest(st, body.run)
            row = next(
                (r for r in data["recordings"]
                 if r["sha"] == body.sha and r["fold"] in (1, 2, 3)
                 and r["kind"] in ("TAP", "SWIPE")),
                None,
            )
            if row is None:
                raise ValueError("Unknown development TAP/SWIPE recording")
            if body.hi >= int(row["rows"]):
                raise ValueError("Selected interval is outside the recording")
            positive = body.positive
            if positive is not None and len(positive) != 2:
                raise ValueError("Positive interval must contain start and end sample")
            return V.save_review(
                st, body.session_id, body.run, body.sha, int(row["rows"]),
                body.lo, body.hi, body.decision,
                positive, body.request, body.reason, body.mode, body.resolves,
            )
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/tap-score-v2/undo", dependencies=protected)
    def undo(body: UndoRequest):
        if jobs.busy():
            raise HTTPException(409, "Review is locked while scoring or training is running")
        try:
            return V.undo(st, body.session_id, body.revision)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/tap-score-v2/train", dependencies=protected)
    def train(body: TrainRequest):
        if jobs.busy():
            raise HTTPException(409, "Wait for the active workstation job to finish")
        try:
            options = {
                "tap_score_v2_session": body.session_id,
                "trials": body.trials_per_family,
            }
            if body.refresh_scores:
                info = V.review_diagnostics(st, body.session_id, require_continuous=True)
                if not (info.get("tap_yes") and info.get("swipe_yes") and info.get("hard_negative_kinds")):
                    raise ValueError("Confirm a TAP in each of TAP and SWIPE and include locked negatives first.")
                if info["scores_stale"]:
                    options["refresh_scores"] = True
            if not options.get("refresh_scores"):
                V.regression_training_gate(st, body.session_id, require_continuous=True)
            return jobs.start("regression", options)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/tap-score-v2/stop", dependencies=protected)
    def stop(body: StopRequest):
        try:
            return jobs.stop_regression(body.pid, body.started)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/tap-score-v2/models/{run}/{name}", dependencies=protected)
    def download(run: str, name: str):
        if not STUDENT_RE.fullmatch(run) or name not in DOWNLOADS:
            raise HTTPException(404, "Unknown model artifact")
        if jobs.busy():
            raise HTTPException(409, "Training is still running")
        if st.get("latest_student") != run:
            raise HTTPException(404, "This is not the latest completed model")
        folder = st.path / "students" / run
        report = V.read_json(folder / "report.json", {})
        from . import student as REG
        if report.get("pipeline") != REG.REGRESSION_POLICY:
            raise HTTPException(404, "Not a TAP SCORE V2 temporal regression model")
        path = folder / name
        if not path.is_file():
            raise HTTPException(404, "Artifact not found")
        return FileResponse(path, filename=name, headers={"Cache-Control": "no-store"})

    return jobs
