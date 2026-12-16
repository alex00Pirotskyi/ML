"""HTTP routes for the smart label check (TAP SCORE V2)."""
from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import smart_check as SC

WEB = Path(__file__).with_name("smart_check.html")


class Answer(BaseModel):
    key: str = Field(min_length=10, max_length=120)
    decision: int = Field(strict=True, ge=-1, le=1)
    request: str = Field(min_length=8, max_length=128)


class AnswersRequest(BaseModel):
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    run: str = Field(pattern=r"^\d{8}-\d{6}-[a-f0-9]{12}$")
    items: list[Answer] = Field(min_length=1, max_length=24)


def register(app, st, protected, no_auth, jobs):
    @app.get("/tap-score-v2/check", response_class=HTMLResponse)
    def home():
        html = WEB.read_text(encoding="utf-8")
        if no_auth:
            html = html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/tap-score-v2/check/status", dependencies=protected)
    def status(session_id: str):
        try:
            out = SC.status(st, session_id)
            out["locked"] = jobs.busy()
            return out
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/tap-score-v2/check/page", dependencies=protected)
    def page(session_id: str, mode: str = "verify", kind: str | None = None, group: str | None = None):
        if mode not in ("verify", "missed"):
            raise HTTPException(422, "mode must be verify or missed")
        if group is not None and (group not in SC.GROUP_NAME or kind not in ("TAP", "SWIPE")):
            raise HTTPException(422, "Unknown check group")
        try:
            return SC.page(st, session_id, mode, kind, group)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/tap-score-v2/check/answers", dependencies=protected)
    def answers(body: AnswersRequest):
        if jobs.busy():
            raise HTTPException(409, "Checking is locked while scoring or training is running")
        try:
            saved = SC.answer(st, body.session_id, body.run, [a.model_dump() for a in body.items])
            return dict(saved, status=SC.status(st, body.session_id))
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc
