"""Minimal, read-only inspection UI for the automatic V10 self-learning job.

The default server has no legacy review routes, sessions, teacher scheduler,
or automatic reference training. Only an explicit Start can launch a job.
"""
from __future__ import annotations
import hmac
import json
from pathlib import Path
import re
import threading

import numpy as np
from fastapi import FastAPI,Depends,Header,HTTPException,Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from typing import Literal
from fastapi.middleware.gzip import GZipMiddleware

from . import engine as E, selflearn as M, verification, selflearn_review as H
from .jobs import Jobs

WEB=Path(__file__).with_name("simple.html")
RUN_ID=re.compile(r"\d{8}-\d{6}-\d+")
SHA=re.compile(r"[a-f0-9]{64}")

class Start(BaseModel):
    session_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")
    name:str|None=Field(default=None,max_length=80)
    retrain:bool=False

class Cursor(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")
    run:str=Field(pattern=r"^\d{8}-\d{6}-\d+$")
    sha:str=Field(pattern="^[a-f0-9]{64}$")
    row_index:int=Field(ge=0)

class Review(Cursor):
    lo:int=Field(ge=0)
    hi:int=Field(ge=0)
    decision:Literal[-1,0,1]
    positive:list[tuple[int,int]]=Field(default_factory=list,max_length=1)
    request:str=Field(min_length=1,max_length=100)

class Undo(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")

def _folder(st,run):
    if not RUN_ID.fullmatch(run):raise ValueError("Invalid run ID")
    path=st.path/"selflearn"/run
    if not path.is_dir():raise ValueError("Unknown self-learning run")
    return path

def manifest(st,run):
    path=_folder(st,run)
    final=path/"manifest.json"
    partial=path/"manifest.partial.json"
    source=final if final.is_file() else partial
    if not source.is_file():return []
    # Inspection never exposes the held-out validation or final fold.
    return [r for r in json.loads(source.read_text()) if r["fold"] in E.DEV]

def plot_record(st,run,sha):
    if not SHA.fullmatch(sha):raise ValueError("Invalid recording ID")
    row=next((r for r in manifest(st,run) if r["sha"]==sha),None)
    if not row:raise ValueError("Recording is not available for development inspection")
    with np.load(_folder(st,run)/"labels"/(sha+".npz"),allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    df,_=E.read_df(E.data_path(row["path"]),sha)
    s=E.TS.signals(df)
    t=data["t"]
    if not np.array_equal(t,s["t"]) or not np.array_equal(data["timestamp"],s["ts"]):
        raise ValueError("Recording timestamps do not match saved labels")
    n=len(t)
    if any(data[k].shape!=(n,) for k in ("original","state","certainty","ml_prob","ml_prob_prev","disagreed")):
        raise ValueError("Invalid saved label shape")
    # Use the exact ACC bins from V10. Plot log power for visual legibility,
    # not as additional labeling or model features.
    acc=np.log1p(np.maximum(s["acc"][:,:,1:6].sum(2),0)).T
    emg=np.log1p(np.abs(s["emg"]).sum(2)).T
    initial=data.get("ml_prob_initial",data["ml_prob_prev"])
    _,reviews=H.snapshot(st)
    automatic=data.get("automatic_state",data["state"])
    state,human=H.apply(automatic,reviews.get(sha,[]))
    # Only unresolved automatic regions are mandatory candidates. Explicit
    # human UNSURE is already reviewed and is not queued again.
    pending=(state<0)&~human if row["kind"] in E.POS else np.zeros(n,bool)
    tasks=[dict(lo=int(a),hi=int(b)) for a,b in M.runs(pending)]
    def series(a):return np.round(np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.),5).tolist()
    return dict(record=row,t=t.tolist(),acc=series(acc),emg=series(emg),
        pointer=s["ptr"].tolist(),original=data["original"].tolist(),state=state.tolist(),
        automatic_state=automatic.tolist(),human=human.astype(int).tolist(),tasks=tasks,
        uncertain=data["disagreed"].astype(int).tolist(),certainty=series(data["certainty"]),
        initial=series(initial),prob=series(data["ml_prob"]),initial_available="ml_prob_initial" in data)

def create_app(st,token,*,no_auth=False):
    app=FastAPI(title="V10 self-learning",docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(GZipMiddleware,minimum_size=1024)
    jobs=Jobs(st);mutex=threading.RLock()
    def auth(authorization:str=Header(default="")):
        if not no_auth and not hmac.compare_digest(authorization.encode(),("Bearer "+token).encode()):
            raise HTTPException(401,"Invalid access token")
    protected=[Depends(auth)]

    @app.middleware("http")
    async def headers(request,call_next):
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["X-Frame-Options"]="DENY"
        response.headers["Referrer-Policy"]="no-referrer"
        return response

    @app.get("/",response_class=HTMLResponse)
    def home():
        html=WEB.read_text()
        if no_auth:html=html.replace("const OPEN_ACCESS = false;","const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/status",dependencies=protected)
    def status():
        result=M.status(st)
        job=jobs.status()
        current=result.get("progress") or {}
        latest=result.get("latest") or {}
        run=current.get("run") if job.get("action")=="selflearn" and job.get("status")=="running" else latest.get("run")
        available=0
        if run:
            try:available=len(manifest(st,run))
            except ValueError:run=None
        if not available and latest.get("run") and run!=latest["run"]:
            run=latest["run"]
            try:available=len(manifest(st,run))
            except ValueError:run=None
        return dict(job=job,progress=result["progress"],latest=result["latest"],plot_run=run,
                    available=available,frozen=bool(st.get("final_used")),sessions=H.list_sessions(st),
                    human_revision=st.get("selflearn_review_revision",0))

    @app.post("/api/start",dependencies=protected)
    def start(body:Start):
        with mutex:
            if st.get("final_used"):raise HTTPException(409,"Final fold is frozen")
            if verification.is_active(st):raise HTTPException(409,"An old frozen audit is active; finish or abort it before training")
            try:
                session=H.open_session(st,body.session_id,body.name)
                current=M.status(st)
                launched=False
                if not jobs.busy() and (body.retrain or not current.get("latest")):
                    jobs.start("selflearn",{"rounds":M.ROUNDS});launched=True
                return dict(session=session,started=launched,job=jobs.status())
            except (RuntimeError,ValueError,OSError) as e:raise HTTPException(409,str(e)) from e

    def checked_record(body):
        row=next((r for r in manifest(st,body.run) if r["sha"]==body.sha),None)
        if not row or not 0<=body.row_index<row["rows"]:raise ValueError("Unknown recording or row")
        return row

    @app.post("/api/checkpoint",dependencies=protected)
    def checkpoint(body:Cursor):
        try:
            checked_record(body);H.checkpoint(st,body.session_id,body.run,body.sha,body.row_index)
            return {"saved":True}
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/review",dependencies=protected)
    def review(body:Review):
        with mutex:
            if st.get("final_used") or verification.is_active(st):raise HTTPException(409,"Review is frozen")
            try:
                row=checked_record(body)
                H.save(st,body.session_id,body.run,row,row["rows"],body.lo,body.hi,body.decision,body.positive,body.request)
                return {"saved":True,"revision":st.get("selflearn_review_revision",0)}
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/undo",dependencies=protected)
    def undo(body:Undo):
        with mutex:
            if st.get("final_used") or verification.is_active(st):raise HTTPException(409,"Review is frozen")
            return {"cursor":H.undo(st,body.session_id)}

    @app.get("/api/recordings",dependencies=protected)
    def recordings(run:str=Query(pattern=r"^\d{8}-\d{6}-\d+$")):
        try:rows=manifest(st,run)
        except ValueError as e:raise HTTPException(404,str(e)) from e
        # The interesting recordings appear first, but every saved
        # development recording remains selectable.
        rows.sort(key=lambda r:(r["kind"] not in E.POS,-(r["recovered_tap_rows"]+r["removed_tap_rows"]+r["uncertain"]),r["path"]))
        return {"recordings":rows}

    @app.get("/api/plot/{sha}",dependencies=protected)
    def plot(sha:str,run:str=Query(pattern=r"^\d{8}-\d{6}-\d+$")):
        try:return plot_record(st,run,sha)
        except (ValueError,OSError,RuntimeError,KeyError) as e:raise HTTPException(409,str(e)) from e
    return app
