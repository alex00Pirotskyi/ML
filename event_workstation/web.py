"""Self-hosted Uvicorn workstation; optional direct access on a trusted network."""
from __future__ import annotations
import argparse
from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit
import threading
import time
from typing import Literal

from fastapi import FastAPI, Depends, Header, HTTPException, Query
from fastapi.responses import HTMLResponse,FileResponse
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel,Field
import uvicorn

from .engine import State,ROOT,stats,next_event,inspect_event,clip,answer,undo,TRUTH_POLICY,IMPACT_POLICY,learning_baseline,learning_history,teacher_quality
from .jobs import Jobs
from .active import POLICY as ACTIVE_POLICY
from . import sessions,gold,verification,student_artifacts,zones

WEB=Path(__file__).resolve().parent/"index.html"

class Review(BaseModel):
    event_id:str=Field(min_length=64,max_length=64)
    decision:int
    evidence:bool=False
    shift:float|None=None
    request:str=Field(min_length=1,max_length=100)
    queue_reason:Literal["discovery","challenge","audit","inspection","other","representative","rare","verification"]="other"
    session_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")

class Session(BaseModel):
    event_id:str|None=Field(default=None,pattern="^[0-9a-f]{64}$")
    inspection:bool=False
    queue_reason:Literal["discovery","challenge","audit","inspection","other","representative","rare","verification"]="other"
    mode:Literal["smart","unknown","hard","audit","frozen_audit"]="smart"
    zoom:Literal[250,500,1000,3000]=500
    interval:Literal[0,10,25,50,100]=10
    show_labels:bool=False
    revealed:bool=False
    evidence_visible:bool=True
    seen:bool=False
    shift:float|None=Field(default=None,ge=-100,le=100,allow_inf_nan=False)

class NewSession(BaseModel):
    name:str=Field(min_length=1,max_length=80)

class GoldCurrent(BaseModel):
    preferred:str|None=Field(default=None,pattern="^[0-9a-f]{64}$")

class GoldAnswer(BaseModel):
    event_id:str=Field(pattern="^[0-9a-f]{64}$")
    decision:Literal[-1,0,1]
    shift:float|None=Field(default=None,ge=-100,le=100,allow_inf_nan=False)
    request:str=Field(min_length=1,max_length=100)

class GoldBatch(BaseModel):
    answers:list[GoldAnswer]=Field(min_length=1,max_length=128)

class GoldAdd(BaseModel):
    at:float=Field(ge=0,allow_inf_nan=False)
    request:str=Field(min_length=1,max_length=100)

class GoldFinish(BaseModel):
    defer:bool=False

class ZoneAnswer(BaseModel):
    task:str=Field(pattern=r"^\d+:\d+$")
    decision:Literal[-1,0,1]
    windows:list[tuple[int,int]]=Field(default_factory=list,max_length=128)
    request:str=Field(min_length=1,max_length=100)

class ZoneAdd(BaseModel):
    lo:int=Field(ge=0)
    hi:int=Field(ge=0)

class FrozenStart(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")
    allow_short:bool=False

class FrozenAnswer(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")
    event_id:str=Field(pattern="^[0-9a-f]{64}$")
    decision:Literal[-1,0,1]
    request:str=Field(min_length=1,max_length=100)

class FrozenAbort(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")

class SelfLearn(BaseModel):
    rounds:int=Field(default=3,ge=2,le=5)

class Train(BaseModel):
    confirm:bool=False
    selflearn:bool=False
    finger:float=Field(default=1.,gt=0,le=60)
    fist:float=Field(default=1.,gt=0,le=60)
    hand:float=Field(default=1.,gt=0,le=60)
    other:float=Field(default=1.,gt=0,le=60)

def create_app(st,token,autostart=True,*,no_auth=False):
    jobs=Jobs(st)
    mutex=threading.RLock()

    def ensure_policy():
        if not autostart or jobs.busy() or st.get("final_used") or verification.is_active(st):return
        if st.get("truth_policy")!=TRUTH_POLICY or st.get("active_policy")!=ACTIVE_POLICY or st.get("impact_policy")!=IMPACT_POLICY:
            # Don't endlessly retry a failing upgrade on browser polling.
            if jobs.status().get("status")=="failed":return
            jobs.start("teacher" if st.get("scan_complete") and st.get("round") else "initialize")
        elif st.get("scan_complete") and st.get("round"):
            # Lightweight import is delayed until the database is initialized.
            from .reference64 import needs_refresh
            if needs_refresh(st) and not (jobs.status().get("action")=="reference64" and jobs.status().get("status") in ("failed","interrupted")):
                jobs.start("reference64")

    @asynccontextmanager
    async def lifespan(app):
        if autostart and not jobs.busy():
            if not st.get("scan_complete") or not st.get("round"):
                if not st.get("final_used"):jobs.start("initialize")
            else:ensure_policy()
        yield

    app=FastAPI(title="Tap event workstation",lifespan=lifespan,
                docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(GZipMiddleware,minimum_size=1024)
    def auth(authorization:str=Header(default="")):
        if no_auth:
            return
        if not hmac.compare_digest(authorization.encode(),("Bearer "+token).encode()):
            raise HTTPException(401,"Invalid access token")
    protected=[Depends(auth)]
    def concurrent_review():
        return (st.get("scan_complete") and st.get("round") and st.get("truth_policy")==TRUTH_POLICY
                and st.get("active_policy")==ACTIVE_POLICY and st.get("impact_policy")==IMPACT_POLICY and not st.get("final_used")
                and jobs.status().get("action") in ("teacher","verify","reference64"))

    def writable(allow_teacher=False):
        if verification.is_active(st):raise HTTPException(409,"Finish or abort the frozen verification first")
        if jobs.busy() and not (allow_teacher and concurrent_review()):
            raise HTTPException(409,"A scan, student training or final evaluation is running; reviews are temporarily locked")
        if autostart and (st.get("truth_policy")!=TRUTH_POLICY or st.get("impact_policy")!=IMPACT_POLICY) and not st.get("final_used"):
            ensure_policy()
            raise HTTPException(409,"Expanding impact candidates and refreshing teacher")
        if st.get("final_used"):raise HTTPException(409,"Final evaluation frozen; no further tuning in this state")
    def start(action,settings=None):
        try:return jobs.start(action,settings)
        except RuntimeError as e:raise HTTPException(409,str(e)) from e

    @app.middleware("http")
    async def headers(request,call_next):
        r=await call_next(request)
        r.headers["Cache-Control"]="no-store"
        r.headers["X-Content-Type-Options"]="nosniff"
        r.headers["Referrer-Policy"]="no-referrer"
        r.headers["X-Frame-Options"]="DENY"
        return r

    @app.get("/",response_class=HTMLResponse)
    def index():
        html=WEB.read_text()
        if no_auth:
            html=html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/learning",dependencies=protected)
    def learning():
        # Snapshot the existing deployed round once, even if the user
        # upgrades between refreshes. Do not contend with a running fit.
        with mutex:
            if not jobs.busy():learning_baseline(st)
            return learning_history(st)

    @app.get("/api/teacher-quality",dependencies=protected)
    def quality():
        return teacher_quality(st)

    @app.get("/api/status",dependencies=protected)
    def status(session_id:str|None=Query(default=None,pattern="^[0-9a-f]{32}$")):
        with mutex:ensure_policy()
        own=None
        if session_id:
            rows=sessions.summaries(st,session_id)
            if not rows:raise HTTPException(404,"Session not found")
            own=rows[0]
        from .reference64 import status as reference_status
        from .selflearn import status as selflearn_status
        return dict(job=jobs.status(),stats=stats(st),latest=st.get("latest_student"),reference64=reference_status(st),selflearn=selflearn_status(st),
                    frozen=bool(st.get("final_used")),session=own,concurrent_review=bool(concurrent_review()),
                    verification=verification.summary(st))

    def valid_checkpoint(saved):
        if not saved:return saved
        if saved.get("event_id"):
            row=inspect_event(st,saved["event_id"])
            # A review may have committed just before the browser closed.
            # Never present a completed queue candidate as unfinished.
            if row is None or (row["human"] is not None and not saved.get("inspection")):
                saved=dict(saved,event_id=None,inspection=False,shift=None,
                           show_labels=False,revealed=False,seen=False)
        return saved

    @app.get("/api/sessions",dependencies=protected)
    def list_sessions():
        with mutex:sessions.migrate(st)
        return {"sessions":sessions.summaries(st)}

    def named_info(ident):
        rows=sessions.summaries(st,ident)
        if not rows:raise HTTPException(404,"Session not found")
        return {"session":rows[0],"checkpoint":valid_checkpoint(sessions.checkpoint(st,ident))}

    @app.post("/api/sessions",dependencies=protected)
    def new_session(body:NewSession):
        with mutex:
            sessions.migrate(st)
            try:ident=sessions.create(st,body.name,Session().model_dump())
            except ValueError as e:raise HTTPException(409,str(e)) from e
            return named_info(ident)

    @app.get("/api/sessions/{ident}",dependencies=protected)
    def resume_session(ident:str):
        return named_info(ident)

    @app.post("/api/sessions/{ident}/checkpoint",dependencies=protected)
    def named_checkpoint(ident:str,body:Session):
        with mutex:
            data=valid_checkpoint(body.model_dump())
            data["seen"]=bool(data["seen"] or data["show_labels"] or data["revealed"] or data["inspection"])
            try:data=sessions.save(st,ident,data)
            except KeyError as e:raise HTTPException(404,"Session not found") from e
            return {"session":data}

    # Compatibility endpoints for older clients, before named sessions
    # have been created. The browser now uses only the named APIs.
    @app.get("/api/session",dependencies=protected)
    def get_session():
        return {"session":valid_checkpoint(st.get("review_session"))}

    @app.post("/api/session",dependencies=protected)
    def save_session(body:Session):
        # One shared operator checkpoint per state directory. This is UI
        # metadata only; review answers remain independently transactional.
        with mutex:
            if sessions.summaries(st):raise HTTPException(409,"Select a named session first")
            data=body.model_dump()
            if data["event_id"]:
                row=inspect_event(st,data["event_id"])
                if row is None or (row["human"] is not None and not data["inspection"]):
                    data.update(event_id=None,inspection=False,shift=None,
                                show_labels=False,revealed=False,seen=False)
            data["seen"]=bool(data["seen"] or data["show_labels"] or data["revealed"] or data["inspection"])
            data["saved_at"]=time.time()
            st.set("review_session",data)
            return {"session":data}

    def gold_call(fn,*args):
        if verification.is_active(st):raise HTTPException(409,"Frozen verification is active")
        try:return fn(st,*args)
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/gold/{sid}/current",dependencies=protected)
    def gold_current(sid:str,body:GoldCurrent):
        with mutex:
            if st.get("final_used"):raise HTTPException(409,"Final evaluation frozen")
            return gold_call(gold.current,sid,body.preferred)

    @app.post("/api/gold/{sid}/block",dependencies=protected)
    def gold_block(sid:str):
        with mutex:
            if st.get("final_used"):raise HTTPException(409,"Final evaluation frozen")
            return {"block":gold_call(gold.new_block,sid)}

    @app.get("/api/gold/{sid}/prefetch",dependencies=protected)
    def gold_prefetch(sid:str):
        return {"sha":gold_call(gold.prefetch,sid)}

    @app.get("/api/gold/{sid}/waveform/{sha}",dependencies=protected)
    def gold_waveform(sid:str,sha:str):
        return gold_call(gold.waveform,sid,sha)

    @app.get("/api/gold/{sid}/plan/{ident}",dependencies=protected)
    def gold_metadata(sid:str,ident:str):
        return gold_call(gold.metadata,sid,ident)

    @app.post("/api/gold/{sid}/plan/{ident}/review",dependencies=protected)
    def gold_review(sid:str,ident:str,body:GoldBatch):
        with mutex:
            writable(allow_teacher=True)
            return gold_call(gold.batch,sid,ident,[v.model_dump() for v in body.answers])

    @app.post("/api/gold/{sid}/plan/{ident}/add",dependencies=protected)
    def gold_add(sid:str,ident:str,body:GoldAdd):
        with mutex:
            writable(allow_teacher=True)
            return gold_call(gold.add_tap,sid,ident,body.at,body.request)

    @app.post("/api/gold/{sid}/plan/{ident}/finish",dependencies=protected)
    def gold_finish(sid:str,ident:str,body:GoldFinish):
        with mutex:
            if st.get("final_used"):raise HTTPException(409,"Final evaluation frozen")
            return {"block":gold_call(gold.finish,sid,ident,body.defer)}

    def zone_call(fn,*args):
        try:return fn(st,*args)
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/zones/{sid}/current",dependencies=protected)
    def zone_current(sid:str):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.current,sid)

    @app.get("/api/zones/{sid}/{ident}/waveform",dependencies=protected)
    def zone_waveform(sid:str,ident:str):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.waveform,sid,ident)

    @app.post("/api/zones/{sid}/{ident}/answer",dependencies=protected)
    def zone_answer(sid:str,ident:str,body:ZoneAnswer):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.answer,sid,ident,body.task,body.decision,body.windows,body.request)

    @app.post("/api/zones/{sid}/{ident}/add",dependencies=protected)
    def zone_add(sid:str,ident:str,body:ZoneAdd):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.add,sid,ident,body.lo,body.hi)

    @app.post("/api/zones/{sid}/{ident}/undo",dependencies=protected)
    def zone_undo(sid:str,ident:str):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.undo,sid,ident)

    @app.post("/api/zones/{sid}/{ident}/finish",dependencies=protected)
    def zone_finish(sid:str,ident:str):
        with mutex:
            writable(allow_teacher=True)
            return zone_call(zones.finish,sid,ident)

    @app.get("/api/frozen/preview",dependencies=protected)
    def frozen_preview():
        return verification.preview(st)

    @app.post("/api/frozen/start",dependencies=protected)
    def frozen_start(body:FrozenStart):
        with mutex:
            if jobs.busy() or st.get("final_used"):raise HTTPException(409,"Finish the active job first")
            try:return verification.start(st,body.session_id,body.allow_short)
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.get("/api/frozen/next",dependencies=protected)
    def frozen_next(session_id:str=Query(pattern="^[0-9a-f]{32}$")):
        ident=verification.next_sample(st,session_id)
        if ident is None:return {"event":None}
        row=inspect_event(st,ident)
        if row is None:raise HTTPException(409,"Verification recording is unavailable")
        v=clip(st,row)
        # No predicted class, neighboring labels, role or seed evidence
        # leaves this endpoint. Pointer/rhythm are raw reference evidence.
        v.update(teacher=None,committee=None,pattern=None,seed=-1,auto=-1,role="blind",
                 source="blind",rhythm="",kind="blind",anchor=False,bounds=None,
                 annotations=[],recording_counts={},audit=True,frozen_audit=True,queue_reason="verification")
        v["annotation"]=dict(id=ident,label=-1,source="unresolved",reviewed=False,teacher=None,
                             role="blind",proposal="blind",t=0.,bounds=None)
        return {"event":v}

    @app.post("/api/frozen/answer",dependencies=protected)
    def frozen_answer(body:FrozenAnswer):
        with mutex:
            if jobs.busy() or st.get("final_used"):raise HTTPException(409,"Server job active")
            try:return verification.answer(st,body.session_id,body.event_id,body.decision,body.request)
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/frozen/abort",dependencies=protected)
    def frozen_abort(body:FrozenAbort):
        with mutex:
            try:return verification.abort(st,body.session_id)
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.get("/api/next",dependencies=protected)
    def get_next(mode:str=Query(default="smart",pattern="^(smart|unknown|hard|audit)$")):
        if verification.is_active(st):raise HTTPException(409,"Frozen verification is active")
        r,reason=next_event(st,mode,with_reason=True)
        return {"event":dict(clip(st,r),queue_reason=reason) if r is not None else None}

    @app.get("/api/event/{ident}",dependencies=protected)
    def get_event(ident:str):
        if verification.is_active(st):raise HTTPException(409,"Frozen verification is active")
        if len(ident)!=64:raise HTTPException(404,"Event not found")
        r=inspect_event(st,ident)
        if r is None:raise HTTPException(404,"Event not found in the development review set")
        return {"event":clip(st,r)}

    @app.post("/api/review",dependencies=protected)
    def review(body:Review):
        with mutex:
            writable(allow_teacher=True)
            try:answer(st,body.event_id,body.decision,body.evidence,body.shift,body.request,body.queue_reason,body.session_id)
            except ValueError as e:raise HTTPException(409,str(e)) from e
        return {"saved":True}

    @app.post("/api/undo",dependencies=protected)
    def review_undo(session_id:str|None=Query(default=None,pattern="^[0-9a-f]{32}$"),
                    file_sha:str|None=Query(default=None,pattern="^[0-9a-f]{64}$")):
        with mutex:
            writable(allow_teacher=True)
            try:return {"undone":undo(st,session_id,file_sha)}
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/initialize",dependencies=protected)
    def initialize():
        with mutex:
            writable()
            if st.get("scan_complete") and st.get("round"):raise HTTPException(409,"Already initialized")
            return start("initialize")

    @app.post("/api/teacher",dependencies=protected)
    def retrain():
        with mutex:
            writable()
            if not st.get("scan_complete"):raise HTTPException(409,"Initialize first")
            return start("teacher")

    @app.post("/api/reference64",dependencies=protected)
    def refresh_reference64():
        with mutex:
            writable()
            if not st.get("scan_complete") or not st.get("round"):raise HTTPException(409,"Initialize first")
            return start("reference64")

    @app.post("/api/verify",dependencies=protected)
    def verify():
        with mutex:
            writable()
            if not st.get("round"):raise HTTPException(409,"Train teacher first")
            return start("verify")

    @app.post("/api/selflearn",dependencies=protected)
    def run_selflearn(body:SelfLearn):
        with mutex:
            writable()
            if not st.get("scan_complete"):raise HTTPException(409,"Initialize first")
            return start("selflearn",body.model_dump())

    @app.post("/api/train",dependencies=protected)
    def run_train(body:Train):
        with mutex:
            writable()
            if not st.get("scan_complete") or not st.get("round"):raise HTTPException(409,"Initialize first")
            if not body.confirm:raise HTTPException(400,"Confirm that unresolved events remain excluded")
            if body.selflearn:
                from .selflearn import status as selflearn_status
                if not selflearn_status(st)["latest"]:raise HTTPException(409,"Run self-learning first")
            # A baseline from the conservative seeds and locked negatives
            # is useful even before the first human correction.
            action="train" if body.selflearn else "regression"
            return start(action,body.model_dump(exclude={"confirm"}))

    @app.get("/api/results",dependencies=protected)
    def results():
        id=st.get("latest_student")
        if not id:return {}
        out=st.path/"students"/id
        result=json.loads((out/"report.json").read_text())
        if (out/"final_report.json").exists():result["final"]=json.loads((out/"final_report.json").read_text())
        return result

    @app.get("/api/checkpoints",dependencies=protected)
    def checkpoints():
        reports=[]
        for f in sorted((st.path/"students").glob("*/report.json")):
            try:
                v=json.loads(f.read_text());m=v["winner"]["nominal"];p=v["winner"]["placement"]
                reports.append(dict(id=v["id"],review_revision=v.get("review_revision"),size=v["size_bytes"],
                    recall=m["recall"],stress=p["recall"],four=m["four_fraction"],
                    caps=v["winner"]["passes_caps"],ready=v.get("readiness",{}).get("passed"),
                    mining=v.get("mining"),scope=v.get("reference")))
            except (OSError,ValueError,KeyError):continue
        return {"checkpoints":reports}

    @app.get("/api/student-runs",dependencies=protected)
    def student_runs(run_id:str|None=None):
        try:return student_artifacts.runs(st,jobs,run_id)
        except ValueError as exc:raise HTTPException(404,str(exc)) from exc

    @app.get("/api/student-runs/{run_id}/files/{name:path}",dependencies=protected)
    def student_file(run_id:str,name:str):
        try:
            f=student_artifacts.artifact_path(st,run_id,name)
            if name in ("optuna_study.sqlite3","optuna_lgbm.db","optuna_xgb.db") and student_artifacts.read_json(f.parent/"training_status.json",{}).get("stage")!="complete":
                raise ValueError("Study is not complete")
        except ValueError as exc:raise HTTPException(404,str(exc)) from exc
        return FileResponse(f,filename=f.name)

    @app.get("/api/header",dependencies=protected)
    def header():
        id=st.get("latest_student")
        if not id:raise HTTPException(404,"No trained student")
        return FileResponse(st.path/"students"/id/"TAP_EVENT.h",filename="TAP_EVENT.h")

    @app.post("/api/final",dependencies=protected)
    def final(body:Train):
        with mutex:
            writable()
            if not body.confirm:raise HTTPException(400,"Explicit final freeze confirmation required")
            if not st.get("latest_student"):raise HTTPException(409,"Train first")
            return start("final")
    return app

def get_token(st):
    path=st.path/"access-token"
    if path.exists():
        os.chmod(path,0o600)
        return path.read_text().strip()
    tok=secrets.token_urlsafe(32)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:f.write(tok+"\n")
    return tok

LOOPBACK=("127.0.0.1","localhost","::1")

class LocalHostOnly:
    """Without a login token, answer only requests addressed to this computer.

    Blocks other web sites from reaching the workstation through DNS rebinding
    (a foreign host name that resolves to 127.0.0.1)."""
    def __init__(self,app,port):
        self.app=app;self.port=port
    async def __call__(self,scope,receive,send):
        if scope["type"] in ("http","websocket"):
            host=dict(scope.get("headers") or []).get(b"host",b"").decode("latin-1")
            try:name=urlsplit("//"+host).hostname if host else None
            except ValueError:name=None
            if name not in LOOPBACK:
                if scope["type"]=="http":
                    body=("Open the workstation at http://127.0.0.1:%d/ or http://localhost:%d/. "
                          "Behind a proxy, start it with --no-auth."%(self.port,self.port)).encode()
                    await send({"type":"http.response.start","status":421,
                                "headers":[(b"content-type",b"text/plain; charset=utf-8"),(b"content-length",str(len(body)).encode())]})
                    await send({"type":"http.response.body","body":body})
                return
        await self.app(scope,receive,send)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,default=ROOT/"event_workstation"/"state")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--host",default="127.0.0.1",help="Use 0.0.0.0 for direct network access")
    p.add_argument("--no-auth",action="store_true",help="Skip login on a trusted, firewall-restricted network")
    p.add_argument("--token",action="store_true",help="Ask for the access token even when listening on 127.0.0.1 only")
    p.add_argument("--no-init",action="store_true")
    p.add_argument("--legacy-ui",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    st=State(args.state)
    os.chmod(st.path,0o700)
    # Listening on this computer only: no token (other users of a shared
    # server can still reach 127.0.0.1; pass --token there).
    local_default=args.host in LOOPBACK and not args.no_auth and not args.token
    no_auth=args.no_auth or local_default
    tok="" if no_auth else get_token(st)
    shown="["+args.host+"]" if ":" in args.host else args.host
    print("\n"+("TAP EVENT WORKSTATION (legacy)" if args.legacy_ui else "V10 SELF-LEARNING")+"\nListening: http://"+shown+":"+str(args.port),flush=True)
    if args.host=="0.0.0.0":
        print("Chrome: http://<SERVER_IP>:"+str(args.port)+"/",flush=True)
        print("Restrict this HTTP port to your own trusted client; do not expose it publicly.",flush=True)
    if local_default:
        print("No login: only this computer can connect (use --token on a shared server).",flush=True)
    elif no_auth:
        print("WARNING: No login. Anyone who can reach this port can read data, edit labels and run training.",flush=True)
    else:
        print("Access token (keep private): "+tok,flush=True)
    if args.legacy_ui:
        app=create_app(st,tok,not args.no_init,no_auth=no_auth)
    else:
        from .simple_web import create_app as simple_app
        app=simple_app(st,tok,no_auth=no_auth)
    if local_default:app=LocalHostOnly(app,args.port)
    uvicorn.run(app,host=args.host,port=args.port)
if __name__=="__main__":main()
