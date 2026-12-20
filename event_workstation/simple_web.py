"""V10 self-learning, human review and binary training endpoints."""
from __future__ import annotations
import hmac
import json
from pathlib import Path
import re
import threading

import numpy as np
from fastapi import FastAPI,Depends,Header,HTTPException,Query
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from typing import Literal
from fastapi.middleware.gzip import GZipMiddleware

from . import engine as E, selflearn as M, verification, selflearn_review as H, tap_contacts as C
from .jobs import Jobs
from .navigation import render_page

WEB=Path(__file__).with_name("simple.html")
RUN_ID=re.compile(r"\d{8}-\d{6}-\d+")
SHA=re.compile(r"[a-f0-9]{64}")

class Start(BaseModel):
    client_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")
    session_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")
    name:str|None=Field(default=None,max_length=80)
    retrain:bool=False

class Cursor(BaseModel):
    client_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")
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
    split:bool=False
    same_tap:bool=False

class Undo(BaseModel):
    client_id:str|None=Field(default=None,pattern="^[0-9a-f]{32}$")
    session_id:str=Field(pattern="^[0-9a-f]{32}$")

class Claim(BaseModel):
    session_id:str=Field(pattern="^[0-9a-f]{32}$")
    client_id:str=Field(pattern="^[0-9a-f]{32}$")
    run:str=Field(pattern=r"^\d{8}-\d{6}-\d+$")
    sha:str|None=Field(default=None,pattern="^[a-f0-9]{64}$")
    row_index:int|None=Field(default=None,ge=0)
    automatic:bool=True

class Lease(Claim):
    sha:str=Field(pattern="^[a-f0-9]{64}$")

class AutoLabel(Lease):
    decision:Literal[0,1]=1

class Train(Undo):
    run:str=Field(pattern=r"^\d{8}-\d{6}-\d+$")
    allow_unresolved:bool=False
    trials_per_family:int|None=Field(default=None,strict=True,ge=1,le=100000)
    budget_kib:int=Field(default=14,strict=True,ge=8,le=100)

class View(Undo):
    visible_samples:Literal[0,32,64,128,160,256,512,1024,2048]
    show_channels:bool=False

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

def review_dots(state,human,acc,prob,input_state,certainty,teacher=None,auto_accepted=None,boundary_ignored=None,*,strict=False):
    """Unresolved runs, all effective positive runs, and human rejections.

    Green markers include V10, self-learning and human TAPs. Ordinary
    background negatives are not rendered as thousands of red markers.
    """
    state=np.asarray(state);human=np.asarray(human,bool)
    strength=np.max(np.asarray(acc),axis=0)
    n=len(state)
    if any(len(v)!=n for v in (strength,prob,input_state,certainty,human)) or (teacher is not None and len(teacher)!=n):
        raise ValueError("Dot arrays must align with recording")
    auto_accepted=np.zeros(n,bool) if auto_accepted is None else np.asarray(auto_accepted,bool)
    if auto_accepted.shape!=(n,):raise ValueError("Automatic decisions must align with recording")
    boundary_ignored=np.zeros(n,bool) if boundary_ignored is None else np.asarray(boundary_ignored,bool)
    if boundary_ignored.shape!=(n,):raise ValueError("Boundary mask must align with recording")
    out=[]
    for value,mask,ignored in ((-1,(state<0)&~boundary_ignored,False),(-1,(state<0)&boundary_ignored,True),
                               (1,state==1,False),(0,(human|auto_accepted)&(state==0),False)):
        for a,b in M.runs(mask):
            a,b=int(a),int(b)
            peak=a+int(np.argmax(strength[a:b+1]))
            h=human[a:b+1]
            source="human" if h.all() else "mixed" if h.any() else "automatic"
            accepted=bool(value in (0,1) and np.any(auto_accepted[a:b+1]&~h))
            if accepted and source=="automatic":source="auto-accepted"
            dot=dict(lo=a,hi=b,row=peak,label=value,source=source,auto_accepted=accepted,
                boundary_ignored=ignored,review_required=bool(value==-1 and not ignored),
                score=float(prob[peak]),selflearn_score=float(prob[peak]),
                teacher_score=float(teacher[peak]) if teacher is not None else None,
                certainty=float(certainty[peak]),previous=int(input_state[peak]))
            dot["auto_eligible"]=bool(H.eligible_dot(dot,1,strict=strict))
            dot["auto_not_tap_eligible"]=bool(H.eligible_dot(dot,0))
            out.append(dot)
    return sorted(out,key=lambda d:(d["row"],d["label"]))

def plot_record(st,run,sha):
    if not SHA.fullmatch(sha):raise ValueError("Invalid recording ID")
    row=next((r for r in manifest(st,run) if r["sha"]==sha),None)
    if not row:raise ValueError("Recording is not available for development inspection")
    with np.load(_folder(st,run)/"labels"/(sha+".npz"),allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    meta=C.metadata(data)
    if meta is not None:
        revision,history=H.snapshot(st,run)
        view=C.project(data["automatic_state"],history.get(sha,[]),meta)
        for e in view.events:
            e["nearby"]=C.adjacent_tap(view,e,data["t"])
        def rounded(key):
            return np.round(data[key].astype(float),5).tolist()
        return dict(record=row,revision=revision,t=data["t"].tolist(),acc=rounded("contact_acc"),
                    emg=rounded("contact_emg"),pointer=data["contact_pointer"].tolist(),
                    original=data["original"].tolist(),state=view.state.tolist(),
                    initial=rounded("ml_prob_initial"),prob=rounded("ml_prob"),
                    boundary_ignored=view.ignored.astype(int).tolist(),events=view.events,
                    separators=view.separators,pending=[e["row"] for e in view.pending])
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
    _,reviews=H.snapshot(st,run)
    automatic=data.get("automatic_state",data["state"])
    history=reviews.get(sha,[])
    if row["kind"] in E.POS:
        state,human,boundary_ignored,boundary_promoted=H.effective_labels(automatic,history,data.get("ml_prob_initial"),data["ml_prob"],strict=row["kind"]=="SWIPE")
    else:
        state,human=H.apply(automatic,history)
        boundary_ignored=np.zeros(n,bool);boundary_promoted=boundary_ignored.copy()
    auto_accepted=boundary_promoted.copy()
    for z in history:
        if z.get("auto_batch"):auto_accepted[z["lo"]:z["hi"]+1]=True
    auto_accepted&=(state>=0)&~human
    # UNSURE is not a binary answer, even if a human already inspected it.
    pending=((state<0)&~boundary_ignored) if row["kind"] in E.POS else np.zeros(n,bool)
    tasks=[dict(lo=int(a),hi=int(b)) for a,b in M.runs(pending)]
    dots=review_dots(state,human,acc,data["ml_prob"],data.get("input_state",data["original"]),data["certainty"],data.get("ml_prob_initial"),auto_accepted,boundary_ignored,strict=row["kind"]=="SWIPE") if row["kind"] in E.POS else []
    def series(a):return np.round(np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.),5).tolist()
    return dict(record=row,t=t.tolist(),acc=series(acc),emg=series(emg),
        pointer=s["ptr"].tolist(),original=data["original"].tolist(),state=state.tolist(),
        automatic_state=automatic.tolist(),human=human.astype(int).tolist(),tasks=tasks,dots=dots,
        boundary_ignored=boundary_ignored.astype(int).tolist(),boundary_promoted=boundary_promoted.astype(int).tolist(),
        boundary_ignored_rows=int(boundary_ignored.sum()),boundary_promoted_rows=int(boundary_promoted.sum()),
        auto_eligible=sum(d["auto_eligible"] for d in dots),auto_threshold=H.STRICT_AUTO_TAP_THRESHOLD if row["kind"]=="SWIPE" else H.AUTO_TAP_THRESHOLD,
        auto_not_tap_eligible=sum(d["auto_not_tap_eligible"] for d in dots),auto_not_tap_threshold=H.AUTO_NOT_TAP_THRESHOLD,
        acc_max=series(acc.max(axis=0)),emg_max=series(emg.max(axis=0)),
        uncertain=data["disagreed"].astype(int).tolist(),certainty=series(data["certainty"]),
        initial=series(initial),prob=series(data["ml_prob"]),initial_available="ml_prob_initial" in data)

def create_app(st,token,*,no_auth=False,tap_only=False,models_dir:Path|None=None):
    """Use the contact workflow standalone or alongside the two electrode trainers."""
    if tap_only and models_dir is not None:
        raise ValueError("TAP-only mode cannot serve other trainers")
    binary=tap_only or models_dir is not None
    app=FastAPI(title="Gesture workstation",docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(GZipMiddleware,minimum_size=1024)
    jobs=Jobs(st);mutex=threading.RLock();gate_cache={}
    def gate():
        return M.review_state(st,gate_cache)
    def editable():
        if jobs.busy():raise HTTPException(409,"Wait for the active model job to complete")
        if st.get("final_used") or verification.is_active(st):raise HTTPException(409,"Review is frozen")
    def final_progress(job):
        if job.get("action")!="train" or job.get("status")!="running":return None
        from . import student_artifacts as A
        run=st.get("active_student")
        if not run:return None
        p=A.read_json(st.path/"students"/run/"training_status.json",{})
        # Avoid displaying the preceding run's progress during worker startup.
        return p if p and p.get("updated",0)>=job.get("started",0) else None
    def final_result():
        run=st.get("latest_student")
        if not run:return None
        from . import student_artifacts as A
        report=A.read_json(st.path/"students"/run/"report.json",{})
        if not report.get("selflearn_run") or report.get("pipeline")!=M.POLICY:return None
        return dict(id=run,folder=str(st.path/"students"/run),report=report)
    def auth(authorization:str=Header(default="")):
        if not hmac.compare_digest(authorization.encode(),("Bearer "+token).encode()):
            raise HTTPException(401,"Invalid access token")
    protected=[] if no_auth else [Depends(auth)]

    if binary:
        previous=M.status(st)["latest"]
        if previous and not previous.get("contacts"):
            raise ValueError("This directory contains a different workflow. Choose a separate directory for binary TAP reviews.")
        st.set("tap_contacts",C.POLICY)
    elif st.get("tap_contacts"):
        raise ValueError("Use --tap-only for this contact review directory")

    if not tap_only:
        from .fit_web import register as register_fit_check
        from .lp_activity_web import register as register_lp_activity
        register_fit_check(app, models_dir or st.path, protected, no_auth, show_v2=not binary)
        register_lp_activity(app, models_dir or st.path, protected, no_auth, show_v2=not binary)
    if not binary:
        from .tap_score_v2_web import register as register_tap_score_v2
        register_tap_score_v2(app, st, protected, no_auth)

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
        page=WEB.with_name("tap_review.html") if binary else WEB
        return render_page(page, "/" if models_dir is not None else None, no_auth)

    @app.get("/api/status",dependencies=protected)
    def status():
        result=M.status(st)
        job=jobs.status()
        latest=result.get("latest") or {}
        run=latest.get("run")
        available=len(manifest(st,run)) if run else 0
        with mutex:
            try:g=gate()
            except (ValueError,OSError,RuntimeError,KeyError) as e:g=dict(run=run,ready=False,error=str(e),pending=[])
        from . import binary_f1 as BF
        trials=BF.CONTACT_TRIALS if binary else BF.TRIALS_PER_FAMILY
        return dict(job=job,progress=result["progress"],latest=result["latest"],plot_run=run,
                    final_progress=final_progress(job),
                    final_config=dict(max_model_size_bytes=BF.MAX_MODEL_SIZE_BYTES,min_realistic_size=BF.MIN_REALISTIC_SIZE,
                        trials_per_family=trials,total_trials=trials*len(BF.T.MODEL_FAMILY_ORDER),
                        family_count=len(BF.T.MODEL_FAMILY_ORDER),max_trials_per_family=BF.MAX_TRIALS_PER_FAMILY),
                    available=available,frozen=bool(st.get("final_used")),sessions=H.list_sessions(st),
                    human_revision=st.get("selflearn_review_revision",0),gate=g,final=final_result(),
                    leases=H.leases(st,run) if run else [])

    # Read-only diagnostics; expensive final inference is cached separately
    # from review state and never holds the review/training mutex.
    comparison_mutex=threading.Lock()

    @app.get("/api/comparison/{run}",dependencies=protected)
    def comparison(run:str):
        from . import comparison as C
        try:
            with comparison_mutex:
                final=st.get("latest_student")
                return C.build(st,run,final_run=final)
        except (ValueError,RuntimeError,OSError,KeyError) as e:
            raise HTTPException(409,str(e)) from e

    @app.post("/api/start",dependencies=protected)
    def start(body:Start):
        with mutex:
            if st.get("final_used"):raise HTTPException(409,"Final fold is frozen")
            if verification.is_active(st):raise HTTPException(409,"An old frozen audit is active; finish or abort it before training")
            try:
                session=H.open_session(st,body.session_id,body.name,body.client_id)
                current=M.status(st)
                launched=False
                if body.retrain:
                    editable()
                    # A new learning round can use a partially reviewed
                    # dataset. The worker excludes state=-1 from fitting.
                    M.completed_round(st)
                    jobs.start("selflearn",{"rounds":M.ROUNDS});launched=True
                elif not jobs.busy() and not current.get("latest"):
                    jobs.start("selflearn",{"rounds":M.ROUNDS});launched=True
                latest=current.get("latest") or {}
                if session["cursor"] and session["cursor"]["run"]!=latest.get("run"):
                    session["cursor"]=None
                return dict(session=session,started=launched,job=jobs.status())
            except (RuntimeError,ValueError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/view",dependencies=protected)
    def save_view(body:View):
        try:return H.save_view(st,body.session_id,body.visible_samples,body.show_channels,body.client_id)
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/claim",dependencies=protected)
    def claim(body:Claim):
        with mutex:
            latest=M.status(st)["latest"] or {}
            if latest.get("run")!=body.run:raise HTTPException(409,"Open the latest completed learning round")
            try:
                rows={r["sha"]:r for r in manifest(st,body.run)}
                g=gate()
                pending={p["sha"]:p["first"] for p in g["pending"]}
                candidates=[]
                if body.sha:
                    if body.sha not in rows:raise ValueError("Unknown recording")
                    index=body.row_index if body.row_index is not None else pending.get(body.sha,0)
                    if index>=rows[body.sha]["rows"]:raise ValueError("Unknown recording row")
                    candidates.append((body.sha,index))
                if body.automatic:
                    candidates.extend((sha,index) for sha,index in pending.items() if sha!=body.sha)
                assigned=H.claim(st,body.session_id,body.client_id,body.run,candidates,release_empty=body.automatic and not body.sha)
                if assigned is None and not body.automatic:raise ValueError("This file is being reviewed on another device")
                return dict(assignment=assigned,gate=g,leases=H.leases(st,body.run))
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/heartbeat",dependencies=protected)
    def heartbeat(body:Lease):
        try:
            if (M.status(st)["latest"] or {}).get("run")!=body.run:raise ValueError("Learning round has changed")
            H.heartbeat(st,body.session_id,body.client_id,body.run,body.sha)
            return {"active":True}
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/release",dependencies=protected)
    def release(body:Lease):
        H.release(st,body.session_id,body.client_id,body.run,body.sha)
        return {"released":True}

    def checked_record(body):
        latest=M.status(st)["latest"] or {}
        if body.run!=latest.get("run"):raise ValueError("Open the latest completed learning round")
        row=next((r for r in manifest(st,body.run) if r["sha"]==body.sha),None)
        if not row or not 0<=body.row_index<row["rows"]:raise ValueError("Unknown recording or row")
        return row

    @app.post("/api/checkpoint",dependencies=protected)
    def checkpoint(body:Cursor):
        try:
            checked_record(body);H.checkpoint(st,body.session_id,body.run,body.sha,body.row_index,body.client_id)
            return {"saved":True}
        except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/review",dependencies=protected)
    def review(body:Review):
        with mutex:
            editable()
            try:
                row=checked_record(body)
                split=edge=None
                if (body.split or body.same_tap) and (not binary or body.decision!=-1 or body.split==body.same_tap):
                    raise ValueError("Choose one review action")
                if binary:
                    if not body.client_id or row["kind"] not in E.POS:raise ValueError("Reserve an editable recording")
                    with np.load(_folder(st,body.run)/"labels"/(body.sha+".npz"),allow_pickle=False) as data:
                        _,history=H.snapshot(st,body.run)
                        meta=C.metadata(data)
                        if meta is None:raise ValueError("Missing contact proposals")
                        view=C.project(data["automatic_state"],history.get(body.sha,[]),meta)
                        C.check_answer(view,data["t"],body.lo,body.hi,body.row_index,body.decision,body.positive)
                        if body.split:
                            split=C.split_at(view,body.lo,body.hi,body.row_index,data["contact_acc"].max(axis=0))
                        if body.same_tap:
                            event=next((e for e in view.events if (e["lo"],e["hi"])==(body.lo,body.hi)),None)
                            if event:edge=C.adjacent_tap(view,event,data["t"])
                            if edge is None:raise ValueError("No adjacent confirmed TAP")
                H.save(st,body.session_id,body.run,row,row["rows"],body.lo,body.hi,body.decision,body.positive,
                       body.request,body.client_id,contact_peak=body.row_index if binary else None,split=split,edge=edge)
                return {"saved":True,"revision":st.get("selflearn_review_revision",0),"gate":gate()}
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/auto-label",dependencies=protected)
    def auto_label(body:AutoLabel):
        if binary:raise HTTPException(409,"Review one contact at a time")
        with mutex:
            editable()
            try:
                if (M.status(st)["latest"] or {}).get("run")!=body.run:
                    raise ValueError("Open the latest completed learning round")
                H.heartbeat(st,body.session_id,body.client_id,body.run,body.sha)
                plot=plot_record(st,body.run,body.sha)
                result=H.save_auto(st,body.session_id,body.run,plot["record"],plot["dots"],body.client_id,body.decision)
                return dict(result,gate=gate(),revision=st.get("selflearn_review_revision",0))
            except (ValueError,RuntimeError,OSError,KeyError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/undo",dependencies=protected)
    def undo(body:Undo):
        with mutex:
            editable()
            try:
                latest=M.status(st)["latest"] or {}
                cursor=H.undo(st,body.session_id,body.client_id,latest.get("run"))
                return {"cursor":cursor,"gate":gate()}
            except ValueError as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/train",dependencies=protected)
    def train(body:Train):
        with mutex:
            editable()
            try:
                H.open_session(st,body.session_id)
                g=M.training_gate(st,gate_cache,allow_unresolved=body.allow_unresolved)
                if body.run!=g["run"]:raise RuntimeError("Open the latest completed learning round")
                settings={"selflearn":True,"confirm":True}
                if binary:settings["budget_kib"]=body.budget_kib
                if body.allow_unresolved:settings["allow_unresolved"]=True
                if body.trials_per_family is not None:settings["trials_per_family"]=body.trials_per_family
                return jobs.start("train",settings)
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.get("/api/models/{run}",dependencies=protected)
    def models(run:str):
        from . import student_artifacts as A
        try:
            file=A.artifact_path(st,run,"models.zip")
            report=A.read_json(file.parent/"report.json",{})
            if not report.get("selflearn_run") or report.get("pipeline")!=M.POLICY:raise ValueError("Train a fresh WL-free V10 model first")
            return FileResponse(file,filename="models.zip")
        except (ValueError,OSError) as e:raise HTTPException(404,str(e)) from e

    @app.get("/api/recordings",dependencies=protected)
    def recordings(run:str=Query(pattern=r"^\d{8}-\d{6}-\d+$")):
        try:rows=manifest(st,run)
        except ValueError as e:raise HTTPException(404,str(e)) from e
        # The interesting recordings appear first, but every saved
        # development recording remains selectable.
        with mutex:
            latest=M.status(st)["latest"] or {}
            pending={v["sha"]:v for v in gate()["pending"]} if latest.get("run")==run else {}
        for row in rows:
            row["remaining"]=pending.get(row["sha"],{}).get("rows",0)
        if binary:rows=[r for r in rows if r["kind"] in E.POS]
        rows.sort(key=lambda r:(not r["remaining"],r["kind"] not in E.POS,-r["remaining"],r["path"]))
        return {"recordings":rows}

    @app.get("/api/plot/{sha}",dependencies=protected)
    def plot(sha:str,run:str=Query(pattern=r"^\d{8}-\d{6}-\d+$")):
        try:return plot_record(st,run,sha)
        except (ValueError,OSError,RuntimeError,KeyError) as e:raise HTTPException(409,str(e)) from e
    return app
