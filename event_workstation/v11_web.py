"""V11 session and score-adjustment API."""
from pathlib import Path
from typing import Literal
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from . import v11 as V, student_artifacts as A

WEB=Path(__file__).with_name("v11.html")

class CreateSession(BaseModel):
    name:str|None=None

class Adjust(BaseModel):
    session_id:str
    sha:str
    revision:str
    scope:Literal["region","window"]
    delta:float
    lo:int=Field(ge=0)
    hi:int=Field(ge=0)
    request:str=Field(min_length=8,max_length=128)

class Undo(BaseModel):
    session_id:str|None=None
    run:str|None=None
    sha:str

class Train(BaseModel):
    session_id:str

# Retained only for clients that still have the previous V11 page open.
class Answer(BaseModel):
    run:str
    sha:str
    revision:str
    lo:int=Field(ge=0)
    hi:int=Field(ge=0)
    correct:bool
    point:int=Field(ge=0)
    request:str=Field(min_length=8,max_length=128)

class Point(BaseModel):
    run:str
    sha:str
    revision:str
    lo:int=Field(ge=0)
    hi:int=Field(ge=0)
    point:int=Field(ge=0)

def register(app,st,jobs,mutex,protected,no_auth):
    V.init(st)
    def editable():
        if jobs.busy():raise HTTPException(409,"Wait for the active TAP job to finish")
        if st.get("final_used"):raise HTTPException(409,"The final holdout is frozen")
        from . import verification
        if verification.is_active(st):raise HTTPException(409,"Finish or abort the previous frozen audit first")
    @app.get("/v11",response_class=HTMLResponse)
    def home():
        html=WEB.read_text()
        if no_auth:html=html.replace("const OPEN_ACCESS = false;","const OPEN_ACCESS = true;")
        return HTMLResponse(html)

    @app.get("/api/v11/status",dependencies=protected)
    def status(session_id:str|None=None):
        job=jobs.status()
        latest=V.latest(st)
        session=None;data=latest
        if session_id:
            try:
                session=V.session_info(st,session_id)
                data=V.manifest_for_run(st,session["run"])
            except (ValueError,OSError) as e:
                raise HTTPException(404,str(e)) from e
        report=None;training=None
        run=st.get("latest_v11_student")
        if run:
            path=st.path/"students"/run
            r=A.read_json(path/"report.json",{})
            if r.get("pipeline")==V.POLICY:
                report=dict(run=run,score_run=r.get("selflearn_run"),bytes=r.get("size_bytes"),
                            winner={"cv_f1":(r.get("winner") or {}).get("cv_f1")},
                            label_snapshot=r.get("label_snapshot"),
                            session_id=r.get("v11_session_id"),session_name=r.get("v11_session_name"),
                            adjustments=r.get("v11_adjustments"))
        if job.get("action")=="v11_train" and job.get("status")=="running":
            active=st.get("active_student")
            if active:training=A.read_json(st.path/"students"/active/"training_status.json",{})
        records=[];total=0
        if data:
            total=len(data["records"])
            records=[{k:r[k] for k in ("sha","path","group","policy","subtype","rows","positive","reviewed")}
                     for r in data["records"] if r["fold"] in V.DEV and r["policy"]!="negative"]
        with st.connect() as c:
            if session:
                reviewed=dict(c.execute("""SELECT sha,COUNT(*) FROM v11_adjustment
                    WHERE session_id=? AND undone IS NULL GROUP BY sha""",(session_id,)).fetchall())
            else:reviewed={}
        for r in records:r["adjustments"]=reviewed.get(r["sha"],0)
        return dict(policy=V.POLICY,job=job,progress=V.read(V.root(st)/"progress.json"),
                    run=data["run"] if data else None,latest_run=latest.get("run") if latest else None,
                    records=records,total=total,dataset=data.get("dataset") if data else None,
                    benchmark=data.get("benchmark") if data else None,
                    negative_diagnostics=data.get("negative_diagnostics") if data else None,
                    calibration=data.get("calibration") if data else None,
                    migrated_unmatched=data.get("migrated_unmatched") if data else None,
                    sessions=V.list_sessions(st),session=session,
                    adjustments=sum(reviewed.values()),model=report,training=training)

    @app.post("/api/v11/sessions",dependencies=protected)
    def create_session(body:CreateSession):
        with mutex:
            editable()
            try:return V.create_session(st,body.name)
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/v11/score",dependencies=protected)
    def score():
        with mutex:
            editable()
            try:return jobs.start("v11_score",{})
            except (RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/v11/train",dependencies=protected)
    def train(body:Train):
        with mutex:
            editable()
            try:
                V.session_info(st,body.session_id)
                return jobs.start("v11_train",{"session_id":body.session_id})
            except (RuntimeError,ValueError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.get("/api/v11/plot/{sha}",dependencies=protected)
    def plot(sha:str,session_id:str|None=None,run:str|None=None):
        try:
            if session_id:
                session=V.session_info(st,session_id)
                return V.view(st,session["run"],sha,session_id=session_id)
            if run:return V.view(st,run,sha)
            raise ValueError("Select a review session")
        except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/v11/adjust",dependencies=protected)
    def adjust(body:Adjust):
        with mutex:
            editable()
            try:
                return V.apply_adjustment(st,body.session_id,body.sha,body.revision,
                                          body.scope,body.delta,body.lo,body.hi,body.request)
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/v11/undo",dependencies=protected)
    def undo(body:Undo):
        with mutex:
            editable()
            try:
                if body.session_id:return V.undo_adjustment(st,body.session_id,body.sha)
                if body.run:return V.undo(st,body.run,body.sha)
                raise ValueError("Select a review session")
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    # Compatibility routes for the previous binary Correct/Wrong prototype.
    @app.post("/api/v11/proposal",dependencies=protected)
    def propose(body:Point):
        try:
            _,_,d,h,score,y,revision=V.locate(st,body.run,body.sha)
            if revision!=body.revision:raise ValueError("Recording changed; reload")
            area=next((r for r in V.regions(score,h,d["acc"],d.get("adjusted")) if r["lo"]==body.lo and r["hi"]==body.hi),None)
            if not area or area["label"]!=0:raise ValueError("Select a red area")
            return {"bounds":V.proposal(score,d["acc"],body.lo,body.hi,body.point)}
        except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.post("/api/v11/review",dependencies=protected)
    def review(body:Answer):
        with mutex:
            editable()
            try:return V.answer(st,**body.model_dump())
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e

    @app.get("/api/v11/models/{run}/{name}",dependencies=protected)
    def download(run:str,name:str):
        try:
            if name not in ("TAP_EVENT.h","models.zip","report.json","selected_features.json"):raise ValueError("Unknown model artifact")
            path=A.artifact_path(st,run,name)
            report=A.read_json(path.parent/"report.json",{})
            if report.get("pipeline")!=V.POLICY:raise ValueError("Not a V11 model")
            if A.read_json(path.parent/"training_status.json",{}).get("stage")!="complete":raise ValueError("Training not complete")
            return FileResponse(path,filename=name)
        except (ValueError,OSError) as e:raise HTTPException(404,str(e)) from e
