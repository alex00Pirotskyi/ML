"""V11 red/green review endpoints; uses the existing authenticated job lock."""
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from . import v11 as V, student_artifacts as A

WEB=Path(__file__).with_name("v11.html")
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

class Undo(BaseModel):
    run:str
    sha:str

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
    def status():
        data=V.latest(st)
        job=jobs.status()
        report=None;training=None
        run=st.get("latest_v11_student")
        if run:
            path=st.path/"students"/run
            r=A.read_json(path/"report.json",{})
            if r.get("pipeline")==V.POLICY:
                report=dict(run=run,score_run=r.get("selflearn_run"),bytes=r.get("size_bytes"),
                            winner={"cv_f1":(r.get("winner") or {}).get("cv_f1")},label_snapshot=r.get("label_snapshot"))
        if job.get("action")=="v11_train" and job.get("status")=="running":
            active=st.get("active_student")
            if active:training=A.read_json(st.path/"students"/active/"training_status.json",{})
        records=[];total=0
        if data:
            total=len(data["records"])
            records=[{k:r[k] for k in ("sha","path","group","policy","subtype","rows","positive","reviewed")}
                     for r in data["records"] if r["fold"] in V.DEV and r["policy"]!="negative"]
        with st.connect() as c:
            reviewed=dict(c.execute("SELECT sha,COUNT(*) FROM v11_review WHERE undone IS NULL GROUP BY sha").fetchall())
        for r in records:r["answers"]=reviewed.get(r["sha"],0)
        return dict(policy=V.POLICY,job=job,progress=V.read(V.root(st)/"progress.json"),
                    run=data["run"] if data else None,records=records,total=total,
                    dataset=data.get("dataset") if data else None,
                    benchmark=data.get("benchmark") if data else None,
                    negative_diagnostics=data.get("negative_diagnostics") if data else None,
                    calibration=data.get("calibration") if data else None,
                    migrated_unmatched=data.get("migrated_unmatched") if data else None,
                    reviews=sum(reviewed.values()),model=report,training=training)
    @app.post("/api/v11/score",dependencies=protected)
    def score():
        with mutex:
            editable()
            try:return jobs.start("v11_score",{})
            except (RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e
    @app.post("/api/v11/train",dependencies=protected)
    def train():
        with mutex:
            editable()
            if not V.latest(st):raise HTTPException(409,"Generate TAP scores first")
            try:return jobs.start("v11_train",{})
            except (RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e
    @app.get("/api/v11/plot/{sha}",dependencies=protected)
    def plot(sha:str,run:str):
        try:return V.view(st,run,sha)
        except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e
    @app.post("/api/v11/proposal",dependencies=protected)
    def propose(body:Point):
        try:
            _,_,d,h,score,y,revision=V.locate(st,body.run,body.sha)
            if revision!=body.revision:raise ValueError("Recording changed; reload")
            area=next((r for r in V.regions(score,h,d["acc"]) if r["lo"]==body.lo and r["hi"]==body.hi),None)
            if not area or area["label"]!=0:raise ValueError("Select a red area")
            return {"bounds":V.proposal(score,d["acc"],body.lo,body.hi,body.point)}
        except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e
    @app.post("/api/v11/review",dependencies=protected)
    def review(body:Answer):
        with mutex:
            editable()
            try:return V.answer(st,**body.model_dump())
            except (ValueError,RuntimeError,OSError) as e:raise HTTPException(409,str(e)) from e
    @app.post("/api/v11/undo",dependencies=protected)
    def undo(body:Undo):
        with mutex:
            editable()
            try:return V.undo(st,body.run,body.sha)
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
