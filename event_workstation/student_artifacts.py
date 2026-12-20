"""Read-only, allowlisted browser access to student run artifacts."""
from __future__ import annotations
import json
import re

RUN_ID=re.compile(r"[0-9]{8}-[0-9]{6}-[0-9]{1,6}\Z")
ROOT_FILES={"TAP_EVENT.h","model.joblib","model_info.json","feature_schema.json",
            "report.json","progress.json","events.json","optuna_trials.json",
            "optuna_study.sqlite3","training_status.json","final_report.json","models.zip","label_summary.json","selected_features.json",
            "optuna_lgbm.db","optuna_xgb.db"}
RANK_FILES={"TAP_EVENT.h","model.joblib","model_info.json","feature_schema.json","report.json"}

def run_path(st,run_id):
    if not isinstance(run_id,str) or not RUN_ID.fullmatch(run_id):raise ValueError("Invalid run")
    root=st.path/"students"
    p=root/run_id
    if root.is_symlink() or p.is_symlink() or not p.is_dir():raise ValueError("Run not found")
    return p

def read_json(p,default):
    if p.is_symlink():return default
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return default

def artifact_path(st,run_id,name):
    p=run_path(st,run_id)
    parts=name.split("/")
    if len(parts)==1 and parts[0] in ROOT_FILES:
        f=p/parts[0]
    elif len(parts)==2 and re.fullmatch(r"rank_(0[1-9]|10)",parts[0]) and parts[1] in RANK_FILES:
        folder=p/parts[0]
        if folder.is_symlink() or not folder.is_dir():raise ValueError("File not found")
        f=folder/parts[1]
    else:raise ValueError("File not found")
    if f.is_symlink() or not f.is_file():raise ValueError("File not found")
    return f

def files(st,run_id):
    p=run_path(st,run_id)
    names=sorted(ROOT_FILES)
    for rank in range(1,11):
        names.extend(f"rank_{rank:02d}/{f}" for f in sorted(RANK_FILES))
    out=[]
    for name in names:
        try:
            f=artifact_path(st,run_id,name)
            # Do not distribute an actively written SQLite study.
            if name in ("optuna_study.sqlite3","optuna_lgbm.db","optuna_xgb.db") and read_json(p/"training_status.json",{}).get("stage")!="complete":
                continue
            out.append({"name":name,"bytes":f.stat().st_size})
        except (ValueError,OSError):continue
    return out

def _brief(row):
    m=row.get("nominal",{});s=row.get("placement",{})
    return {"rank":row.get("rank"),"trial":row.get("trial"),"folder":row.get("folder"),
            "name":row.get("model"),"bytes":row.get("size_bytes",row.get("bytes")),
            "cv_f1":row.get("cv_f1"),"f1":row.get("f1"),
            "recall":m.get("recall"),"stress":s.get("recall"),
            "four":m.get("four_fraction"),"stress_four":s.get("four_fraction"),
            "double":m.get("double_both"),"stress_double":s.get("double_both"),
            "caps":row.get("passes_caps"),"ready":row.get("readiness",{}).get("passed"),
            "finger":m.get("by_kind",{}).get("finger",{}).get("fp_min"),
            "fist":m.get("by_kind",{}).get("fist",{}).get("fp_min"),
            "hand":m.get("by_kind",{}).get("hand",{}).get("fp_min"),
            "skipped":row.get("skipped")}

def runs(st,jobs,requested=None):
    root=st.path/"students"
    active=st.get("active_student")
    latest=st.get("latest_student")
    job=jobs.status()
    running=job.get("action") in ("train","regression") and job.get("status")=="running"
    entries=[]
    if not root.is_symlink() and root.is_dir():
        for p in sorted(root.iterdir(),reverse=True):
            if not RUN_ID.fullmatch(p.name) or p.is_symlink() or not p.is_dir():continue
            stage=read_json(p/"training_status.json",{})
            if p.name==active and running:state="running"
            elif stage.get("stage")=="complete":state="complete"
            elif stage.get("stage")=="failed":state="failed"
            elif (p/"report.json").is_file() and not (p/"report.json").is_symlink():
                state="partial" if stage else "complete"
            else:state="interrupted"
            if p.name==active and job.get("action") in ("train","regression") and job.get("status") in ("failed","interrupted"):
                state=job["status"]
            entries.append({"id":p.name,"state":state})
    available={x["id"] for x in entries}
    chosen=requested if requested is not None else (active if active in available else latest if latest in available else entries[0]["id"] if entries else None)
    if chosen is not None and chosen not in available:raise ValueError("Run not found")
    detail=None
    if chosen:
        p=run_path(st,chosen)
        progress=read_json(p/"progress.json",[])
        report=read_json(p/"report.json",{})
        stage=read_json(p/"training_status.json",{})
        selected=report.get("selected_models",[])
        if not selected and report.get("winner"):
            selected=[dict(report["winner"],rank=1,folder=None,size_bytes=report.get("size_bytes"))]
        viable=[z for z in progress if z.get("nominal") and not z.get("skipped")]
        ordered=sorted(viable,key=lambda z:tuple(z.get("rank_key",[])),reverse=True)
        detail={"id":chosen,"path":str(p),"progress":stage,
                "state":next(x["state"] for x in entries if x["id"]==chosen),
                "trials":len(progress),"viable":len(viable),
                "best":_brief(ordered[0]) if ordered else None,
                "models":[_brief(z) for z in selected],
                "search":report.get("search"),"files":files(st,chosen)}
    return {"runs":entries,"selected":detail,"active":active,"latest":latest,
            "training":running,"job":{k:job.get(k) for k in ("action","status","error","log")}}
