"""Three-channel, per-electrode muscle-activity regression.

The V3 teacher supplies continuous REST / ACTIVE / OFF / UNKNOWN scores.
The student learns ACTIVE / (ACTIVE + REST) per channel. OFF and UNKNOWN
reduce confidence; they are never silently relabeled as zero activity.

Inputs are standard firmware p_core features plus the exact relative
cload_lite feature family. The student itself is causal; the offline teacher
is weak supervision only. A subject-held-out fold is reserved for evaluation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"DATA"/"DATA_LONG_PRESS"
MAX_BYTES=4096
TRIALS=int(os.environ.get("LP_ACTIVITY_TRIALS","1300"))
MAX_TRIALS=100000
LABEL_VERSION=1
PIPELINE="lp-activity-v1"
MIN_CHANNEL_CONFIDENCE=.25
SAMPLE_BIN_MS=100.
MAX_ROWS_PER_RECORDING=512
OUTPUT_NAMES=("CH1_ACTIVITY","CH2_ACTIVITY","CH3_ACTIVITY")
KINDS=("CONNECTED","DISCONNECTED","LOOSE","NOTHING","TABLE",
       "MID_LONG_PRESS","SOFT_LONG_PRESS","STRONG_LONG_PRESS","LONG_PRESS",
       "DRAG_AND_DROP","TAP","SWIPE")
ARTIFACTS=("LP_ACTIVITY.h","report.json","model.pkl","model_info.json",
           "feature_schema.json","rfe_report.json")


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(tmp,path)


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def run_id():
    return time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:12]


def source_files(data=DATA):
    for kind in KINDS:
        folder=Path(data)/kind
        if folder.is_dir():
            for path in sorted(folder.rglob("*.csv.gz")):
                if path.is_file():yield kind,path


def source_bytes(path):
    raw=Path(path).read_bytes()
    return gzip.decompress(raw) if str(path).endswith(".gz") else raw


def _time_ms(df):
    if "Timestamp" in df:
        t=pd.to_numeric(df["Timestamp"],errors="coerce").to_numpy(np.float64)
    elif "MonotonicTimeUs" in df:
        t=pd.to_numeric(df["MonotonicTimeUs"],errors="coerce").to_numpy(np.float64)*.001
    else:
        raise ValueError("Recording has no Timestamp or MonotonicTimeUs")
    if len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid or non-monotonic recording timestamps")
    return t


def sample_indices(t):
    """One middle observation per 100 ms bin, capped without target-based selection."""
    t=np.asarray(t,np.float64)
    if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid sampling timestamps")
    bins=np.floor((t-t[0])/SAMPLE_BIN_MS).astype(np.int64)
    starts=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1]
    ends=np.r_[starts[1:],len(t)]
    idx=starts+(ends-starts)//2
    if len(idx)>MAX_ROWS_PER_RECORDING:
        idx=idx[np.linspace(0,len(idx)-1,MAX_ROWS_PER_RECORDING,dtype=np.int64)]
    return idx.astype(np.int64)


def features(df,rel):
    """Use the standard base extractor and recompute the firmware Lean-lite history."""
    import build_tap_f1_dataset as B
    import tap_f1_features as F
    import tap_f1_augment as AUG
    sys.path.insert(0,str(ROOT/"research"/"gesture"))
    import generate_lean8_features as G
    raw=[c for c in df.columns if c.startswith("p_core->")]
    required=set(G.PSD_NOW)|{f"p_core->{kind}[CH{ch}]" for ch in (1,2,3) for kind in AUG.WL_KINDS}
    missing=sorted(required-set(raw))
    if missing:
        raise ValueError("Muscle activity requires WL and instantaneous EMG PSD for Lean-lite: "+str(missing[:6]))
    previous=os.environ.get("TAP_F1_COMPUTE_FRAMES")
    try:
        os.environ["TAP_F1_COMPUTE_FRAMES"]="1"
        x,cols=B.base_fields(df,str(rel),lite=True,aug=False)
    finally:
        if previous is None:os.environ.pop("TAP_F1_COMPUTE_FRAMES",None)
        else:os.environ["TAP_F1_COMPUTE_FRAMES"]=previous
    if not set(F.LITE_COLUMNS).issubset(cols):
        raise ValueError("Standard cload_lite feature extraction did not produce all 15 relative features")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite standard firmware feature")
    return np.asarray(x,np.float32),list(cols)


def activity_targets(labels):
    """Return per-channel conditional activity score and confidence weight.

    activity = ACTIVE / (ACTIVE + REST)
    weight = ACTIVE + REST
    OFF / UNKNOWN never become a fabricated zero-activity target.
    """
    names=lambda kind:[f"lp_{kind}_ch{ch}" for ch in (1,2,3)]
    rest=labels[names("resting")].to_numpy(np.float32)
    active=labels[names("high_activity")].to_numpy(np.float32)
    off=labels[names("disconnection")].to_numpy(np.float32)
    unknown=labels[names("unknown")].to_numpy(np.float32)
    if not (rest.shape==active.shape==off.shape==unknown.shape) or rest.ndim!=2 or rest.shape[1]!=3:
        raise ValueError("Expected three per-channel REST/ACTIVE/OFF/UNKNOWN targets")
    if not all(np.isfinite(x).all() for x in (rest,active,off,unknown)):
        raise ValueError("Nonfinite LP teacher output")
    rest=np.clip(rest,0,1);active=np.clip(active,0,1)
    confidence=np.clip(rest+active,0,1)
    known=(confidence>=MIN_CHANNEL_CONFIDENCE)&(off<.75)&(unknown<.75)
    y=np.full(confidence.shape,-1,np.float32)
    y[known]=active[known]/np.maximum(confidence[known],1e-6)
    w=np.where(known,confidence,0).astype(np.float32)
    return np.clip(y, -1, 1),w,confidence


def assign_subject_folds(records):
    """All recordings from a participant stay in one of five folds."""
    users=[str(r["user"]) for r in records]
    unique=sorted(set(users))
    if len(unique)<5:
        raise ValueError(f"Need at least five identifiable participants; found {len(unique)}")
    splitter=GroupKFold(n_splits=5)
    for fold,(_,test) in enumerate(splitter.split(np.zeros(len(records)),groups=users)):
        for i in test:records[int(i)]["fold"]=int(fold)
    for user in unique:
        folds={r["fold"] for r in records if r["user"]==user}
        if len(folds)!=1:raise AssertionError("Participant leaked across folds")
    return records


def _label_teacher(progress,data):
    import lp_v3_labeler as L
    import lp_v3_teacher as V
    progress(stage="Train cross-fitted contact teacher",current=0,total=1)
    full,subject_models,known_scores,reference,quality=L.train_contact_quality(data)
    return L,V,full,subject_models,known_scores,reference,quality


def _contact_scores(L,src,kind,df,full,subject_models,known_scores):
    key=str(src)
    if key in known_scores:return np.asarray(known_scores[key],np.float64)
    if len(df)<250:return np.full(3,.55,np.float64)
    rec=L.record(src,kind)
    if rec is None:return np.full(3,.55,np.float64)
    user=L.normalize_person(df["User"].iloc[0] if "User" in df else None,src.name)
    model=subject_models.get(user,full)
    X=np.asarray([r["feat"] for r in rec["ch"]],np.float64)
    return np.asarray(model.predict_proba(X)[:,1],np.float64)


def auto_label(state,data=DATA,progress=lambda **kw:None):
    """Create separate, deduplicated V3-derived activity targets and standard features."""
    state=Path(state);data=Path(data);run=run_id()
    folder=state/"labels"/run;folder.mkdir(parents=True,exist_ok=True)
    files=list(source_files(data))
    if not files:raise ValueError("No DATA_LONG_PRESS recordings found")
    L,V,full,subject_models,known_scores,reference,quality=_label_teacher(progress,data)
    entries=[];duplicates=[];conflicts=[];failed=[];seen={}
    for i,(kind,src) in enumerate(files,1):
        progress(stage="V3 activity auto-label",current=i-1,total=len(files),file=src.name)
        try:
            raw=source_bytes(src);sha=hashlib.sha256(raw).hexdigest()
            if sha in seen:
                previous=seen[sha]
                if previous["kind"]!=kind:
                    previous["conflict"]=True
                    conflicts.append(dict(sha=sha,first=previous["path"],second=str(src.relative_to(data)),
                                          groups=[previous["kind"],kind]))
                else:
                    duplicates.append(dict(path=str(src.relative_to(data)),same_as=previous["path"]))
                continue
            df=pd.read_csv(src,compression="gzip",low_memory=False)
            t=_time_ms(df)
            rel=Path("DATA_LONG_PRESS")/kind/src.name
            x,cols=features(df,rel)
            contact=_contact_scores(L,src,kind,df,full,subject_models,known_scores)
            labels,stats=L.label_recording(df,contact_prob=contact,
                good_reference_wl=reference,psd_mode="auto",context=kind)
            y,w,confidence=activity_targets(labels)
            ix=sample_indices(t)
            y=y[ix];w=w[ix];confidence=confidence[ix]
            row=dict(sha=sha,path=str(src.relative_to(data)),kind=kind,
                     user=L.normalize_person(df["User"].iloc[0] if "User" in df else None,src.name),
                     rows=int(len(df)),samples=int(len(ix)),teacher_contact=list(map(float,contact)),
                     coverage=np.mean(y>=0,axis=0).astype(float).tolist(),
                     labeled_samples=int(np.sum(np.any(y>=0,axis=1))),
                     complete_samples=int(np.sum(np.all(y>=0,axis=1))),
                     complete_fraction=float(np.mean(np.all(y>=0,axis=1))),
                     mean_activity=[float(np.mean(y[y[:,ch]>=0,ch])) if np.any(y[:,ch]>=0) else None for ch in range(3)],
                     mean_confidence=np.mean(confidence,axis=0).astype(float).tolist())
            np.savez_compressed(folder/(sha+".npz"),x=x[ix],cols=np.asarray(cols,dtype=str),
                                y=y,w=w,t=(t[ix]-t[0]).astype(np.float32),
                                confidence=confidence,
                                unknown=labels[[f"lp_unknown_ch{c}" for c in (1,2,3)]].to_numpy(np.float32)[ix],
                                off=labels[[f"lp_disconnection_ch{c}" for c in (1,2,3)]].to_numpy(np.float32)[ix])
            entries.append(row);seen[sha]=row
        except Exception as exc:
            failed.append(dict(path=str(src.relative_to(data)),error=f"{type(exc).__name__}: {exc}"[:300]))
            print("LP_ACTIVITY_SKIP",src.name,type(exc).__name__,str(exc)[:240],flush=True)
        if i%25==0 or i==len(files):
            progress(stage="V3 activity auto-label",current=i,total=len(files),labeled=len(entries),failed=len(failed))
    entries=[r for r in entries if not r.get("conflict")]
    if not entries:raise ValueError("No usable LP activity recordings were labeled")
    assign_subject_folds(entries)
    groups={}
    for kind in KINDS:
        rows=[r for r in entries if r["kind"]==kind]
        if rows:
            groups[kind]=dict(recordings=len(rows),complete_fraction=float(np.mean([r["complete_fraction"] for r in rows])),
                channel_coverage=[float(np.mean([r["coverage"][c] for r in rows])) for c in range(3)])
    fold_summary={}
    for fold in range(5):
        rows=[r for r in entries if r["fold"]==fold]
        fold_summary[str(fold)]=dict(recordings=len(rows),participants=len(set(r["user"] for r in rows)),
                                     complete_samples=sum(r["complete_samples"] for r in rows))
    manifest=dict(version=LABEL_VERSION,pipeline=PIPELINE,run=run,teacher_version=V.VERSION,
        source_files=len(files),recordings=entries,duplicates=duplicates,conflicts=conflicts,failed=failed,
        groups=groups,folds=fold_summary,participants=len(set(r["user"] for r in entries)),
        labeled_samples=sum(r["labeled_samples"] for r in entries),
        complete_samples=sum(r["complete_samples"] for r in entries),
        contact_teacher=quality,reference_wl=reference,minimum_channel_confidence=MIN_CHANNEL_CONFIDENCE,
        sampling_ms=SAMPLE_BIN_MS,max_rows_per_recording=MAX_ROWS_PER_RECORDING,
        note="V3 offline silver labels; model inputs are causal. Activity is ACTIVE/(ACTIVE+REST), not calibrated force.")
    atomic_json(folder/"manifest.json",manifest)
    atomic_json(state/"latest_labels.json",manifest)
    progress(stage="V3 activity auto-label",current=len(files),total=len(files),labeled=len(entries))
    return manifest


def dataset(state,manifest):
    if manifest.get("version")!=LABEL_VERSION or manifest.get("pipeline")!=PIPELINE:
        raise ValueError("Run V3 activity Auto-label again; incompatible label manifest")
    folder=Path(state)/"labels"/manifest["run"];records=manifest["recordings"]
    schemas=[]
    for r in records:
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:schemas.append(z["cols"].tolist())
    common=set(schemas[0]).intersection(*(set(x) for x in schemas[1:]))
    cols=[n for n in schemas[0] if n in common]
    if not cols:raise ValueError("No common standard firmware feature columns")
    xx=[];yy=[];ww=[];ff=[];rr=[]
    for i,r in enumerate(records):
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:
            x,y,w=(z[k] for k in ("x","y","w"))
        known=np.any((y>=0)&(w>0),axis=1)
        ix=np.flatnonzero(known)
        if not len(ix):continue
        mapping={n:j for j,n in enumerate(schemas[i])}
        xx.append(x[ix][:,[mapping[n] for n in cols]])
        yy.append(y[ix]);ww.append(w[ix])
        ff.append(np.full(len(ix),r["fold"],np.int8))
        rr.append(np.full(len(ix),i,np.int32))
    if not xx:raise ValueError("No confident channel activity targets")
    X,Y,W,FOLD,REC=[np.concatenate(v) for v in (xx,yy,ww,ff,rr)]
    complete=np.all((Y>=0)&(W>0),axis=1)
    dev=FOLD!=0
    if not np.any(complete&dev) or len(set(FOLD[complete&dev].tolist()))<2:
        raise ValueError("Not enough complete three-channel subject-held-out development samples")
    if not np.any(FOLD==0):raise ValueError("No reserved subject-held-out fold 0")
    return X,Y,W,FOLD,REC,cols


def train(state,trials=TRIALS,progress=lambda **kw:None):
    from train_regression import train_regression
    if isinstance(trials,bool) or not isinstance(trials,int) or not 1<=trials<=MAX_TRIALS:
        raise ValueError(f"Trials per model family must be 1..{MAX_TRIALS}")
    state=Path(state);manifest=read_json(state/"latest_labels.json")
    if not manifest:raise ValueError("Run V3 Auto-label first")
    x,y,w,fold,record,cols=dataset(state,manifest)
    run=run_id();out=state/"models"/run
    report=train_regression(x,y,w,fold,record,cols,out,group="lp_activity",
        output_names=OUTPUT_NAMES,budget=MAX_BYTES,trials=trials,include_lite=True,progress=progress)
    header=out/"LP_ACTIVITY.h"
    text=header.read_text(encoding="utf-8")
    pos=text.rfind("#endif")
    if pos<0:raise RuntimeError("export_plus header guard missing")
    alias=("\n#ifndef LP_ACTIVITY_ARRAY_ONLY\n"
           "LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_activity(const t_core* p_core, float activity[LP_ACTIVITY_NUM_OUTPUTS])\n"
           "{\n    lp_activity_predict_probabilities(p_core, activity);\n}\n"
           "#endif\n")
    header.write_text(text[:pos]+alias+text[pos:],encoding="utf-8")
    complete=np.all((y>=0)&(w>0),axis=1)
    report.update(run=run,label_run=manifest["run"],label_version=LABEL_VERSION,
        teacher_version=manifest["teacher_version"],pipeline=PIPELINE,output_names=list(OUTPUT_NAMES),folder=str(out),
        model_bytes=int(report["model_bytes"]),budget_bytes=MAX_BYTES,
        trials=trials,training_rows=int(report["training_rows"]),
        excluded_partial_development_rows=int(report["excluded_partial_development_rows"]),
        complete_development_rows=int(np.sum(complete&(fold!=0))),
        partial_development_rows=int(np.sum((fold!=0)&~complete)),
        fold_policy="GroupKFold(5) by normalized participant; fold 0 reserved",
        feature_policy="Standard p_core feature pool + 15 firmware-relative cload_lite inputs; RFE chooses final subset",
        targets="ACTIVE/(ACTIVE+REST) per channel; confidence weight ACTIVE+REST; OFF/UNKNOWN masked",
        note="V3 teacher agreement, not independent physiological ground truth. Outputs are relative muscle-activity scores, not calibrated force or long-press state.")
    atomic_json(out/"report.json",report)
    atomic_json(state/"latest_model.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("action",choices=("label","train"))
    p.add_argument("--lock-fd",type=int,required=True)
    p.add_argument("--trials",type=int,default=TRIALS)
    a=p.parse_args();started=time.time();status=a.state/"job.json"
    def progress(**kw):atomic_json(status,dict(status="running",action=a.action,started=started,**kw))
    try:
        progress(stage="Starting",current=0,total=1)
        if a.action=="label":auto_label(a.state,progress=progress)
        else:train(a.state,trials=a.trials,progress=progress)
        atomic_json(status,dict(status="complete",action=a.action,started=started,finished=time.time()))
    except BaseException as exc:
        atomic_json(status,dict(status="failed",action=a.action,error=f"{type(exc).__name__}: {exc}",started=started,finished=time.time()))
        raise
    finally:
        os.close(a.lock_fd)


if __name__=="__main__":main()
