"""Workstation adapter for the repository's ORIGINAL binary F1 trainer.

Signal labels use the original pressed preset with the standard top block.
Human decisions override their own contact blocks. Extreme teacher scores
supply provisional corrections; a conflicting automatic negative masks
rather than forces a baseline contact to zero. All remaining binary trainer logic,
feature elimination, row weighting, augmentation, CV and Pareto fitting
come from the existing repository code.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import threading
import time

import numpy as np
import pandas as pd
from joblib import dump,load
import lightgbm as lgb
import optuna
from . import student as S
from .engine import ROOT,LIGHT,POS,NEG,TS,decision,confidence_label,data_path,read_df,atomic_json,digest,load_roadmap,FILE_PLAN
import build_tap_f1_dataset as B
import train_tap_f1 as T
import gesture_constants as G

MAX_MODEL_SIZE_BYTES=G.MAX_MODEL_SIZE_BYTES
MIN_REALISTIC_SIZE=G.MIN_REALISTIC_SIZE
TRIALS_PER_FAMILY=G.N_TRIALS
TOTAL_TRIALS=TRIALS_PER_FAMILY*len(T.MODEL_FAMILY_ORDER)
MAX_TRIALS_PER_FAMILY=100000
BINARY_POLICY="legacy-f1-human-zone-corrections-max9-v6"
MAX_TAP_ROWS=9
CONTACT_BUDGET_KIB=14
CONTACT_TRIALS=60
LABEL_OPTIONS=dict(TS.PRESETS["pressed"],top=(TS.TOP_DROP,TS.TOP_AFTER_MS),top_max_rows=MAX_TAP_ROWS)
TOP_DROP,TOP_AFTER=LABEL_OPTIONS["top"]

def cap_positive_runs(y, strength, anchors, max_rows=MAX_TAP_ROWS):
    """Separate accidentally joined contact blocks without adding positives.

    Single event blocks are already capped by top_block. If their union
    exceeds the hard limit, mask boundary rows instead of teaching them as
    negatives. Prefer a weak boundary away from an explicitly positive peak.
    """
    edges=np.diff(np.r_[0,(y==1).astype(np.int8),0])
    starts=np.flatnonzero(edges==1)
    ends=np.flatnonzero(edges==-1)
    masked=0
    for start,end in zip(starts,ends):
        while end-start>max_rows:
            # Leave a useful positive prefix; choose the weakest available
            # separator among the last four rows before the cap.
            lo=start+max(1,max_rows-3)
            hi=start+max_rows
            gap=min(range(lo,hi+1),key=lambda i:(i in anchors,float(strength[i]),-i))
            y[gap]=-1
            masked+=1
            start=gap+1
    return masked

def binary_labels(df,folder,name,events=()):
    if folder in NEG:return np.zeros(len(df),np.int8),{"baseline_positive_rows":0,"human_tap":0,"human_not_tap":0,"human_unsure":0,"teacher_tap":0,"teacher_not_tap":0}
    if folder not in POS:raise ValueError("Not a TAP dataset category")
    sig=TS.signals(df);t=sig["t"]
    y,J,q=TS.label(sig,folder,name,opts=LABEL_OPTIONS)
    y=np.asarray(y,np.int8).copy()
    counts=Counter(baseline_positive_rows=int(np.count_nonzero(y==1)),baseline_taps=int(q.get("taps",0)))
    # Match the old labeler's preparation and top_block exactly, including
    # its minimum observed rows. Do not impose the regression duration gate.
    down,up,_=TS.presses(t,sig["ptr"])
    if len(down)>1:
        keep=np.r_[True,(down[1:]-up[:-1])>=TS.BOUNCE_MS]
        gi=np.cumsum(keep)-1
        down=down[keep];up=np.array([up[gi==i].max() for i in range(gi.max()+1)])
    p=TS.prepare(sig,guard_edges=np.r_[down,up])
    jolts=J.to_dict("records")
    anchors={int(z["k"]) for z in jolts if z.get("y")==1}
    def block(at,match=True,positive=False):
        if not np.isfinite(at) or at<t[0] or at>t[-1]:return slice(0,0)
        z=min(jolts,key=lambda x:abs(float(x["t"])-at),default=None) if match else None
        if z is not None and abs(float(z["t"])-at)<=20:
            k=int(z["k"]);axis=int(z["axis"]);height=float(z["h"])
        else:
            k=int(np.argmin(abs(t-at)));axis=int(np.argmax(p["ex"][k]));height=float(p["ex"][k,axis])
        lo,hi=TS.top_block(t,p["ex"][:,axis],k,height,TOP_DROP,TOP_AFTER,max_rows=MAX_TAP_ROWS)
        if positive:anchors.add(k)
        return slice(lo,hi+1)
    # Independent masks make overrides order invariant. Only contradictory
    # explicitly reviewed rows are excluded; broad candidate guards cannot
    # erase neighboring confirmed taps or their useful training examples.
    masks={key:np.zeros(len(t),bool) for key in ("auto_pos","auto_neg","human_pos","human_neg","human_unknown","move_old")}
    zones=[e for e in events if e.get("zone")]
    for e in events:
        if e.get("zone"):continue
        v=e["human"] if e["human"] is not None else e["auto"]
        if e["human"] is None and v not in (0,1):continue
        at=float(e["at"])
        shift=e["human_at"] if e["human"] is not None else None
        current=float(shift) if shift is not None else at
        if e["human"] is not None:
            key={1:"human_pos",0:"human_neg",-1:"human_unknown"}[int(v)]
            counts[{1:"human_tap",0:"human_not_tap",-1:"human_unsure"}[int(v)]]+=1
            if v==1 and shift is not None and abs(current-at)>1e-6:
                masks["move_old"][block(at)]=True
                masks[key][block(current,False,positive=True)]=True
            else:
                # Negative/unsure refers to the candidate, not a wide
                # time span or a different contact near it.
                masks[key][block(at,positive=v==1)]=True
        else:
            key="auto_pos" if v==1 else "auto_neg"
            counts["teacher_tap" if v==1 else "teacher_not_tap"]+=1
            masks[key][block(at,positive=v==1)]=True
    ap,an=masks["auto_pos"],masks["auto_neg"]
    y[ap&~an]=1
    # A provisional non-event can contradict a baseline contact; conflicting
    # automatic evidence stays unknown rather than teaching a false negative.
    auto_conflict=an&(y==1)
    y[an&~auto_conflict]=0
    y[auto_conflict|(ap&an)]=-1
    hp,hn,hu=masks["human_pos"],masks["human_neg"],masks["human_unknown"]
    y[masks["move_old"]&~hp]=-1
    y[hn]=0;y[hp]=1
    y[hu|(hp&hn)]=-1
    if zones:
        from .zones import apply,protect_positive_windows
        explicit,touched=apply(y,zones)
        protect_positive_windows(y,explicit)
        anchors.update(np.flatnonzero(explicit).tolist())
        counts["human_zone_rows"]=int(touched.sum())
        counts["human_zone_positive_rows"]=int(explicit.sum())
        counts["human_zones"]=len(zones)
    counts["overlap_cap_unknown_rows"]=cap_positive_runs(y,p["ex"].max(1),anchors)
    counts["corrected_positive_rows"]=int(np.count_nonzero(y==1))
    counts["unknown_rows"]=int(np.count_nonzero(y<0))
    counts["explicit_conflict_rows"]=int(np.count_nonzero(hp&hn))
    return y,dict(counts)

def label_one(job):
    rel,path,sha,events=job
    src=B._source(rel)
    df,_=read_df(src,sha)
    folder=src.parent.name
    y,counts=binary_labels(df,folder,src.name,events)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.save(path,y,allow_pickle=False)
    from .zones import training_mask
    zone_mask=training_mask(len(y),[e for e in events if e.get("zone")])
    if zone_mask.any():np.save(path.with_suffix(".zone.npy"),zone_mask,allow_pickle=False)
    return dict(rel=rel,rows=len(df),positive_rows=int((y==1).sum()),
                negative_rows=int((y==0).sum()),unknown_rows=int((y<0).sum()),**{k:v for k,v in counts.items() if k!="unknown_rows"})

def canonical_records(st):
    client=load_roadmap(ROOT/"DATA"/"fold_roadmap_files.json",ROOT/"DATA")
    if client.plan!=FILE_PLAN:raise RuntimeError("Expected canonical gesture-aware recording roadmap")
    by_path={B._rel(rec):rec for rec in client.get_records("DATA_TAP") if rec.fold_id in (1,2,3,4)}
    with st.connect() as c:
        c.execute("BEGIN")
        rows=[dict(v) for v in c.execute("SELECT * FROM rec WHERE quality='checked' AND fold IN(1,2,3,4) ORDER BY path")]
        events=defaultdict(list)
        for e in c.execute(LIGHT+" AND r.fold IN(1,2,3) AND r.kind IN('TAP','SWIPE') ORDER BY e.sha,e.at,e.id"):
            # Never convert a UI score suggestion into a training target.
            # Only verified gate promotions and human labels enter here.
            auto=e["auto"]
            if e["human"] is not None or (not e["audit"] and auto in (0,1)):
                item={k:e[k] for k in ("id","at","human_at","human","auto","seed","role")}
                item["auto"]=auto
                events[e["sha"]].append(item)
        from .zones import corrections as zone_corrections
        for sha,z in zone_corrections(c).items():events[sha].extend(z)
    recs=[]
    for row in rows:
        rel=row["path"].removesuffix(".gz")
        rec=by_path.get(rel)
        if rec is None or rec.fold_id!=row["fold"] or rec.category!=row["kind"]:
            raise RuntimeError("Recording no longer matches canonical roadmap: "+rel)
        if data_path(row["path"]).resolve()!=B._source(rel).resolve():
            raise RuntimeError("Recording source path changed: "+rel)
        recs.append((rec,row))
    if {row["fold"] for _,row in recs}!={1,2,3,4}:raise RuntimeError("Checked data must cover folds 1,2,3,4")
    return client,recs,events

def feature_matrix(df,rel,names,placement=None):
    base,cols=B.base_fields(df,rel,B.F.needs_lite(names),placement=placement)
    maker=B.F.FeatureMaker(cols,names)
    X=maker(base)
    # Same integer/ratio serialization semantics as build_tap_f1_dataset.write_one.
    keep=set(maker.float_columns)
    integers=[i for i in range(len(names)) if i not in keep]
    if integers:X[:,integers]=np.round(X[:,integers])
    return X

class Predictor:
    def __init__(self,container):
        self.container=container
    def predict(self,X):
        c=self.container
        a=np.ascontiguousarray(X[:,np.asarray(c["indices"],int)],np.float32)
        pre=c.get("preprocessor")
        if pre is not None:a=np.asarray(pre.transform(a),np.float32)
        m=c["model"]
        if isinstance(m,lgb.LGBMModel):return m.booster_.predict(a,num_threads=1)
        # Small per-recording inference is faster with a single worker.
        return m.get_booster().inplace_predict(a) if hasattr(m,"get_booster") else m.predict_proba(a)[:,1]

def validation_records(st,names,fold=S.VALID,final=False,rows=None,*,wl_free=False):
    if fold==S.FINAL and not final:raise RuntimeError("Final fold requires explicit final evaluation")
    if rows is None:
        with st.connect() as c:
            rows=[dict(x) for x in c.execute("SELECT * FROM rec WHERE fold=? AND quality=? ORDER BY sha",(fold,"reserved" if final else "checked"))]
    records=[]
    contact=S.ContactModel() if final else None
    for i,r in enumerate(rows):
        df,_=read_df(data_path(r["path"]),r["sha"])
        if final and S.contact_quality(df,contact)!="checked":continue
        rel=r["path"].removesuffix(".gz")
        t=TS.signals(df)["t"]
        kind=B.F.tap_category(r["kind"],Path(rel).name) if wl_free else r["kind"]
        subtype="swipe" if wl_free and kind!=r["kind"] else r["subtype"]
        refs,like=S.recording_refs(df,kind,Path(rel).name)
        features=B.no_wl_frame(df) if wl_free else df
        records.append(dict(t=t,X=feature_matrix(features,rel,names),
            stress=feature_matrix(features,rel,names,B.AUG.stress(Path(rel).name,"placement")),
            refs=refs,like=like,kind=kind,subtype=subtype))
        if i%100==0:print("F1 EVENT VALIDATION",i,len(rows),flush=True)
    if not records:raise RuntimeError("No checked evaluation recordings")
    return records

def trial_count(value=None):
    if value is None:return TRIALS_PER_FAMILY
    if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=MAX_TRIALS_PER_FAMILY:
        raise ValueError(f"Trials per model family must be an integer from 1 to {MAX_TRIALS_PER_FAMILY}")
    return value


def configure_trainer(trials_per_family=None):
    trials_per_family=trial_count(trials_per_family)
    # Isolate configuration in the existing dedicated worker subprocess.
    T.EXCLUDED_ROADMAP_FOLDS=(S.FINAL,)
    T.TEST_FOLD_ID=S.VALID;T.CV_FOLDS=3
    T.MAX_MODEL_SIZE_BYTES=MAX_MODEL_SIZE_BYTES
    T.MIN_REALISTIC_SIZE=MIN_REALISTIC_SIZE
    T.N_TRIALS=trials_per_family
    T.LIGHTGBM_TRIALS=T.XGBOOST_TRIALS=trials_per_family
    T.OBJECTIVE="f1";T.OBJECTIVE_LABEL="F1";T.DEFAULT_THRESHOLD=S.FIRE
    T.TRAINING_CPU_BUDGET=S.threads()
    T.XGBOOST_OPTUNA_JOBS=min(4,T.TRAINING_CPU_BUDGET)
    T.LIGHTGBM_OPTUNA_JOBS=min(4,T.TRAINING_CPU_BUDGET)
    T.XGBOOST_MODEL_THREADS=0;T.LIGHTGBM_MODEL_THREADS=0
    os.environ["TAP_F1_RFE_WORKERS"]=str(min(16,S.threads()))
    B.TEST_FOLD=S.VALID
    os.environ["TAP_F1_COMPUTE_FRAMES"]="1"

def train(st,settings):
    use_v2=bool(settings.get("tap_score_v2"))
    allow_unresolved=bool(settings.get("selflearn") and settings.get("allow_unresolved"))
    if settings.get("selflearn"):
        from .selflearn import training_gate
        training_gate(st,allow_unresolved=allow_unresolved)
    elif use_v2:
        from .tap_score_v2 import training_gate
        training_gate(st,settings.get("tap_score_v2_session"))
    elif not st.get("scan_complete") or not st.get("round"):raise RuntimeError("Initialize first")
    if st.get("final_used"):raise RuntimeError("Final fold already opened")
    contacts=settings.get("selflearn") and st.get("tap_contacts")
    trials_per_family=trial_count(settings.get("trials_per_family",CONTACT_TRIALS if contacts else None))
    total_trials=trials_per_family*len(T.MODEL_FAMILY_ORDER)
    configure_trainer(trials_per_family)
    budget=MAX_MODEL_SIZE_BYTES
    if contacts:
        kib=settings.get("budget_kib",CONTACT_BUDGET_KIB)
        if type(kib) is not int or not 8<=kib<=MAX_MODEL_SIZE_BYTES//1024:
            raise ValueError("Invalid TAP model size")
        # Each job runs in its own subprocess. Apply the same limit during
        # search and to the actual validated export_plus payload.
        budget=T.MAX_MODEL_SIZE_BYTES=1024*kib
    stamp=time.strftime("%Y%m%d-%H%M%S")+"-"+str(time.time_ns()%1000000)
    out=st.path/"students"/stamp;out.mkdir(parents=True)
    work=out/"_work";work.mkdir();data=work/"csv";data.mkdir()
    legacy=out/"legacy_f1";legacy.mkdir()
    meta=work/"labels_meta";meta.mkdir()
    label_dir=meta/"labels";label_dir.mkdir()
    st.set("active_student",stamp)
    review_revision=st.get("review_revision",0);fit_revision=st.get("fit_revision",0)
    reports=[];finished=0
    def stage(name,**extra):S.train_progress(out,name,finished,total=total_trials,
        budget_bytes=budget,min_realistic_size=MIN_REALISTIC_SIZE,**extra)
    previous_source_manifest=os.environ.get("TAP_V10_NO_WL_MANIFEST")
    try:
        stage("snapshot")
        selflearn_run=None;label_snapshot=None
        if settings.get("selflearn"):
            from .selflearn import copy_labels,training_records
            client,records,corrections=training_records(st,allow_unresolved=allow_unresolved)
            stage("binary_labels")
            selflearn_run,summaries=copy_labels(st,records,label_dir,allow_unresolved=allow_unresolved)
        elif use_v2:
            from .tap_score_v2 import copy_labels,training_records
            sid=settings.get("tap_score_v2_session")
            client,records,corrections=training_records(st,sid)
            stage("binary_labels")
            selflearn_run,summaries=copy_labels(st,records,label_dir,sid)
        else:
            client,records,corrections=canonical_records(st)
        if selflearn_run is not None:
            # Both reviewed workflows use the same immutable WL-free source
            # manifest for the standard RFE / Optuna / export_plus pipeline.
            sources={}
            for rec,row in records:
                df,_=read_df(data_path(row["path"]),row["sha"])
                rel=B._rel(rec)
                source_root=st.path/("tap_score_v2" if use_v2 else "selflearn")/"DATA_TAP_NO_WL"
                path,_=B.no_wl_copy(df,rel,row["sha"],source_root)
                sources[rel]=str(path.resolve())
            source_manifest=meta/"wl_free_sources.json"
            atomic_json(source_manifest,sources)
            os.environ["TAP_V10_NO_WL_MANIFEST"]=str(source_manifest.resolve())
            by_fold={}
            for fold in (1,2,3,4):
                group=[v for v in summaries if v["fold"]==fold]
                by_fold[str(fold)]={key:sum(int(v[key]) for v in group) for key in ("rows","tap","not_tap","uncertain","human_resolved","boundary_ignored","boundary_promoted")}
            dev=[v for v in summaries if v["fold"] in (1,2,3)]
            label_snapshot=dict(revision=selflearn_run["label_revision"],allow_unresolved=allow_unresolved or use_v2,
                development_rows=sum(int(v["rows"]) for v in dev),
                excluded_uncertain_rows=sum(int(v["uncertain"]) for v in dev),
                resolved_tap_rows=sum(int(v["tap"]) for v in dev),
                resolved_not_tap_rows=sum(int(v["not_tap"]) for v in dev),
                human_resolved_rows=sum(int(v["human_resolved"]) for v in dev),
                boundary_ignored_rows=sum(int(v["boundary_ignored"]) for v in dev),
                boundary_promoted_rows=sum(int(v["boundary_promoted"]) for v in dev),by_fold=by_fold)
            if use_v2:
                label_snapshot.update(
                    tap_score_v2_session=sid,
                    swipe_tap_decisions=selflearn_run["swipe_tap_decisions"],
                    swipe_motion_only_negatives=selflearn_run["swipe_motion_only_negatives"])
                review_revision=selflearn_run["label_revision"]
            if selflearn_run.get("contacts"):
                label_snapshot["contacts"]=selflearn_run["contacts"]
                review_revision=selflearn_run["label_revision"]
                label_snapshot["contact_decisions"]=sum(len(r.get("contact_answers",[])) for r in summaries)
            print("F1 LABEL SNAPSHOT",json.dumps(label_snapshot),flush=True)
            corrections={}
        # No row-level teacher from an older experiment (which may have
        # fitted on fold 0 or 4) is imported. Retain the corrections only.
        atomic_json(out/"events.json",{"policy":BINARY_POLICY,"review_revision":review_revision,
            "fit_revision":fit_revision,"records":[{"sha":r["sha"],"path":r["path"],"fold":r["fold"],"kind":r["kind"]} for _,r in records],
            "corrections":dict(corrections),"selflearn_run":selflearn_run["run"] if selflearn_run else None,
            "label_snapshot":label_snapshot})
        signature=digest((out/"events.json").read_bytes())
        workers=min(16,S.threads())
        stage("binary_labels",files=0,file_total=len(records))
        if selflearn_run is None:
            jobs=[]
            for rec,row in records:
                rel=B._rel(rec)
                path=label_dir/rec.category/(Path(rel).name+".npy")
                jobs.append((rel,str(path),row["sha"],corrections.get(row["sha"],[])))
            summaries=[]
            with ProcessPoolExecutor(workers,mp_context=B._ctx()) as ex:
                for i,result in enumerate(ex.map(label_one,jobs,chunksize=4),1):
                    summaries.append(result)
                    if i%50==0 or i==len(jobs):
                        stage("binary_labels",files=i,file_total=len(jobs))
                        print("BINARY LABELS",i,len(jobs),flush=True)
        atomic_json(out/"label_summary.json",summaries)
        # The original RFE sampler and CSV writer, exact defaults for
        # row share, weights, within-channel EMG, no absolute WL and aug.
        recs=[rec for rec,_ in records]
        raw_cols=[c for c in pd.read_csv(B._source(B._rel(recs[0])),nrows=0).columns if c.startswith("p_core->")]
        stage("features")
        names=B.select_inputs(recs,label_dir,meta,B.DEFAULT_TAP_ROW_SHARE,False,True,
            B.DEFAULT_RFE_ROWS,workers,raw_cols,{"signature":signature},client.data_fingerprint,print,
            emg=B.F.DEFAULT_EMG,aug=True,threads=S.threads())
        if selflearn_run:B.F.assert_no_wl(names)
        if not 1<=len(names)<=250:raise RuntimeError("Binary TAP RFE must select 1–250 features")
        shutil.copyfile(meta/"selected_features.json",out/"selected_features.json")
        schema=out/"feature_schema.json"
        atomic_json(schema,{"feature_names":names,"feature_count":len(names),
                            "feature_map":{str(i):name for i,name in enumerate(names)}})
        stage("build_dataset",files=0,file_total=len(records))
        wts=(B.DEFAULT_HAND_WEIGHT,B.DEFAULT_NEG_WEIGHT,B.DEFAULT_NEG_ROWS,B.DEFAULT_FIST_WEIGHT,B.DEFAULT_FINGER_WEIGHT)
        writes=[]
        for rec,row in records:
            rel=B._rel(rec)
            writes.append((rel,str(label_dir/rec.category/(Path(rel).name+".npy")),
                           str(data/rec.category/Path(rel).name),names,B.DEFAULT_TAP_ROW_SHARE,rec.fold_id!=S.VALID,wts,
                           str((label_dir/rec.category/(Path(rel).name+".npy")).with_suffix(".zone.npy"))))
        build_results=[]
        with ProcessPoolExecutor(workers,mp_context=B._ctx()) as ex:
            for i,result in enumerate(ex.map(B.write_one,writes,chunksize=4),1):
                if str(result.get("status","")).startswith("error"):raise RuntimeError(str(result))
                build_results.append(result)
                if i%50==0 or i==len(writes):stage("build_dataset",files=i,file_total=len(writes))
        if label_snapshot is not None:
            label_snapshot["written_files"]=sum(v.get("status")=="written" for v in build_results)
            label_snapshot["skipped_small_files"]=sum(v.get("status")=="skipped_left_out" for v in build_results)
            label_snapshot["written_trainable_rows_including_validation"]=sum(int(v.get("trained_rows",0)) for v in build_results)
        event_search=None
        if contacts:
            from . import tap_selection
            development=[(row,summary) for (_,row),summary in zip(records,summaries,strict=True)
                         if row["fold"] in S.DEV]
            event_search=tap_selection.prepare(development,label_dir,names,work,stage)
        stage("optuna")
        lock=threading.Lock()
        def callback(family,trial):
            nonlocal finished
            with lock:
                finished+=1
                values=list(trial.values) if trial.state==optuna.trial.TrialState.COMPLETE and trial.values is not None else None
                row={"family":family,"trial":trial.number,"state":trial.state.name,"params":trial.params,
                     "cv_f1":float(values[0]) if values else None,
                     "bytes":trial.user_attrs.get("mean_size_bytes")}
                if values and event_search is not None:
                    event=trial.user_attrs["event_cv"]
                    row.update(event_score=event["event_score"],risk=event["risk"])
                reports.append(row)
                atomic_json(out/"progress.json",reports)
                atomic_json(out/"optuna_trials.json",reports)
                good=[v["cv_f1"] for v in reports if v["cv_f1"] is not None]
                stage("optuna",family=family,best_cv=max(good) if good else None)
        # Keep the native feature selection, preprocessors and classifier fit.
        # Contact mode adds two objectives using held-out development streams.
        models,infos,original_schema=T.optimize_tree_simple("TAP",n_trials=trials_per_family,
            output_dir=legacy,data_folder=data,model_types=T.MODEL_FAMILY_ORDER,
            trials_by_model={name:trials_per_family for name in T.MODEL_FAMILY_ORDER},
            resume=False,csv_workers=workers,trial_callback=callback,event_search=event_search)
        # Make the original study databases available in the run browser.
        # SQLite backup includes committed WAL pages and does not copy live
        # journal files. Native reports remain under legacy_f1 as well.
        import sqlite3
        for key in ("lgbm","xgb"):
            studies=sorted(legacy.glob(f"TAP_{key}_*.db"))
            if studies:
                with sqlite3.connect(studies[0]) as src, sqlite3.connect(out/f"optuna_{key}.db") as dst:
                    src.backup(dst)
        schema_doc=json.loads(Path(original_schema).read_text())
        atomic_json(schema,schema_doc)
        names=schema_doc["feature_names"]
        if selflearn_run:B.F.assert_no_wl(names)
        if event_search is not None:
            candidates=sorted(zip(models,infos),key=lambda x:x[1]["event_selection"]["order"])
        else:
            candidates=sorted(zip(models,infos),key=lambda x:(-float(x[1]["cv_f1_score"]),int(x[1]["model_size_bytes"])))
        if not candidates:raise RuntimeError("Original F1 trainer returned no candidate models")
        stage("validation")
        val=validation_records(st,names,rows=[r for _,r in records if r["fold"]==S.VALID] if selflearn_run else None,wl_free=bool(selflearn_run))
        selected=[];errors=[]
        caps={k:float(settings.get(k,1.0)) for k in ("finger","fist","hand","other")}
        for model,info in candidates[:S.TOP_MODELS]:
            if event_search is not None and info["event_selection"]["guard_failures"] and not selected:
                raise RuntimeError("No eligible TAP candidate passed export. "+str(errors[:3]))
            number=len(selected)+1
            stage("export",exported=len(selected),export_total=min(S.TOP_MODELS,len(candidates)))
            path=out/f"rank_{number:02d}";path.mkdir()
            try:
                export=T.export_to_c_header(model,info,path/"TAP_EVENT.h",schema,validate=True)
                size=int(export["total_static_data_bytes"])
                if size>budget:raise ValueError(f"Actual export exceeds {budget} bytes")
                dump(model,path/"model.joblib",compress=3)
                # Exact original trainer info, including threshold metrics
                # and selected firmware accessors.
                info=json.loads(json.dumps(info,cls=T.NumpyEncoder))
                info["schema_file"]=str(schema)
                atomic_json(path/"model_info.json",info)
                shutil.copyfile(schema,path/"feature_schema.json")
                predictor=Predictor(model)
                m=S.metrics(predictor,val,"nominal");p=S.metrics(predictor,val,"stress")
                row=dict(rank=number,folder=path.name,trial=int(info["trial_number"]),
                         model=info["model_type"],family_rank=info["family_rank"],
                         cv_f1=float(info["cv_f1_score"]),f1=float(info["f1_score"]),
                         bytes=size,size_bytes=size,nominal=m,placement=p,
                         passes_caps=bool(S.violation(m,caps)[0]+S.violation(p,caps)[0]<=1e-12),
                         export=export,decision_threshold=S.FIRE,validation_fold=S.VALID,
                         training_info=info)
                if event_search is not None:row["event_selection"]=info["event_selection"]
                row["readiness"]=S.readiness(row,model_budget=budget)
                row["status"]="experimental_pass" if row["readiness"]["passed"] else "experimental_not_ready"
                atomic_json(path/"report.json",row)
                selected.append(row)
                print("F1 EXPORT",number,info["model_type"],row["cv_f1"],row["f1"],size,
                      "recall",m["recall"],"soft",m["by_kind"].get("soft",{}).get("recall"),flush=True)
            except Exception as exc:
                errors.append({"family":info["model_type"],"trial":info["trial_number"],"error":str(exc)})
                shutil.rmtree(path,ignore_errors=True)
                print("F1 EXPORT REJECTED",str(exc),flush=True)
        if not selected:raise RuntimeError("No validated binary exports: "+str(errors[:3]))
        winner=selected[0]
        for name in ("TAP_EVENT.h","model.joblib","model_info.json"):shutil.copyfile(out/winner["folder"]/name,out/name)
        report={"id":stamp,"pipeline":selflearn_run["policy"] if selflearn_run else BINARY_POLICY,
            "selflearn_run":selflearn_run["run"] if selflearn_run else None,"wl_free":bool(selflearn_run),"winner":winner,"selected_models":selected,
            "trials":reports,"size_bytes":winner["size_bytes"],"export":winner["export"],"status":winner["status"],
            "label_snapshot":label_snapshot,
            "feature_pool":{"absolute_wl":False,"relative_cload_lite":True,"emg_mode":B.F.DEFAULT_EMG,"selection":"RFE"},
            "caps":caps,"round":st.get("round"),"review_revision":review_revision,"fit_revision":fit_revision,
            "readiness":winner["readiness"],"snapshot_sha256":signature,
            "search":{"method":"train_tap_f1.py: binary F1 + size, original Pareto search","requested_trials":total_trials,
                "completed_trials":finished,"trials_per_family":trials_per_family,
                "max_model_size_bytes":budget,"min_realistic_size":MIN_REALISTIC_SIZE,
                "requested_models":S.TOP_MODELS,"exported_models":len(selected),
                "export_errors":errors,"threshold_optimized":False},
            "validation_fold":S.VALID,"final_fold":S.FINAL,
            "reference":("TAP SCORE V2 cross-fitted score review; V10 seed labels with exact human interval overrides; fold 4 unchanged validation; SWIPE is mixed TAP/motion data" if use_v2 else
                         "V10 self-learning labels; original V10 fold 4 validation; physical truth not independently established" if selflearn_run else
                         "Original pressed binary labels with human and independently gated teacher corrections; fold 4 development validation; physical truth not independently established"),
            "firmware":"Native binary TAP header and tap_* functions, not the experimental regression API"}
        if event_search is not None:
            report["event_search"]=event_search.policy
            report["search"]["method"]="Binary F1, payload, event recall and false clicks on folds 1–3"
        atomic_json(out/"report.json",report)
        # Remove suggestions from the superseded regression student. Human
        # answers, current teacher and acceptance gates are not modified.
        if not use_v2:
            with st.connect() as c:
                c.execute("DELETE FROM gold_mining")
                c.execute("DELETE FROM gold_hard_negative")
        stage("packaging",exported=len(selected),export_total=len(selected))
        S._bundle(out)
        st.set("latest_student",stamp)
        stage("complete",exported=len(selected),export_total=len(selected))
        print("BINARY F1 COMPLETE",stamp,len(selected),"models",flush=True)
    except BaseException as exc:
        stage("failed",error=str(exc))
        raise
    finally:
        if previous_source_manifest is None:os.environ.pop("TAP_V10_NO_WL_MANIFEST",None)
        else:os.environ["TAP_V10_NO_WL_MANIFEST"]=previous_source_manifest
        # The original trainer may create large Parquet/memmap caches.
        # Keep its study DBs, split reports and selected features, not caches.
        shutil.rmtree(work,ignore_errors=True)
        for name in ("memmaps","TAP_pq"):
            shutil.rmtree(legacy/name,ignore_errors=True)

def final_eval(st,stamp):
    configure_trainer()
    out=st.path/"students"/stamp
    # Called only from the existing one-shot locked final_eval dispatcher.
    names=json.loads((out/"feature_schema.json").read_text())["feature_names"]
    report=json.loads((out/"report.json").read_text())
    records=validation_records(st,names,S.FINAL,final=True,wl_free=bool(report.get("wl_free")))
    model=Predictor(load(out/"model.joblib"))
    atomic_json(out/"final_report.json",dict(nominal=S.metrics(model,records,"nominal"),
                placement=S.metrics(model,records,"stress"),reference="Reserved fold; repaired signal/pointer proxy, not physical ground truth"))
