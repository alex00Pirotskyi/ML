"""Experimental causal regression student with a fixed event-level validation protocol."""
from __future__ import annotations
import json
import math
import os
import sys
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from joblib import dump,load
from xgboost import XGBRegressor,XGBClassifier

from .engine import (ROOT,State,SELECT,LIGHT,DEV,VALID,FINAL,POS,NEG,TS,LG,digest,
                     read_df,data_path,atomic_json,decision,proposals,contact_quality,
                     tight_bounds,subtype,ContactModel)
import tap_f1_features as F
import tap_f1_augment as AUG
from export_plus import estimate_compact_tree_payload,export_to_c_header,validate_feature_schema_accessors
sys.path.insert(0,str(ROOT/"research"/"gesture"))
import tap_gestures as TG

FIRE=.85
BUDGET=14*1024
RUN_MS=1000/225
MAX_GAP=1.5*RUN_MS
RAW_ACC=[f"p_core->{slot}[{axis}][{z}]" for slot in
         ("acc_psd[0]","acc_psd[ACC_PSD_HISTORY_SIZE - 1]","acc_psd_mean","acc_rate")
         for axis in "XYZ" for z in range(6)]
RAW_EMG=[f"{slot}[CH{ch}][{z}]" for slot in F.TF.SLOTS for ch in (1,2,3) for z in range(5)]
RAW=RAW_ACC+RAW_EMG+TS.WL_COLS+[f"p_core->wl_{k}[CH{ch}]" for k in ("head","tail") for ch in (1,2,3)]
NAMES=RAW_ACC+RAW_EMG+F.TF.DIFF_NAMES
assert len(NAMES)<=254
MAKER=F.FeatureMaker(RAW,NAMES)

def threads():
    n=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    return max(1,int(n*.8))

def features(df,aug=None):
    B=df[RAW].to_numpy(np.float32)
    if not np.isfinite(B).all():raise ValueError("nonfinite firmware inputs")
    if aug is not None:B=AUG.apply(B,RAW,aug)
    return MAKER(B)

def make_targets(t,events,kind,s,p,wide=False):
    """Frozen event identity -> causal row targets, -1 = not supervised.

    Core has target 1, tapered neighboring rows are experimental soft
    readiness (not probabilities). Never widen a narrow peak to meet a
    desired count; report such positives as untrainable.
    """
    y=np.zeros(len(t),np.float32) if kind in NEG else np.full(len(t),-1,np.float32)
    weight=np.ones(len(t),np.float32)
    if kind in NEG:return y,weight,0,0
    positive=[]
    omitted=0
    for r in events:
        v=decision(r)
        at=float(r["human_at"] if r["human_at"] is not None else r["at"])
        if v==0:
            automatic=r["human"] is None and r["auto"]==0 and r["seed"]<0
            # Automatic non-events are conservative narrow negatives with
            # lower weight; never label the entire recording from a peak.
            left,right=(25,35) if automatic else (50,75)
            ix=(t>=at-left)&(t<=at+right)
            y[ix]=0
            weight[ix]=.6 if automatic else 1.5 if r["human"]==0 else 1
        if v!=1:continue
        if not r["anchor"] and r["human_at"] is None:
            omitted+=1;continue
        k=int(np.argmin(abs(t-at)));axis=int(np.argmax(p["ex"][k]))
        a,b=tight_bounds(t,p,k,axis)
        if a is None or b-a<3*RUN_MS:
            omitted+=1;continue
        positive.append((r,at,a,b))
    # Reliable background from quiet, unpressed segments only and outside
    # every candidate's guard. Keep known hard-negative events elsewhere.
    quiet=(p["ex"].max(1)<.10)&(p["exE"].mean(2).max(1)<1)&(s["ptr"]==0)
    for r in events:quiet&=abs(t-r["at"])>150
    y[quiet]=0
    occupied=np.zeros(len(t),bool)
    conflict=np.zeros(len(t),bool)
    unknown=np.zeros(len(t),bool)
    gold_core=np.zeros(len(t),bool)
    # Preserve explicitly supervised negative cores; overlapping unresolved
    # hypotheses are not permission to overwrite them with a tap target.
    supervised_negative=y==0
    # Mask disputed event neighborhoods without erasing unrelated hard negatives.
    for r in events:
        if decision(r)==-1:
            at=r["at"]
            unknown|=(t>=at-55)&(t<=at+65)
    y[unknown]=-1
    for r,at,a,b in positive:
        # Wider is an A/B ablation only, same verified core.
        left=35 if wide else 20
        right=55 if wide else 30
        ix=(t>=a-left)&(t<=b+right)
        target=np.zeros(len(t),np.float32)
        rise=(t>=a-left)&(t<a);fall=(t>b)&(t<=b+right)
        target[rise]=.8*(1+(t[rise]-a)/left)
        target[fall]=.8*(1-(t[fall]-b)/right)
        target[(t>=a)&(t<=b)]=1.
        # Do not let tails bridge separate real events or erase supervised
        # negative events. Ambiguous overlapping rows remain unknown.
        knownneg=supervised_negative&ix
        # Explicit negative at a true positive core signals a conflict.
        core=(t>=a)&(t<=b)
        conflict|=occupied&ix
        conflict|=knownneg&core
        # A directly confirmed, measured contact core is known at those
        # samples. An unresolved neighbor cannot erase that core, but cannot
        # create its own positive shoulders. True conflicting supervision
        # (including overlapping distinct positive windows) remains masked.
        confirmed=core&(r["human"]==1)
        gold_core|=confirmed
        put=ix&~knownneg&(~unknown|confirmed)
        y[put]=target[put]
        weight[put]=(2. if r["human"]==1 else .6 if r["auto"]==1 and r["seed"]<0 else 1.)
        occupied|=ix
    y[conflict|(unknown&~gold_core)]=-1
    # Report events with a measured continuous four-run-duration core;
    # do not count an isolated surviving positive sample as trainable.
    def usable_core(a,b):
        ii=np.flatnonzero((t>=a)&(t<=b)&(y==1))
        if not len(ii):return False
        groups=np.split(ii,np.flatnonzero(np.diff(ii)>1)+1)
        return any(len(z)>1 and t[z[-1]]-t[z[0]]>=3*RUN_MS for z in groups)
    usable=sum(usable_core(a,b) for _,_,a,b in positive)
    return y,weight,usable,omitted+len(positive)-usable

def one_to_one(ref,clicks,lo=-100,hi=250):
    ref=np.asarray(ref,float);clicks=np.asarray(clicks,float)
    if not len(ref) or not len(clicks):return []
    dt=clicks[None,:]-ref[:,None]
    # Hungarian: max cardinality before minimizing timing distance.
    valid=(dt>=lo)&(dt<=hi)
    c=np.where(valid,abs(dt),1e9)
    a,b=linear_sum_assignment(c)
    return [(int(i),int(j)) for i,j in zip(a,b) if valid[i,j]]

def replay(t,p):
    q=np.clip(np.floor(np.clip(p,0,1)*20+.5),0,20).astype(np.int16)
    if len(t)<2:return np.zeros(0)
    rate=min(1.,(len(t)-1)/max((t[-1]-t[0])/1000*225,1))
    cfg=TG.Config(fire=17,second=14,rearm=10,window=max(1,round(4*rate)),
                  second_runs=max(1,round(120*rate)))
    start=np.searchsorted(t,1100.)
    return t[np.asarray(TG.simulate(q[start:],cfg),dtype=int)+start]

def robust_peak(t,p,at):
    # Conservative OBSERVED-sample proxy, not inferred missing BLE runs.
    # Four values >= 0.85, consecutive in log with no gap >1.5 runs.
    k=np.flatnonzero((t>=at-45)&(t<=at+80))
    if len(k)<4:return False
    for a in range(len(k)-3):
        idx=k[a:a+4]
        if np.all(np.diff(idx)==1) and np.all(p[idx]>=FIRE) and np.all(np.diff(t[idx])>0) and np.max(np.diff(t[idx]))<=MAX_GAP:
            if t[idx[-1]]-t[idx[0]]>=2.5*RUN_MS:return True
    return False

def recording_refs(df,kind,name,events=None):
    if kind not in POS:return [],[]
    s=TS.signals(df)
    _,J,q=TS.label(s,kind,name,opts="legacy")
    t=s["t"];down,_,starts=TS.presses(t,s["ptr"])
    refs=[float(r["t"]) for r in J.to_dict("records")
          if r["role"] in ("contact","weak","second","recovered")]
    # Include unmatched pointer presses as weak reference, not silently
    # evaluate only the easiest seed positives.
    for at in down[int(starts):]:
        if not any(abs(x-at)<=120 for x in refs):refs.append(float(at))
    refs=sorted(x for x in refs if x>=1100)
    like=sorted(float(r["t"]) for r in J.to_dict("records")
                if r.get("beat")=="off" and float(r["t"])>=1100)
    return refs,like

def metrics(model,records,mode):
    result={"ref":0,"matched":0,"four":0,"unmatched_positive":0,"like":0,"like_clicked":0,
            "pair":0,"pair_both":0,"by_kind":{}}
    lat=[]
    for r in records:
        X=r["X"] if mode=="nominal" else r["stress"]
        p=model.predict_proba(X)[:,1] if isinstance(model,XGBClassifier) else np.clip(model.predict(X),0,1)
        t=r["t"];clicks=replay(t,p);kind=r["kind"];sub=r["subtype"]
        k=result["by_kind"].setdefault(sub,{"ref":0,"matched":0,"four":0,"fp":0,"minutes":0.})
        if kind in NEG:
            k["fp"]+=len(clicks);k["minutes"]+=float(max(0,t[-1]-1100)/60000)
            continue
        ref=r["refs"];matches=one_to_one(ref,clicks)
        count=len(matches);robust=sum(robust_peak(t,p,at) for at in ref)
        k["ref"]+=len(ref);k["matched"]+=count;k["four"]+=robust
        result["ref"]+=len(ref);result["matched"]+=count;result["four"]+=robust
        result["unmatched_positive"]+=len(clicks)-count
        result["like"]+=len(r["like"])
        matched_clicks={j for _,j in matches}
        extra=[x for j,x in enumerate(clicks) if j not in matched_clicks]
        result["like_clicked"]+=len(one_to_one(r["like"],extra,-100,150))
        lat.extend(float(clicks[j]-ref[i]) for i,j in matches)
        if sub=="double":
            found={i for i,_ in matches}
            i=0
            while i+1<len(ref):
                if 100<=ref[i+1]-ref[i]<=450:
                    result["pair"]+=1;result["pair_both"]+=int(i in found and i+1 in found);i+=2
                else:i+=1
    result["recall"]=result["matched"]/max(result["ref"],1)
    result["four_fraction"]=result["four"]/max(result["ref"],1)
    result["taplike_rate"]=result["like_clicked"]/max(result["like"],1)
    result["double_both"]=result["pair_both"]/max(result["pair"],1)
    result["latency_p50_ms"]=float(np.median(lat)) if lat else None
    for k in result["by_kind"].values():
        k["fp_min"]=k["fp"]/k["minutes"] if k["minutes"] else None
        k["recall"]=k["matched"]/k["ref"] if k["ref"] else None
        k["four_fraction"]=k["four"]/k["ref"] if k["ref"] else None
    return result

def validation_records(st,fold,final=False):
    with st.connect() as c:
        rows=list(c.execute("SELECT * FROM rec WHERE fold=? AND quality=? ORDER BY sha",
                            (fold,"reserved" if final else "checked")))
    out=[];contact=ContactModel() if final else None
    errors=[]
    for r in rows:
        path=data_path(r["path"])
        try:
            df,_=read_df(path,r["sha"])
            if final and contact_quality(df,contact)!="checked":continue
            t=df.Timestamp.to_numpy(float);t-=t[0]
            refs,like=recording_refs(df,r["kind"],path.name)
            out.append(dict(t=t,X=features(df),stress=features(df,AUG.stress(path.name,"placement")),
                refs=refs,like=like,kind=r["kind"],subtype=r["subtype"]))
        except Exception as e:errors.append({"file":path.name,"error":str(e)})
    if errors:raise RuntimeError("Validation schema errors: "+str(errors[:5]))
    if not out:raise RuntimeError("No eligible validation recordings")
    return out

def assemble(st,wide=False):
    with st.connect() as c:
        recs=list(c.execute("SELECT * FROM rec WHERE fold IN(1,2,3) AND quality='checked' ORDER BY sha"))
    xx=[];yy=[];ww=[];n=omitted=0
    for i,r in enumerate(recs):
        path=data_path(r["path"])
        df,_=read_df(path,r["sha"])
        s=TS.signals(df);p=TS.prepare(s)
        with st.connect() as c:
            ev=list(c.execute(LIGHT+" AND e.sha=? ORDER BY e.at",(r["sha"],)))
            mined=[z[0] for z in c.execute("SELECT at FROM gold_hard_negative WHERE sha=?",(r["sha"],))]
        t=s["t"]
        y,w,k,skip=make_targets(t,ev,r["kind"],s,p,wide)
        n+=k;omitted+=skip
        # Stratified row sampling: all supervised positives/edges, dense
        # hard negatives, sparse quiet negatives. No recording IDs as features.
        keep=(y>0)&(t>=1100)
        neg=(y==0)&(t>=1100)
        near=np.zeros(len(t),bool)
        for e in ev:
            if decision(e)==0:near|=abs(t-e["at"])<=90
        # Mine false activations exclusively in immutable negative files.
        # Do not let student predictions relabel an ambiguous TAP/SWIPE.
        if r["kind"] in NEG and mined:
            hard=np.zeros(len(t),bool)
            for at in mined:hard|=abs(t-at)<=100
            near|=hard
            w[hard&neg]*=2
        for mask,period in ((neg&near,10.),(neg&~near,35.)):
            last=-1e12
            for j in np.flatnonzero(mask):
                if t[j]-last>=period:keep[j]=True;last=t[j]
        if not keep.any():continue
        if r["subtype"] in ("fist","hand","finger"):w[neg]*=2
        ix=np.flatnonzero(keep)
        xx.append(features(df)[ix]);yy.append(y[ix]);ww.append(w[ix])
        # Existing measured placement augmentation, training only.
        xx.append(features(df,AUG.draw(path.name))[ix]);yy.append(y[ix]);ww.append(w[ix]*.7)
        if i%100==0:print("STUDENT DATA",i,len(recs),"events",n,"omitted",omitted,flush=True)
    if not xx or n==0:raise RuntimeError("No trainable positive events")
    X=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
    # Limit memory deterministically while preserving positives and hard negatives.
    # Selection only on development recordings.
    if len(y)>600000:
        rng=np.random.default_rng(20261203)
        pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
        pi=rng.choice(pos,min(len(pos),250000),replace=False)
        ni=rng.choice(neg,min(len(neg),600000-len(pi)),replace=False)
        ix=np.sort(np.r_[pi,ni]);X,y,w=X[ix],y[ix],w[ix]
    if not (y==0).any():raise RuntimeError("No supervised negatives")
    print("DATA READY",X.shape,"positive events",n,"untrainable",omitted,flush=True)
    return X,y,w,{"trainable_events":n,"untrainable_events":omitted,"rows":len(y)}

def violation(m,caps):
    vals=m["by_kind"]
    # Require evaluation examples of each crucial negative subtype.
    need=("finger","fist","hand")
    absent=[k for k in need if not vals.get(k,{}).get("minutes",0)]
    v=sum(max(0,(vals.get(k,{}).get("fp_min") or 0)-caps[k]) for k in need)
    v+=sum(max(0,(z.get("fp_min") or 0)-caps["other"]) for k,z in vals.items() if k not in need)
    # Off-beat events in TAP/SWIPE are not known false activations.
    # Report this diagnostic separately; do not use it as ground truth.
    return float(v+len(absent)*100),absent

def rank(m,stress,caps,size):
    a,missing=violation(m,caps);b,missing2=violation(stress,caps)
    # Strict cap first. Then robust peak coverage, actual firmware recall,
    # and small size. No hidden threshold sweep.
    return (bool(a+b<=1e-12),-(a+b),min(m["recall"],stress["recall"],m["four_fraction"],stress["four_fraction"]),
            min(m["recall"],stress["recall"]),min(m["four_fraction"],stress["four_fraction"]),m["double_both"],-size)

def readiness(row):
    """Proposed development targets, not a physical-ground-truth claim."""
    checks={}
    for key,target in (("normal",.98),("soft",.95)):
        for mode in ("nominal","placement"):
            group=row[mode]["by_kind"].get(key,{})
            value=group.get("recall")
            checks[f"{mode}_{key}_recall"]=dict(value=value,target=target,passed=bool(value is not None and value>=target))
    for mode in ("nominal","placement"):
        m=row[mode]
        for key,target in (("double_both",.95),("four_fraction",.95)):
            val=m.get(key)
            present=m.get("pair",0)>0 if key=="double_both" else m.get("ref",0)>0
            checks[f"{mode}_{key}"]=dict(value=val if present else None,target=target,passed=bool(present and val is not None and val>=target))
    checks["false_activation_caps"]=dict(value=bool(row["passes_caps"]),target=True,passed=bool(row["passes_caps"]))
    checks["model_budget"]=dict(value=row["bytes"],target=BUDGET,passed=bool(row["bytes"]<=BUDGET))
    return {"passed":all(x["passed"] for x in checks.values()),"checks":checks,
            "scope":"fold 4 development proxy; actual device and independent final evaluation still required"}

def mine_student(st,model,stamp):
    """Development hard-example mining, deliberately not evaluation.

    Known negatives remain zero. Unmatched activations in positive files
    become review hypotheses, never automatically negative labels.
    """
    with st.connect() as c:
        recs=list(c.execute("SELECT * FROM rec WHERE quality='checked' AND fold IN (1,2,3) ORDER BY sha"))
    hints={};negatives=[]
    missed_reviewed=0
    def offer(r,priority,why):
        if r["audit"] or r["human"] is not None:return
        old=hints.get(r["id"])
        if old is None or priority>old[2]:hints[r["id"]]=(r["id"],stamp,priority,why)
    for index,r in enumerate(recs):
        df,_=read_df(data_path(r["path"]),r["sha"])
        t=TS.signals(df)["t"]
        p=np.clip(model.predict(features(df)),0,1)
        clicks=replay(t,p)
        if r["kind"] in NEG:
            negatives.extend((r["sha"],float(at),stamp) for at in np.unique(clicks))
        else:
            with st.connect() as c:
                events=list(c.execute(LIGHT+" AND e.sha=? ORDER BY e.at,e.id",(r["sha"],)))
            accepted=[e for e in events if decision(e)==1]
            ref=[float(e["human_at"] if e["human_at"] is not None else e["at"]) for e in accepted]
            matches=one_to_one(ref,clicks)
            matched_ref={i for i,_ in matches};matched_click={j for _,j in matches}
            for i,ev in enumerate(accepted):
                if i not in matched_ref or not robust_peak(t,p,ref[i]):
                    if ev["human"]==1:missed_reviewed+=1
                    else:offer(ev,12.,"Embedded student misses or has a weak peak on a proposed tap")
            for ev in events:
                if ev["role"] in ("weak","second","recovered","missing_contact") or ev["beat"]=="on_empty":
                    if decision(ev)==-1 and not robust_peak(t,p,ev["at"]):
                        offer(ev,10.5,"Possible missed soft / second contact in embedded student")
            for k,at in enumerate(clicks):
                if k in matched_click:continue
                candidates=[e for e in events if e["human"] is None and not e["audit"] and decision(e)!=1
                            and abs(e["at"]-at)<=130]
                if candidates:
                    chosen=min(candidates,key=lambda e:abs(e["at"]-at))
                    offer(chosen,13.,"Embedded student activates on an unverified event")
        if index%100==0:print("HARD MINING",index,len(recs),flush=True)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("DELETE FROM gold_mining");c.execute("DELETE FROM gold_hard_negative")
        c.executemany("INSERT INTO gold_mining VALUES(?,?,?,?)",list(hints.values()))
        c.executemany("INSERT INTO gold_hard_negative VALUES(?,?,?)",negatives)
    return dict(questions=len(hints),known_negative_activations=len(negatives),
                reviewed_taps_weak_or_missed=missed_reviewed,scope="development training recordings only; not validation metrics")

def train(st,settings):
    if not st.get("scan_complete") or not st.get("round"):raise RuntimeError("Run scan and teacher first")
    if st.get("final_used"):raise RuntimeError("Final fold already opened; use a new independent evaluation set for tuning")
    validate_feature_schema_accessors(NAMES)
    stamp=time.strftime("%Y%m%d-%H%M%S")+"-"+str(time.time_ns()%1000000)
    out=st.path/"students"/stamp;out.mkdir(parents=True)
    # Immutable event identity manifest. User decisions cannot be edited
    # during this job. Freeze hashes and source roadmap alongside targets.
    with st.connect() as c:
        rows=list(c.execute(LIGHT+" AND r.fold IN(1,2,3) ORDER BY e.id"))
    snapshot=[{"id":r["id"],"sha":r["sha"],"at":r["at"],"human_at":r["human_at"],
               "label":decision(r),"seed":r["seed"],"auto":r["auto"],"human":r["human"],
               "fold":r["fold"],"source":r["source"],"anchor":r["anchor"]} for r in rows]
    atomic_json(out/"events.json",snapshot)
    review_at_fit=st.get("review_revision",0)
    fit_at_fit=st.get("fit_revision",0)
    caps={k:float(settings.get(k,1.0)) for k in ("finger","fist","hand","other")}
    if any(not math.isfinite(v) or v<=0 or v>60 for v in caps.values()):raise ValueError("invalid false/min cap")
    val=validation_records(st,VALID)
    schema=out/"feature_schema.json";atomic_json(schema,{"feature_map":{str(i):n for i,n in enumerate(NAMES)}})
    reports=[];best=None;bestkey=None
    # Small, deliberately bounded search. Same features, budget and event
    # replay for every arm, including binary control. No final fold used.
    for wide in (False,True):
        X,y,w,info=assemble(st,wide)
        for family,depth,trees in ([("regression",3,100),("regression",3,140),("regression",4,64),
                                      ("regression",4,88),("binary",3,100)] if not wide else
                                     [("regression",3,100),("regression",4,64)]):
            params=dict(n_estimators=trees,max_depth=depth,learning_rate=.07,
                min_child_weight=12,subsample=.9,colsample_bytree=.85,reg_lambda=3,
                random_state=20261203,n_jobs=threads(),tree_method="hist",max_bin=128)
            model=(XGBRegressor(objective="reg:squarederror",**params) if family=="regression" else
                   XGBClassifier(objective="binary:logistic",eval_metric="logloss",**params))
            # Extra core weight is modest: not a claim of calibration.
            model.fit(X,y if family=="regression" else (y>=FIRE).astype(int),
                      sample_weight=w*np.where(y>=FIRE,1.5,1.))
            size=int(estimate_compact_tree_payload(model)["total_static_data_bytes"])
            tag=f"{family}-{'wide' if wide else 'tight'}-d{depth}-n{trees}"
            if size>BUDGET:
                reports.append({"model":tag,"bytes":size,"skipped":"over budget"})
                print("OVER BUDGET",tag,size,flush=True);continue
            m=metrics(model,val,"nominal");s=metrics(model,val,"stress")
            key=rank(m,s,caps,size)
            row=dict(model=tag,bytes=size,nominal=m,placement=s,passes_caps=bool(key[0]),data=info)
            reports.append(row)
            atomic_json(out/"progress.json",reports)
            print("TRIAL",tag,size,"recall",m["recall"],"four",m["four_fraction"],
                  "caps",key[0],flush=True)
            if family=="regression" and (bestkey is None or key>bestkey):
                bestkey=key;best=(model,row)
        del X,y,w
    if best is None:raise RuntimeError("No regression model fit in 14 KiB")
    model,row=best
    container={"model":model,"indices":list(range(len(NAMES))),"preprocessing":"none"}
    dump(container,out/"model.joblib")
    trial={"group_name":"tap_event","preprocessing":"none","decision_threshold":FIRE,
           "selected_indices":list(range(len(NAMES)))}
    atomic_json(out/"model_info.json",trial)
    export=export_to_c_header(container,trial,out/"TAP_EVENT.h",schema,validate=True)
    if int(export["total_static_data_bytes"])>BUDGET:raise RuntimeError("Export exceeds budget")
    report={"id":stamp,"winner":row,"trials":reports,"caps":caps,
            "size_bytes":int(export["total_static_data_bytes"]),"export":export,
            "round":st.get("round"),"snapshot_sha256":digest((out/"events.json").read_bytes()),
            "status":"experimental_pass" if bestkey[0] else "experimental_caps_failed",
            "review_revision":review_at_fit,"fit_revision":fit_at_fit,
            "readiness":readiness(row),
            "validation_fold":VALID,"final_fold":FINAL,"reference":"fixed negative recording protocol; repaired pointer / rhythm / sensor proxy for positive event timing",
            "four_sample_metric":"conservative observed BLE samples; device run logs required",
            "firmware":"experimental regression header; clamp and quantize output before gesture rule; not deployed"}
    atomic_json(out/"report.json",report)
    st.set("latest_student",stamp)
    try:
        report["mining"]=mine_student(st,model,stamp)
    except Exception as exc:
        # The trained artifact remains usable for evaluation; do not claim
        # that mining completed when a source or feature check failed.
        report["mining"]={"error":str(exc)}
        print("MINING FAILED",str(exc),flush=True)
    atomic_json(out/"report.json",report)
    print("TRAIN COMPLETE",stamp,report["status"],flush=True)

def final_eval(st):
    stamp=st.get("latest_student")
    if not stamp:raise RuntimeError("Train first")
    if st.get("final_used"):raise RuntimeError("Final holdout already opened")
    out=st.path/"students"/stamp
    # One-shot lock BEFORE reading final signals; even a failed eval consumes
    # the final holdout for development purposes.
    st.set("final_used",{"student":stamp,"time":time.time()})
    model=load(out/"model.joblib")["model"]
    rec=validation_records(st,FINAL,final=True)
    report={"nominal":metrics(model,rec,"nominal"),"placement":metrics(model,rec,"stress"),
            "reference":"weak repaired pointer/rhythm proxy; no physical truth"}
    atomic_json(out/"final_report.json",report)
    print("FINAL EVALUATION COMPLETE",stamp,flush=True)
