"""Causal temporal TAP-regression student with firmware-level event validation."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
import math
import os
import sys
from pathlib import Path
import time
import shutil
import zipfile

import numpy as np
import optuna
from scipy.optimize import linear_sum_assignment
from joblib import dump,load
from xgboost import XGBRegressor,XGBClassifier
from lightgbm import LGBMRegressor

from . import temporal_targets as TT, log_cadence as LC
from .engine import (ROOT,State,SELECT,LIGHT,DEV,VALID,FINAL,POS,NEG,TS,LG,digest,
                     read_df,data_path,atomic_json,decision,proposals,contact_quality,
                     tight_bounds,subtype,ContactModel)
import tap_f1_features as F
import tap_f1_augment as AUG
from . import regression_features as RF
from export_plus import estimate_compact_tree_payload,export_to_c_header,validate_feature_schema_accessors
sys.path.insert(0,str(ROOT/"research"/"gesture"))
import tap_gestures as TG

FIRE=.85
BUDGET=14*1024
MAX_BUDGET=100*1024          # the largest static payload the exporter accepts (gesture_constants.py)
NODE_BYTES=6.2               # measured static payload per exported tree node (split or leaf)
RUN_MS=1000/225
MAX_GAP=1.5*RUN_MS
OPTUNA_TRIALS=60
TOP_MODELS=10
REGRESSION_POLICY="tap-score-v2-temporal-regression-v1"
V10_CHECK_POLICY="v10-check-temporal-regression-v1"
SELFLEARN_REGRESSION_POLICY="v10-selflearn-temporal-regression-v1"
SEARCH_SEED=20261203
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


def peak_centered_bounds(t,p,at,search_ms=20.):
    """Find the strongest measured ACC peak near a human/teacher event anchor.

    Anchors can sit on a score shoulder. Search only a small local neighborhood
    so a nearby second tap is not swallowed, then measure the physical core
    around the actual ACC maximum. A weak or undersampled core stays untrainable.
    """
    t=np.asarray(t,np.float64)
    ex=np.asarray(p["ex"],np.float64)
    if ex.ndim!=2 or ex.shape[0]!=len(t) or ex.shape[1]<1:
        return None,None,None,None,None
    if not np.isfinite(ex).all() or not np.isfinite(at):
        return None,None,None,None,None
    candidates=np.flatnonzero((t>=float(at)-search_ms)&(t<=float(at)+search_ms))
    if not len(candidates):
        return None,None,None,None,None
    local=ex[candidates]
    flat=int(np.argmax(local))
    local_row,axis=np.unravel_index(flat,local.shape)
    peak=int(candidates[local_row])
    strength=float(ex[peak,axis])
    a,b=tight_bounds(t,p,peak,int(axis))
    return peak,int(axis),a,b,strength


def make_targets(t,events,kind,s,p,wide=False,diagnostics=None):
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
    def event_at(r):
        return float(r["human_at"] if r["human_at"] is not None else r["at"])
    def trace(r,at,reason,usable=False,rows=0,rows_after_warmup=0,four_observed=False,
              peak_at=None,axis=None,peak_excess=None,core_ms=0.):
        if diagnostics is not None:
            diagnostics.append(dict(id=r["id"],role=r["role"],
                provenance="human" if r["human"]==1 else "seed" if r["seed"]==1 else "automatic",
                at=at,peak_at=peak_at,anchor_to_peak_ms=None if peak_at is None else float(peak_at-at),
                peak_axis=axis,peak_excess=peak_excess,core_ms=float(core_ms),
                reason=reason,usable=bool(usable),core_rows=int(rows),
                core_after_warmup=int(rows_after_warmup),four_observed=bool(four_observed)))
    for r in events:
        v=decision(r)
        at=event_at(r)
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
            trace(r,at,"no_measured_anchor")
            omitted+=1;continue
        peak,axis,a,b,strength=peak_centered_bounds(t,p,at)
        if a is None or b is None:
            trace(r,at,"below_acc_gate",peak_at=None if peak is None else float(t[peak]),
                  axis=axis,peak_excess=strength)
            omitted+=1;continue
        if b-a+1e-6<3*RUN_MS:
            trace(r,at,"short_measured_core",peak_at=float(t[peak]),axis=axis,
                  peak_excess=strength,core_ms=b-a)
            omitted+=1;continue
        positive.append((r,at,a,b,peak,axis,strength))
    # Reliable background from quiet, unpressed segments only and outside
    # every candidate's guard. Keep known hard-negative events elsewhere.
    quiet=(p["ex"].max(1)<.10)&(p["exE"].mean(2).max(1)<1)&(s["ptr"]==0)
    for r in events:quiet&=abs(t-event_at(r))>150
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
            at=event_at(r)
            unknown|=(t>=at-55)&(t<=at+65)
    y[unknown]=-1
    for r,at,a,b,peak,axis,strength in positive:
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
    weight[y<0]=0
    # Report events with a measured continuous four-run-duration core;
    # do not count an isolated surviving positive sample as trainable.
    def usable_core(a,b):
        ii=np.flatnonzero((t>=a)&(t<=b)&(y==1))
        if len(ii)<4:return False
        breaks=(np.diff(ii)>1)|(np.diff(t[ii])>MAX_GAP)
        groups=np.split(ii,np.flatnonzero(breaks)+1)
        return any(len(z)>=4 and t[z[-1]]-t[z[0]]+1e-6>=3*RUN_MS for z in groups)
    valid_flags=[usable_core(a,b) for _,_,a,b,_,_,_ in positive]
    # If overlap/conflict destroys the four-sample core, do not train on the
    # surviving tapered shoulders as if they were a valid tap event. Preserve
    # any independently usable neighboring core; ambiguous tails stay -1.
    invalid_windows=np.zeros(len(t),bool)
    valid_cores=np.zeros(len(t),bool)
    for (_,_,a,b,_,_,_),valid in zip(positive,valid_flags):
        left=35 if wide else 20
        right=55 if wide else 30
        if valid:
            valid_cores|=(t>=a)&(t<=b)
        else:
            invalid_windows|=(t>=a-left)&(t<=b+right)
    discard=invalid_windows&(y>0)&~valid_cores
    y[discard]=-1;weight[discard]=0
    usable=sum(valid_flags)
    if diagnostics is not None:
        for (r,at,a,b,peak,axis,strength),valid in zip(positive,valid_flags):
            core=(t>=a)&(t<=b)
            surviving=core&(y==1)
            after=surviving&(t>=1100)
            if valid:reason="usable_four_sample_core"
            elif np.any(core&conflict):reason="overlapping_or_negative_conflict"
            elif np.any(core&unknown&~gold_core):reason="unresolved_neighbor_mask"
            else:reason="fragmented_or_too_short_core"
            # Match the device's mean-of-four Q20 rule, not four independent
            # threshold crossings. Never infer missing BLE samples.
            four=robust_peak(t,np.where(after,y,-1),at)
            trace(r,at,reason,valid,np.count_nonzero(surviving),np.count_nonzero(after),four,
                  peak_at=float(t[peak]),axis=axis,peak_excess=strength,core_ms=b-a)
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

def observed_runs(t):
    t=np.asarray(t,dtype=np.float64)
    start=int(np.searchsorted(t,1100.))
    indices=np.arange(start,len(t))
    dt=np.diff(t[indices])
    return [g for g in np.split(indices,np.flatnonzero((dt<=0)|(dt>MAX_GAP))+1) if len(g)>=4]

def replay(t,p):
    q=np.clip(np.floor(np.clip(p,0,1)*20+.5),0,20).astype(np.int16)
    if len(t)<2:return np.zeros(0)
    # Four actual recorded rows, not a reduced window on sparse BLE logs.
    # Missing inference runs cannot be reconstructed. Reset the observed
    # replay at discontinuities and disclose this limitation in the report.
    t=np.asarray(t,dtype=np.float64)
    clicks=[]
    for group in observed_runs(t):
        local=TG.simulate(q[group],TG.FIRMWARE)
        clicks.extend(t[group[np.asarray(local,dtype=int)]].tolist())
    return np.asarray(clicks,dtype=np.float64)

def robust_peak(t,p,at):
    # Conservative observed-sample proxy for the real firmware rule:
    # quantize to Q20, then require the mean of four consecutive runs >= FIRE.
    k=np.flatnonzero((t>=at-45)&(t<=at+80))
    if len(k)<4:return False
    q=np.clip(np.floor(np.clip(np.asarray(p)[k],0,1)*20+.5),0,20).astype(np.int16)
    for a in range(len(k)-3):
        idx=k[a:a+4]
        if not np.all(np.diff(idx)==1):continue
        dt=np.diff(t[idx])
        if not np.all(dt>0) or np.max(dt)>MAX_GAP:continue
        if int(q[a:a+4].sum())>=17*4:return True
    return False

def cadence_replay(t,p,cadence=None,groups=None):
    """Replay a time-scaled observed-row proxy, not reconstructed device runs."""
    t=np.asarray(t,dtype=np.float64)
    cadence=cadence or LC.estimate(t)
    if groups is None:groups=LC.groups(t,cadence)
    q=np.clip(np.floor(np.clip(p,0,1)*20+.5),0,20).astype(np.int16)
    cfg=TG.Config(fire=17,second=14,rearm=10,window=cadence.window,
                  second_runs=cadence.second_runs)
    clicks=[]
    for group in groups:
        local=TG.simulate(q[group],cfg)
        clicks.extend(t[group[np.asarray(local,dtype=int)]].tolist())
    return np.asarray(clicks,dtype=np.float64)


def observed_windows(t,p,groups,window):
    """Return start/end times of observed windows and Q20-pass windows."""
    q=np.clip(np.floor(np.clip(p,0,1)*20+.5),0,20).astype(np.int16)
    starts=[];ends=[];good=[]
    for group in groups:
        if len(group)<window:continue
        sums=TG.window_sums(q[group],window)[window-1:]
        starts.extend(t[group[:len(group)-window+1]])
        ends.extend(t[group[window-1:]])
        good.extend(sums>=17*window)
    starts=np.asarray(starts,dtype=np.float64)
    ends=np.asarray(ends,dtype=np.float64)
    good=np.asarray(good,dtype=bool)
    return starts,ends,good


def window_support(windows,at):
    starts,ends,good=windows
    # Both endpoints must fall inside the event neighborhood.
    i=int(np.searchsorted(starts,at-45.,side="left"))
    j=int(np.searchsorted(ends,at+80.,side="right"))
    return (bool(j>i),bool(np.any(good[i:j])) if j>i else False)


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

def metrics(model,records,mode,cadence_proxy=False):
    result={"ref":0,"matched":0,"four":0,"peak_near_one":0,"unmatched_positive":0,"like":0,"like_clicked":0,
            "pair":0,"pair_both":0,"by_kind":{},
            "four_metric_mode":"cadence_adjusted_observed_proxy" if cadence_proxy else "strict_four_observed",
            "strict_four_available":0,"strict_four_pass":0,
            "cadence_window_counts":{}}
    lat=[]
    for r in records:
        X=r["X"] if mode=="nominal" else r["stress"]
        if isinstance(model,LGBMRegressor):
            p=np.clip(model.booster_.predict(X,num_threads=1),0,1)
        else:
            p=model.predict_proba(X)[:,1] if isinstance(model,XGBClassifier) else np.clip(model.predict(X),0,1)
        t=r["t"];kind=r["kind"];sub=r["subtype"]
        strict_groups=observed_runs(t)
        if cadence_proxy:
            cadence=LC.estimate(t)
            groups=LC.groups(t,cadence)
            clicks=cadence_replay(t,p,cadence,groups)
            window=cadence.window
            key=str(window)
            result["cadence_window_counts"][key]=result["cadence_window_counts"].get(key,0)+1
        else:
            groups=strict_groups;clicks=replay(t,p);window=4
        k=result["by_kind"].setdefault(sub,{"ref":0,"matched":0,"four":0,"peak_near_one":0,"fp":0,"minutes":0.,"total_minutes":0.,
                                           "strict_four_available":0,"strict_four_pass":0})
        if kind in NEG:
            k["fp"]+=len(clicks)
            k["total_minutes"]+=float(max(0,t[-1]-max(1100.,t[0]))/60000)
            k["minutes"]+=float(sum(t[g[-1]]-t[g[0]] for g in groups)/60000)
            continue
        ref=r["refs"];matches=one_to_one(ref,clicks)
        count=len(matches)
        strict=observed_windows(t,p,strict_groups,4)
        proxy=observed_windows(t,p,groups,window) if cadence_proxy else strict
        robust=sum(window_support(proxy,at)[1] for at in ref)
        strict_support=[window_support(strict,at) for at in ref]
        strict_available=sum(a for a,b in strict_support)
        strict_pass=sum(b for a,b in strict_support)
        k["strict_four_available"]+=strict_available;k["strict_four_pass"]+=strict_pass
        result["strict_four_available"]+=strict_available;result["strict_four_pass"]+=strict_pass
        near_one=0
        for at in ref:
            ix=np.flatnonzero((t>=at-45)&(t<=at+80))
            near_one+=int(bool(len(ix)) and float(np.max(p[ix]))>=.98)
        k["ref"]+=len(ref);k["matched"]+=count;k["four"]+=robust;k["peak_near_one"]+=near_one
        result["ref"]+=len(ref);result["matched"]+=count;result["four"]+=robust;result["peak_near_one"]+=near_one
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
    result["strict_four_observed_availability"]=result["strict_four_available"]/max(result["ref"],1)
    result["strict_four_observed_fraction"]=result["strict_four_pass"]/max(result["ref"],1)
    result["strict_four_given_available"]=result["strict_four_pass"]/result["strict_four_available"] if result["strict_four_available"] else None
    result["peak_near_one_fraction"]=result["peak_near_one"]/max(result["ref"],1)
    result["taplike_rate"]=result["like_clicked"]/max(result["like"],1)
    result["double_both"]=result["pair_both"]/max(result["pair"],1)
    result["latency_p50_ms"]=float(np.median(lat)) if lat else None
    for k in result["by_kind"].values():
        k["fp_min"]=k["fp"]/k["minutes"] if k["minutes"] else None
        k["observed_fraction"]=min(1.,k["minutes"]/k["total_minutes"]) if k["total_minutes"] else None
        k["recall"]=k["matched"]/k["ref"] if k["ref"] else None
        k["four_fraction"]=k["four"]/k["ref"] if k["ref"] else None
        k["strict_four_observed_availability"]=k["strict_four_available"]/k["ref"] if k["ref"] else None
        k["strict_four_observed_fraction"]=k["strict_four_pass"]/k["ref"] if k["ref"] else None
        k["strict_four_given_available"]=k["strict_four_pass"]/k["strict_four_available"] if k["strict_four_available"] else None
        k["peak_near_one_fraction"]=k["peak_near_one"]/k["ref"] if k["ref"] else None
    return result

def validation_records(st,fold,final=False,names=None):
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
            kind=F.tap_category(r["kind"],path.name) if names is not None else r["kind"]
            sub=subtype(kind,r["path"]) if kind=="TAP" else r["subtype"]
            refs,like=recording_refs(df,kind,path.name)
            if names is not None:
                cols=RF.base_columns(RAW)
                X=RF.transform(RF.base_fields(df,RAW),cols,names)
                stress=RF.transform(RF.base_fields(df,RAW,AUG.stress(path.name,"placement")),cols,names)
            else:
                X=features(df);stress=features(df,AUG.stress(path.name,"placement"))
            out.append(dict(t=t,X=X,stress=stress,refs=refs,like=like,kind=kind,subtype=sub))
        except Exception as e:errors.append({"file":path.name,"error":str(e)})
    if errors:raise RuntimeError("Validation schema errors: "+str(errors[:5]))
    if not out:raise RuntimeError("No eligible validation recordings")
    return out

def _merge_v2_anchor_reviews(events,reviews,t,kind,sha):
    """Merge peak-only V2 decisions into event identities for temporal targets."""
    out=[dict(e) for e in events]
    used=set()
    for review in sorted(reviews,key=lambda r:(int(r["lo"]),int(r["seq"]))):
        lo=int(review["lo"]);hi=int(review["hi"])
        if not 0<=lo<=hi<len(t):
            raise RuntimeError(f"V2 anchor outside {sha}: {lo}..{hi}")
        row=int(round((lo+hi)/2))
        at=float(t[row])
        decision_value=int(review["decision"])
        candidates=[]
        for i,event in enumerate(out):
            if i in used:continue
            event_at=float(event.get("human_at") if event.get("human_at") is not None else event["at"])
            delta=abs(event_at-at)
            if delta<=25.:
                candidates.append((delta,i))
        if candidates:
            _,index=min(candidates)
            event=out[index]
            event.update(human=decision_value,human_at=at,auto=-1,anchor=1,
                         source="tap_score_v2",role="tap_score_v2_anchor")
            used.add(index)
        else:
            out.append(dict(
                id=f"tap-score-v2:{review['session_id']}:{review['seq']}:{sha}",
                sha=sha,at=at,role="tap_score_v2_anchor",source="tap_score_v2",
                beat="",anchor=1,seed=-1,audit=0,feat=b"",a=None,b=None,
                score=None,auto=-1,kind=kind,subtype=kind.lower(),
                human=decision_value,human_at=at,
            ))
    return out


def assemble(st,wide=False,v2_reviews_by_sha=None,v2_score_run=None,matrix_meta=None,v10_check=None,selflearn_data=None):
    """v10_check: V10 CHECK annotations by recording (v10_check.training_annotations). V10's own
    continuous profiles are the targets; no teacher score, no binary label."""
    with st.connect() as c:
        recs=list(c.execute("SELECT * FROM rec WHERE fold IN(1,2,3) AND quality='checked' ORDER BY sha"))
    src=v2_score_run is not None or v10_check is not None or selflearn_data is not None
    robust=src and matrix_meta is not None
    continuous=False
    xx=[];yy=[];ww=[];priority_rows=[];fold_rows=[];hard_rows=[];file_rows=[];n=omitted=0
    totals=Counter();by_kind=defaultdict(Counter);by_subtype=defaultdict(Counter)
    if v2_score_run is not None:
        from . import tap_score_v2 as V2
        manifest=V2.manifest(st,v2_score_run)
        from . import continuous_tap as CT
        continuous=manifest.get("score_target_policy")==CT.POLICY
        if continuous and not robust:
            raise RuntimeError("Continuous training requires the standard regression feature pipeline")
        expected={r["sha"]:r for r in manifest["recordings"] if r["fold"] in DEV}
        if set(expected)!={r["sha"] for r in recs}:
            raise RuntimeError("Checked development inventory changed; regenerate scores")
        # Use the same logical category as score generation, including
        # TapOnMotion recordings whose effective category is SWIPE.
        effective=[]
        for r in recs:
            saved=expected[r["sha"]]
            if saved["path"]!=r["path"] or saved["fold"]!=r["fold"]:
                raise RuntimeError("Score recording metadata changed: "+r["path"])
            effective.append(dict(r,kind=saved["kind"],subtype=(subtype(saved["kind"],saved["path"]) if saved["kind"]=="TAP" else saved["subtype"])))
        recs=effective
    if v10_check is not None:
        from . import continuous_tap as CT
        from . import v10_check as VC
        continuous=True
        if not robust:
            raise RuntimeError("V10 CHECK training requires the standard regression feature pipeline")
        prepared=VC.kinds(st)
        effective=[]
        for r in recs:
            if r["sha"] in prepared:
                effective.append(dict(r,kind=prepared[r["sha"]]["kind"],subtype=(subtype(prepared[r["sha"]]["kind"],r["path"]) if prepared[r["sha"]]["kind"]=="TAP" else prepared[r["sha"]]["subtype"])))
            elif r["kind"] in POS:
                raise RuntimeError("V10 labels are missing for "+r["path"]+"; press Prepare V10 labels again")
            else:
                effective.append(dict(r))
        recs=effective
    if selflearn_data is not None:
        from . import continuous_tap as CT
        continuous=True
        if not robust:
            raise RuntimeError("V10 self-learning regression requires the standard regression feature pipeline")
        expected={r["sha"]:r for r in selflearn_data["manifest"] if r["fold"] in DEV}
        if set(expected)!={r["sha"] for r in recs}:
            raise RuntimeError("Self-learning development inventory changed; rerun V10 self-learning")
        effective=[]
        for r in recs:
            saved=expected[r["sha"]]
            if saved["path"]!=r["path"] or saved["fold"]!=r["fold"]:
                raise RuntimeError("Self-learning recording metadata changed: "+r["path"])
            effective.append(dict(r,kind=saved["kind"],subtype=saved["subtype"]))
        recs=effective
    for i,r in enumerate(recs):
        path=data_path(r["path"])
        df,_=read_df(path,r["sha"])
        s=TS.signals(df);p=TS.prepare(s)
        with st.connect() as c:
            ev=[] if continuous else [dict(z) for z in c.execute(LIGHT+" AND e.sha=? ORDER BY e.at",(r["sha"],))]
            mined=[z[0] for z in c.execute("SELECT at FROM gold_hard_negative WHERE sha=?",(r["sha"],))]
        t=s["t"]
        score=None
        event_ids=None
        selflearn_state=None;selflearn_human=None;selflearn_history=[];v10_reviews=[];certainty=None
        reviews_for_sampling=[]
        if v2_score_run is not None and (r["kind"] in POS or robust):
            from . import tap_score_v2 as V2
            path_score=V2._run_folder(st,v2_score_run)/"scores"/(r["sha"]+".npz")
            with np.load(path_score,allow_pickle=False) as z:
                if not np.array_equal(z["timestamp"],df["Timestamp"].to_numpy(np.int64)):
                    raise RuntimeError("V2 score timestamp mismatch: "+r["path"])
                baseline=z["baseline"].copy()
                score=z["score"].copy()
                if continuous:event_ids=z["tap_id"].copy()
        if v10_check is not None:
            if r["kind"] in POS:
                prepared_arrays=VC.arrays(st,r["sha"])
                if not np.array_equal(prepared_arrays["timestamp"],df["Timestamp"].to_numpy(np.int64)):
                    raise RuntimeError("V10 CHECK timestamp mismatch: "+r["path"])
                baseline=prepared_arrays["seed"].astype(np.float32);event_ids=prepared_arrays["ids"]
            elif robust:
                # Locked negatives: rank hard rows by the ACC impact envelope (no teacher model).
                score=VC.impact_score(df)
        if selflearn_data is not None:
            from . import continuous_tap as CT, selflearn_review as H, v10_check as VC
            label_path=selflearn_data["folder"]/"labels"/(r["sha"]+".npz")
            if not label_path.is_file():
                raise RuntimeError("Self-learning labels are missing for "+r["path"])
            with np.load(label_path,allow_pickle=False) as z:
                if not np.array_equal(z["timestamp"],df["Timestamp"].to_numpy(np.int64)):
                    raise RuntimeError("Self-learning timestamp mismatch: "+r["path"])
                automatic=(z["automatic_state"] if "automatic_state" in z.files else z["state"]).copy()
                if r["kind"] in POS:
                    if "ml_prob_initial" not in z.files or "ml_prob" not in z.files:
                        raise RuntimeError("Positive self-learning probability arrays are missing for "+r["path"]+"; if this is a newly recognized STRONG/MID TAP folder, rerun V10 self-learning before regression training")
                    teacher=z["ml_prob_initial"].copy()
                    final=z["ml_prob"].copy()
                else:
                    teacher=np.zeros(len(t),dtype=np.float32)
                    final=np.zeros(len(t),dtype=np.float32)
                certainty=z["certainty"].copy() if "certainty" in z.files else None
            selflearn_history=selflearn_data["reviews"].get(r["sha"],[])
            selflearn_state,selflearn_human,_,_=H.effective_labels(
                automatic,selflearn_history,teacher,final,strict=(r["kind"]=="SWIPE"))
            v10_reviews=selflearn_data["v10_check_reviews"].get(r["sha"],[])
            reviews_for_sampling=v10_reviews+selflearn_history
            if r["kind"] in POS:
                baseline,event_ids=CT.v10_seed(df,path,r["kind"])
            else:
                baseline=np.zeros(len(t),dtype=np.float32)
                event_ids=np.zeros(len(t),dtype=np.int64)
                score=VC.impact_score(df)
        if src and r["kind"] in POS:
            reviews=((v2_reviews_by_sha if v2_score_run is not None else v10_check) or {}).get(r["sha"],[])
            if selflearn_data is not None:
                y,w,trace,stats=CT.build_selflearn(
                    t,baseline,event_ids,selflearn_state,final,selflearn_history,v10_reviews,
                    r["kind"],human_mask=selflearn_human,certainty=certainty)
            elif continuous:
                y,w,trace,stats=CT.build(t,baseline,event_ids,reviews,r["kind"],score,flat=wide)
            else:
                y,w,trace,stats=TT.build(t,baseline,score,reviews,r["kind"],s,p,ev,wide,robust=robust)
            k=stats["unique_trainable_events"];skip=stats["untrainable_events"]
            totals.update(stats);by_kind[r["kind"]].update(stats);by_subtype[r["subtype"]].update(stats)
        else:
            if selflearn_data is not None:
                y,w,trace,stats=CT.build_selflearn(
                    t,baseline,event_ids,selflearn_state,final,selflearn_history,v10_reviews,
                    r["kind"],human_mask=selflearn_human,certainty=certainty)
                k=stats.get("unique_trainable_events",0);skip=stats.get("untrainable_events",0)
                totals.update(stats);by_kind[r["kind"]].update(stats);by_subtype[r["subtype"]].update(stats)
            else:
                if v2_reviews_by_sha and r["sha"] in v2_reviews_by_sha:
                    ev=_merge_v2_anchor_reviews(ev,v2_reviews_by_sha[r["sha"]],t,r["kind"],r["sha"])
                y,w,k,skip=make_targets(t,ev,r["kind"],s,p,wide)
        n+=k;omitted+=skip
        # Stratified row sampling: all supervised positives/edges, dense
        # hard negatives, sparse quiet negatives. No recording IDs as features.
        keep=(y>0)&(t>=1100)
        neg=(y==0)&(t>=1100)
        near=np.zeros(len(t),bool)
        hard=np.zeros(len(t),bool)
        for e in ev:
            if decision(e)==0:
                center=float(e["human_at"] if e["human_at"] is not None else e["at"])
                near|=abs(t-center)<=90
        if src and r["kind"] in POS:
            reviews=reviews_for_sampling if selflearn_data is not None else ((v2_reviews_by_sha if v2_score_run is not None else v10_check) or {}).get(r["sha"],[])
            for review in reviews:
                if int(review["decision"])==0:
                    lo,hi=int(review["lo"]),int(review["hi"])
                    near[max(0,lo-4):min(len(t),hi+5)]=True
            # Keep explicit negative decisions, including isolated reviewed
            # rows, even when the normal negative stride would skip them.
            keep|=neg&(w>=3.)
        # Mine false activations exclusively in immutable negative files.
        # Do not let student predictions relabel an ambiguous TAP/SWIPE.
        if r["kind"] in NEG and mined:
            for at in mined:hard|=abs(t-at)<=100
        if robust and r["kind"] in NEG:
            if score is None:raise RuntimeError("Missing locked-negative OOF scores")
            hard|=RF.hard_rows(t,score)
        hard&=neg
        near|=hard
        w[hard]*=3. if robust else 2.
        if robust:
            # Preserve every selected hard-negative row, not every 10th ms.
            keep|=hard
        for mask,period in ((neg&near,10.),(neg&~near,35.)):
            last=-1e12
            for j in np.flatnonzero(mask):
                if t[j]-last>=period:keep[j]=True;last=t[j]
        if not keep.any():continue
        if r["subtype"] in ("fist","hand","finger"):
            w[neg]*=3. if robust and r["subtype"] in ("fist","hand") else 2.
        ix=np.flatnonzero(keep)
        if robust:
            # Keep representation from every file with supervised rows,
            # including easy negatives. Preserve explicit NO and hard rows.
            priority=(y[ix]>0)|((y[ix]==0)&(w[ix]>=3.))|hard[ix]
            negative_local=np.flatnonzero(y[ix]==0)
            if len(negative_local):
                priority[negative_local[np.linspace(0,len(negative_local)-1,min(16,len(negative_local)),dtype=int)]]=True
            for aug,weight in ((None,1.),(AUG.draw(path.name),.7)):
                xx.append(RF.base_fields(df,RAW,aug)[ix])
                yy.append(y[ix]);ww.append(w[ix]*weight)
                priority_rows.append(priority.copy())
                fold_rows.append(np.full(len(ix),r["fold"],np.int8))
                hard_rows.append(hard[ix].copy())
                file_rows.append(np.full(len(ix),i,np.int32))
        else:
            xx.append(features(df)[ix]);yy.append(y[ix]);ww.append(w[ix])
            if v2_score_run is not None:
                priority_rows.append((y[ix]>0)|((y[ix]==0)&(w[ix]>=3.)))
            xx.append(features(df,AUG.draw(path.name))[ix]);yy.append(y[ix]);ww.append(w[ix]*.7)
            if v2_score_run is not None:
                priority_rows.append(priority_rows[-1].copy())
        if i%100==0:print("STUDENT DATA",i,len(recs),"events",n,"omitted",omitted,flush=True)
    if not xx or (n==0 and not src):raise RuntimeError("No trainable positive events")
    X=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
    del xx,yy,ww
    if robust:
        folds=np.concatenate(fold_rows);hard_flags=np.concatenate(hard_rows);file_ids=np.concatenate(file_rows)
        del fold_rows,hard_rows,file_rows
    # Limit memory deterministically while preserving positives and hard negatives.
    # Selection only on development recordings.
    if len(y)>600000:
        rng=np.random.default_rng(20261203)
        pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
        if src:
            priority=np.concatenate(priority_rows)
            fixed=np.flatnonzero(priority)
            rest=np.flatnonzero(~priority)
            # Never randomly thin an individual readiness core or manual
            # NO. If necessary, allow the cap to grow to retain supervision.
            budget=max(600000,len(fixed)+min(50000,len(rest)))
            chosen=rng.choice(rest,min(len(rest),budget-len(fixed)),replace=False)
            ix=np.sort(np.r_[fixed,chosen])
        else:
            pi=rng.choice(pos,min(len(pos),250000),replace=False)
            ni=rng.choice(neg,min(len(neg),600000-len(pi)),replace=False)
            ix=np.sort(np.r_[pi,ni])
        X,y,w=X[ix],y[ix],w[ix]
        if robust:folds,hard_flags,file_ids=folds[ix],hard_flags[ix],file_ids[ix]
    if robust:
        matrix_meta.update(folds=folds,hard=hard_flags)
    if not (y==0).any():raise RuntimeError("No supervised negatives")
    info={"trainable_events":n,"untrainable_events":omitted,"rows":len(y)}
    if src:
        # Avoid a massive background-to-core weight imbalance without
        # dropping hard negatives. Optuna still chooses the core multiplier.
        core=(y==1)
        negative=(y==0)
        core_mass=float(w[core].sum(dtype=np.float64))
        negative_mass=float(w[negative].sum(dtype=np.float64))
        scale=max(1.,min(20.,.15*negative_mass/max(core_mass,1.)))
        w[core]*=scale
        target_policy=(CT.SELFLEARN_TARGET_POLICY if selflearn_data is not None else
                       CT.TARGET_POLICY if continuous else TT.ROBUST_POLICY if robust else TT.POLICY)
        info.update(target_policy=target_policy,target_counts=dict(totals),
                    by_kind={a:dict(b) for a,b in by_kind.items()},
                    by_subtype={a:dict(b) for a,b in by_subtype.items()},
                    core_rows=int(core.sum()),negative_rows=int(negative.sum()),
                    shoulder_rows=int(((y>0)&~core).sum()),core_weight_scale=scale,
                    core_mass_before=core_mass,negative_mass=negative_mass,
                    core_mass_after=float(w[core].sum(dtype=np.float64)))
        if robust:
            info.update(feature_policy=RF.CONTINUOUS_POLICY if continuous else RF.POLICY,hard_negative_rows=int(hard_flags.sum()),
                        represented_files=int(len(np.unique(file_ids))),eligible_files=len(recs),
                        by_fold={str(f):int(np.count_nonzero(folds==f)) for f in DEV})
        print("TARGET COVERAGE",json.dumps(info),flush=True)
    print("DATA READY",X.shape,"positive events",n,"untrainable",omitted,flush=True)
    return X,y,w,info

def violation(m,caps):
    vals=m["by_kind"]
    # Require evaluation examples of each crucial negative subtype.
    need=("finger","fist","hand")
    absent=[k for k in need if not vals.get(k,{}).get("minutes",0)]
    # Gaps must not make a silent negative recording look perfect. Require
    # sufficient observed exposure in every represented negative subtype.
    absent.extend(k for k,z in vals.items() if z.get("total_minutes",0)
                  and (z.get("observed_fraction") or 0)<.80 and k not in absent)
    v=sum(max(0,(vals.get(k,{}).get("fp_min") or 0)-caps[k]) for k in need)
    v+=sum(max(0,(z.get("fp_min") or 0)-caps["other"]) for k,z in vals.items() if k not in need)
    # Off-beat events in TAP/SWIPE are not known false activations.
    # Report this diagnostic separately; do not use it as ground truth.
    return float(v+len(absent)*100),absent

def cap_details(m,caps):
    """Expose the exact false-activation evidence and exposure per subtype."""
    result={}
    for k,z in m["by_kind"].items():
        if not z.get("total_minutes",0) and k not in ("finger","fist","hand"):
            continue
        limit=caps[k] if k in ("finger","fist","hand") else caps["other"]
        fp=z.get("fp_min")
        exposure=z.get("observed_fraction")
        result[k]=dict(fp=int(z.get("fp",0)),fp_min=fp,cap=limit,
                       observed_minutes=float(z.get("minutes",0)),
                       exposure=exposure,
                       passed=bool(fp is not None and exposure is not None and exposure>=.80 and fp<=limit))
    for k in ("finger","fist","hand"):
        if k not in result:
            result[k]=dict(fp=None,fp_min=None,cap=caps[k],observed_minutes=0.,exposure=None,passed=False)
    return result


def rank(m,stress,caps,size):
    a,missing=violation(m,caps);b,missing2=violation(stress,caps)
    # Strict cap first. Then robust peak coverage, actual firmware recall,
    # and small size. No hidden threshold sweep.
    def subtype_floor(metrics_row):
        values=[z["recall"] for k,z in metrics_row["by_kind"].items()
                if k in ("normal","soft","strong","mid","double","fast240","slowpinch","swipe") and z.get("ref",0)>0 and z.get("recall") is not None]
        return min(values) if values else 0.
    magnitude_floor=min(subtype_floor(m),subtype_floor(stress))
    return (bool(a+b<=1e-12),-(a+b),
            min(m["recall"],stress["recall"],m["four_fraction"],stress["four_fraction"],
                m.get("peak_near_one_fraction",m["four_fraction"]),
                stress.get("peak_near_one_fraction",stress["four_fraction"]),magnitude_floor),
            min(m["recall"],stress["recall"]),min(m["four_fraction"],stress["four_fraction"]),
            min(m.get("peak_near_one_fraction",m["four_fraction"]),
                stress.get("peak_near_one_fraction",stress["four_fraction"])),m["double_both"],-size)

def readiness(row,model_budget=BUDGET):
    """Proposed development targets, not a physical-ground-truth claim."""
    checks={}
    for key,target in (("normal",.98),("soft",.95),("strong",.95),("mid",.95),("double",.95),("fast240",.95),("slowpinch",.95),("swipe",.95)):
        for mode in ("nominal","placement"):
            group=row[mode]["by_kind"].get(key,{})
            if key not in ("normal","soft") and not group.get("ref",0):
                continue
            value=group.get("recall")
            checks[f"{mode}_{key}_recall"]=dict(value=value,target=target,passed=bool(value is not None and value>=target))
    for mode in ("nominal","placement"):
        m=row[mode]
        for key,target in (("double_both",.95),("four_fraction",.95)):
            val=m.get(key)
            present=m.get("pair",0)>0 if key=="double_both" else m.get("ref",0)>0
            checks[f"{mode}_{key}"]=dict(value=val if present else None,target=target,passed=bool(present and val is not None and val>=target))
    checks["false_activation_caps"]=dict(value=bool(row["passes_caps"]),target=True,passed=bool(row["passes_caps"]))
    checks["model_budget"]=dict(value=row["bytes"],target=model_budget,passed=bool(row["bytes"]<=model_budget))
    return {"passed":all(x["passed"] for x in checks.values()),"checks":checks,
            "scope":"fold 4 development proxy; actual device and independent final evaluation still required",
            "firmware_parity_verified":False,
            "four_metric_mode":row["nominal"].get("four_metric_mode","strict_four_observed")}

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

def train_progress(out,stage,completed=0,total=None,**extra):
    atomic_json(out/"training_status.json",dict(stage=stage,completed=completed,total=OPTUNA_TRIALS if total is None else total,
                updated=time.time(),**extra))

def _save_candidate(model,out,number,names=NAMES):
    path=out/"_work"/f"trial_{number:04d}.joblib"
    dump({"model":model,"indices":list(range(len(names))),"preprocessing":"none"},path)
    return path

def _export_candidate(model,row,path,schema,caps,names=NAMES,budget=BUDGET):
    path.mkdir(parents=True,exist_ok=True)
    container={"model":model,"indices":list(range(len(names))),"preprocessing":"none"}
    dump(container,path/"model.joblib")
    trial={"group_name":"tap_event","preprocessing":"none","decision_threshold":FIRE,
           "selected_indices":list(range(len(names))),"optuna_trial":row["trial"],
           "training_params":row["params"],"target_shape":row["target_shape"],
           "core_weight":row["core_weight"]}
    atomic_json(path/"model_info.json",trial)
    shutil.copyfile(schema,path/"feature_schema.json")
    export=export_to_c_header(container,trial,path/"TAP_EVENT.h",path/"feature_schema.json",validate=True)
    size=int(export["total_static_data_bytes"])
    if size>budget:raise ValueError("Export exceeds budget")
    ready=readiness(row,budget)
    result=dict(row,size_bytes=size,export=export,readiness=ready,
                caps=caps,decision_threshold=FIRE,validation_fold=VALID,
                status=("experimental_development_pass" if ready["passed"] else
                        "experimental_recall_failed" if row["passes_caps"] else "experimental_caps_failed"))
    atomic_json(path/"report.json",result)
    return result

def _bundle(out):
    """Archive only exported artifacts and reports, never temporary matrices."""
    tmp=out/"models.zip.tmp"
    roots=("report.json","progress.json","optuna_trials.json","feature_schema.json",
           "model_info.json","model.joblib","TAP_EVENT.h","label_summary.json","selected_features.json",
           "tap_score_v2_reviews.json",
           "optuna_lgbm.db","optuna_xgb.db")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in roots:
            p=out/name
            if p.is_file():z.write(p,name)
        for path in sorted(out.glob("rank_*")):
            if not path.is_dir():continue
            for name in ("TAP_EVENT.h","model.joblib","report.json","model_info.json","feature_schema.json"):
                p=path/name
                if p.is_file():z.write(p,str(p.relative_to(out)))
    tmp.replace(out/"models.zip")

def train(st,settings):
    selflearn_regression=bool(settings.get("selflearn_regression"))
    if not st.get("scan_complete") or (not (settings.get("tap_score_v2_session") or settings.get("v10_check") or selflearn_regression)
                                       and not st.get("round")):
        raise RuntimeError("Scan the recordings first (legacy training also needs its teacher)")
    if st.get("final_used"):raise RuntimeError("Final fold already opened; use a new independent evaluation set for tuning")
    validate_feature_schema_accessors(NAMES)
    trials=int(settings.get("trials",OPTUNA_TRIALS))
    if isinstance(settings.get("trials"),bool) or not 1<=trials<=200:
        raise ValueError("Regression trials must be an integer from 1 to 200")
    budget_kib=settings.get("budget_kib",100 if selflearn_regression else BUDGET//1024)
    if isinstance(budget_kib,bool) or not isinstance(budget_kib,int) or not 4<=budget_kib<=MAX_BUDGET//1024:
        raise ValueError("Model budget must be an integer from 4 to 100 KiB")
    budget=budget_kib*1024
    v2_session=settings.get("tap_score_v2_session")
    v2_gate=None;v2_reviews_by_sha={}
    if v2_session:
        from . import tap_score_v2 as V2
        from . import continuous_tap as CT
        v2_gate=V2.regression_training_gate(st,v2_session,require_continuous=True)
        v2_data=V2.manifest(st,v2_gate["run"])
        eligible={r["sha"] for r in v2_data["recordings"]
                  if r["fold"] in DEV and r["kind"] in POS}
        for review in V2._all_reviews(st,v2_session):
            if review["sha"] in eligible:
                v2_reviews_by_sha.setdefault(review["sha"],[]).append(review)
        if not any(int(r["decision"])==1 for rows in v2_reviews_by_sha.values() for r in rows):
            raise RuntimeError("No human-confirmed TAP anchors were found for temporal regression")
    v10c=bool(settings.get("v10_check"))
    v10c_reviews=None;v10c_summary=None
    if v10c:
        if v2_session:raise ValueError("Train either TAP SCORE V2 or V10 CHECK, not both")
        from . import continuous_tap as CT
        from . import v10_check as VC
        v10c_reviews,v10c_summary=VC.training_annotations(st)
    selflearn_data=None;selflearn_gate=None;selflearn_review_revision=0
    if selflearn_regression:
        if v2_session or v10c:raise ValueError("V10 self-learning regression is a separate training path")
        from . import selflearn as M, selflearn_review as H, v10_check as VC
        selflearn_gate=M.training_gate(st,allow_unresolved=True)
        latest,folder,manifest=M.completed_round(st)
        if latest["run"]!=selflearn_gate["run"]:
            raise RuntimeError("The latest self-learning round changed; refresh the workstation")
        requested=settings.get("selflearn_run")
        if requested and requested!=latest["run"]:
            raise RuntimeError("Open the latest completed V10 self-learning round")
        selflearn_review_revision,selflearn_history=H.snapshot(st,latest["run"])
        try:
            v10_reviews,v10_summary=VC.training_annotations(st)
            v10_check_digest=v10_summary["annotations_digest"]
        except (ValueError,RuntimeError,OSError,KeyError) as exc:
            v10_reviews={};v10_summary={"available":False,"reason":str(exc)}
            v10_check_digest=None
        dev=[r for r in manifest if r["fold"] in DEV]
        if not any(r["kind"]=="TAP" for r in dev):
            raise RuntimeError("V10 self-learning development set has no TAP recordings")
        if not any(r["kind"]=="SWIPE" for r in dev):
            raise RuntimeError("V10 self-learning development set has no SWIPE recordings")
        selflearn_data=dict(run=latest["run"],folder=folder,manifest=manifest,
                            reviews=selflearn_history,v10_check_reviews=v10_reviews,
                            v10_check_summary=v10_summary,v10_check_digest=v10_check_digest,gate=selflearn_gate)
    cont=bool(v2_session or v10c or selflearn_regression)
    stamp=time.strftime("%Y%m%d-%H%M%S")+"-"+str(time.time_ns()%1000000)
    out=st.path/"students"/stamp;out.mkdir(parents=True)
    work=out/"_work";work.mkdir()
    st.set("active_student",stamp)
    train_progress(out,"snapshot",total=trials)
    # Only development folds provide training labels. Fold 4 is reused
    # for model selection, not represented as an independent test set.
    with st.connect() as c:
        rows=[] if cont else list(c.execute(LIGHT+" AND r.fold IN(1,2,3) ORDER BY e.id"))
    snapshot=[{"id":r["id"],"sha":r["sha"],"at":r["at"],"human_at":r["human_at"],
               "label":decision(r),"seed":r["seed"],"auto":r["auto"],"human":r["human"],
               "fold":r["fold"],"source":r["source"],"anchor":r["anchor"]} for r in rows]
    atomic_json(out/"events.json",snapshot)
    del rows,snapshot
    v2_snapshot=None
    if v2_gate:
        v2_snapshot={k:v for k,v in v2_gate.items() if k not in ("session_id",)}
        v2_snapshot["session_id"]=v2_session
        v2_snapshot["reviewed_recordings"]=len(v2_reviews_by_sha)
        atomic_json(out/"tap_score_v2_reviews.json",[
            {k:r[k] for k in ("seq","sha","lo","hi","decision","reason","created")}
            for group in v2_reviews_by_sha.values() for r in group
        ])
    if v10c:
        atomic_json(out/"v10_check.json",v10c_summary)
        atomic_json(out/"v10_check_annotations.json",[r for group in v10c_reviews.values() for r in group])
    review_at_fit=selflearn_review_revision if selflearn_regression else st.get("review_revision",0)
    fit_at_fit=st.get("fit_revision",0)
    caps={k:float(settings.get(k,1.0)) for k in ("finger","fist","hand","other")}
    if any(not math.isfinite(v) or v<=0 or v>60 for v in caps.values()):raise ValueError("invalid false/min cap")
    schema=out/"feature_schema.json"
    names=list(NAMES)
    feature_report=None
    reports=[];candidates=[];matrices={}
    atomic_json(out/"progress.json",reports)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        # Generate each target variant once per immutable snapshot. Store
        # sampled matrices on disk; no duplicate giant arrays across trials.
        shapes=("tight",) if selflearn_regression else ("tight","wide")
        for shape in shapes:
            train_progress(out,"prepare_"+shape,total=trials)
            if v10c:
                meta={}
                X,y,w,info=assemble(st,shape=="wide",matrix_meta=meta,v10_check=v10c_reviews)
                atomic_json(out/"label_summary.json",{**matrices,shape:info})
                if not info.get("trainable_events"):
                    raise RuntimeError("V10 CHECK: no trainable TAP events")
                print("PREFLIGHT PASSED",shape,"V10 CHECK trainable events",info["trainable_events"],
                      "human YES",info["target_counts"].get("human_yes",0),"NO",info["target_counts"].get("human_no",0),
                      "weight-0 annotations",info["target_counts"].get("human_uncertain",0),flush=True)
                if feature_report is None:
                    train_progress(out,"rfe_features",total=trials)
                    names,feature_report=RF.select_features(X,y,meta["folds"],meta["hard"],RAW,work/"rfe",threads(),weights=w)
                    validate_feature_schema_accessors(names)
                    atomic_json(out/"selected_features.json",feature_report)
                    print("RFE COMPLETE",len(names),"features",flush=True)
                X=RF.transform(X,RF.base_columns(RAW),names)
                np.save(work/f"{shape}_hard.npy",meta["hard"],allow_pickle=False)
                info.update(selected_features=len(names))
                del meta
            elif selflearn_regression:
                meta={}
                X,y,w,info=assemble(st,False,matrix_meta=meta,selflearn_data=selflearn_data)
                atomic_json(out/"label_summary.json",{**matrices,shape:info})
                if not info.get("trainable_events"):
                    raise RuntimeError("V10 self-learning regression: no trainable TAP/SWIPE events")
                for kind in ("TAP","SWIPE"):
                    subset=info["by_kind"].get(kind,{})
                    if not subset.get("unique_trainable_events"):
                        raise RuntimeError(f"V10 self-learning regression: no trainable {kind} events")
                present_subtypes={subtype(r["kind"],r["path"]) for r in dev if r["kind"]=="TAP"}
                for subtype in ("soft","strong","mid","double","fast240","slowpinch"):
                    if subtype in present_subtypes and not info["by_subtype"].get(subtype,{}).get("unique_trainable_events"):
                        raise RuntimeError(f"V10 self-learning regression: no trainable {subtype} TAP events")
                if not info["target_counts"].get("negative_rows",0):
                    raise RuntimeError("V10 self-learning regression: no supervised negative rows")
                present_negative={r["kind"] for r in dev if r["kind"] in NEG}
                for negative_kind in present_negative:
                    if not info["by_kind"].get(negative_kind,{}).get("negative_rows"):
                        raise RuntimeError(f"V10 self-learning regression: no negative training rows for {negative_kind}")
                print("PREFLIGHT PASSED",shape,"V10 self-learning events",info["trainable_events"],
                      "unknown rows masked",info["target_counts"].get("unknown_rows",0),
                      "V10 CHECK annotations",sum(len(v) for v in selflearn_data["v10_check_reviews"].values()),
                      flush=True)
                if feature_report is None:
                    train_progress(out,"rfe_features",total=trials)
                    names,feature_report=RF.select_features(X,y,meta["folds"],meta["hard"],RAW,work/"rfe",threads(),weights=w)
                    validate_feature_schema_accessors(names)
                    atomic_json(out/"selected_features.json",feature_report)
                    print("RFE COMPLETE",len(names),"features",flush=True)
                X=RF.transform(X,RF.base_columns(RAW),names)
                np.save(work/f"{shape}_hard.npy",meta["hard"],allow_pickle=False)
                info.update(selected_features=len(names))
                del meta
            elif v2_session:
                meta={}
                X,y,w,info=assemble(st,shape=="wide",v2_reviews_by_sha,v2_gate["run"],meta)
                # Persist diagnostics BEFORE fitting. A failed preflight must
                # not waste an entire Optuna search or ask for more labels.
                atomic_json(out/"label_summary.json",{**matrices,shape:info})
                counts=info["target_counts"]
                yes=counts.get("human_yes",0)
                covered=counts.get("human_v2_usable",0)
                if yes!=v2_gate["tap_decisions"]:
                    raise RuntimeError(f"V2 training snapshot did not consume every YES: {yes}/{v2_gate['tap_decisions']}")
                for kind in ("TAP","SWIPE"):
                    subset=info["by_kind"].get(kind,{})
                    count=subset.get("human_yes",0)
                    retained=subset.get("human_v2_usable",0)
                    if not count or retained/count<.80:
                        raise RuntimeError(f"Temporal target preflight: {kind} {retained}/{count} human YES anchors covered. Inspect label_summary.json; do not add more reviews blindly.")
                if n:=info.get("trainable_events",0):
                    print("PREFLIGHT PASSED",shape,"human YES supervised",covered,yes,
                          "full observed proxy cores",counts.get("human_v2_full_proxy_core",0),
                          "partial",counts.get("human_v2_partial",0),"unique events",n,flush=True)
                else:
                    raise RuntimeError("Temporal target preflight: no unique usable events")
                if feature_report is None:
                    train_progress(out,"rfe_features",total=trials)
                    names,feature_report=RF.select_features(X,y,meta["folds"],meta["hard"],RAW,work/"rfe",threads(),weights=w)
                    validate_feature_schema_accessors(names)
                    atomic_json(out/"selected_features.json",feature_report)
                    print("RFE COMPLETE",len(names),"features",flush=True)
                X=RF.transform(X,RF.base_columns(RAW),names)
                np.save(work/f"{shape}_hard.npy",meta["hard"],allow_pickle=False)
                info.update(selected_features=len(names))
                del meta
            else:
                X,y,w,info=assemble(st,shape=="wide")
            for name,arr in (("X",X),("y",y),("w",w)):
                np.save(work/f"{shape}_{name}.npy",arr,allow_pickle=False)
            matrices[shape]=info
            del X,y,w
        atomic_json(schema,{"feature_names":names,"feature_count":len(names),"feature_map":{str(i):n for i,n in enumerate(names)}})
        atomic_json(out/"label_summary.json",matrices)
        train_progress(out,"validation",total=trials)
        val=validation_records(st,VALID,names=names) if cont else validation_records(st,VALID)
        study=optuna.create_study(
            study_name="tap_event_regression",
            directions=["minimize","maximize","minimize"],
            sampler=optuna.samplers.TPESampler(seed=SEARCH_SEED,n_startup_trials=4),
            storage="sqlite:///"+str((out/"optuna_study.sqlite3").resolve()))
        # Use both exporter-supported continuous tree regression families.
        # Seed a small set spanning the budget and asymmetric protection
        # weights. Avoid spending 10 trials on near-identical weak models.
        seeds=([
            ("xgb","tight",3,100,4.,1.),
            ("lgbm","tight",4,100,4.,1.5),
            ("xgb","tight",4,72,6.,2.),
            ("lgbm","tight",3,144,6.,2.),
        ] if selflearn_regression else [
            ("xgb","tight",3,100,4.,1.),
            ("lgbm","wide",4,100,4.,2.),
            ("xgb","wide",4,72,6.,2.),
            ("lgbm","tight",3,144,6.,1.),
        ]) if cont else [("xgb","tight",3,100,1.5,1.)]
        for family,shape,depth,trees,core,hard in seeds[:trials]:
            seed=dict(target_shape=shape,max_depth=depth,n_estimators=trees,
                core_weight=core,learning_rate=.10,
                subsample=.9,colsample_bytree=.9,reg_lambda=2.,reg_alpha=.001)
            if cont:seed.update(family=family,hard_weight=hard)
            if family=="xgb":seed["min_child_weight"]=8.
            else:seed.update(num_leaves=8,min_child_samples=24)
            study.enqueue_trial(seed)

        def objective(trial):
            family=trial.suggest_categorical("family",["xgb","lgbm"]) if cont else "xgb"
            shape=trial.suggest_categorical("target_shape",["tight"] if selflearn_regression else ["tight","wide"])
            larger=budget>BUDGET
            depth=trial.suggest_int("max_depth",2,(7 if larger else 5) if cont else 4)
            leaves=None
            if family=="lgbm":
                leaves=min(2**depth,trial.suggest_int("num_leaves",4,64 if larger else 24))
            if cont:
                # Only try tree counts that can fit the static payload budget:
                # a full depth-d XGBoost tree has 2^(d+1)-1 nodes, a LightGBM
                # tree 2*leaves-1. The exact exporter size is still checked.
                nodes=2*leaves-1 if leaves else 2**(depth+1)-1
                fit=int(budget/(NODE_BYTES*nodes))
                ceiling=24+4*max(0,(min(fit,800 if larger else 192)-24)//4)
                trees=trial.suggest_int("n_estimators",24,ceiling,step=4)
            else:
                trees=trial.suggest_int("n_estimators",24,144,step=4)
            core=trial.suggest_float("core_weight",.75 if cont else 1.5,12.,log=True)
            hard=trial.suggest_float("hard_weight",.75,5.,log=True) if cont else 1.
            params=dict(n_estimators=trees,max_depth=depth,
                learning_rate=trial.suggest_float("learning_rate",.035,.20,log=True),
                subsample=trial.suggest_float("subsample",.75,1.),
                colsample_bytree=trial.suggest_float("colsample_bytree",.65,1.),
                reg_lambda=trial.suggest_float("reg_lambda",.1,24.,log=True),
                reg_alpha=trial.suggest_float("reg_alpha",.001,1.,log=True),
                random_state=SEARCH_SEED,n_jobs=threads(),max_bin=128)
            if family=="xgb":
                params.update(min_child_weight=trial.suggest_float("min_child_weight",2.,64.,log=True),
                              tree_method="hist")
                model=XGBRegressor(objective="reg:squarederror",**params)
            else:
                # Bound the leaf count independently of depth for a
                # flexible asymmetric tree within the flash budget.
                params.update(num_leaves=leaves,
                              min_child_samples=trial.suggest_int("min_child_samples",8,128,log=True),
                              subsample_freq=1,verbosity=-1,deterministic=True,force_col_wise=True)
                model=LGBMRegressor(objective="regression",**params)
            train_progress(out,"optuna",len(reports),total=trials,trial=trial.number+1)
            X,y,w=[np.load(work/f"{shape}_{name}.npy",mmap_mode="r",allow_pickle=False) for name in ("X","y","w")]
            # Continuous weight schedule; no thresholded classification target.
            weights=w*(1.+(core-1.)*y*y) if cont else w*np.where(y==1,core,1.)
            if cont:
                hard_mask=np.load(work/f"{shape}_hard.npy",mmap_mode="r",allow_pickle=False)
                weights*=np.where(hard_mask,hard,1.)
            model.fit(X,y,sample_weight=weights)
            size=int(estimate_compact_tree_payload(model)["total_static_data_bytes"])
            row=dict(trial=trial.number,model=f"regression-{family}-{shape}-d{depth}-n{trees}",
                     family=family,bytes=size,target_shape=shape,core_weight=core,hard_weight=hard,
                     feature_count=len(names),params=params,data=matrices[shape])
            if size>budget:
                row["skipped"]="over budget"
                reports.append(row);atomic_json(out/"progress.json",reports)
                trial.set_user_attr("size_bytes",size)
                print("OVER BUDGET",trial.number,size,flush=True)
                raise optuna.TrialPruned(f"{budget//1024} KiB budget")
            m=metrics(model,val,"nominal",cadence_proxy=cont)
            stress=metrics(model,val,"stress",cadence_proxy=cont)
            if not m["matched"] or not stress["matched"]:
                # A model that never fires has no false activations and would
                # pass every protection cap. It is not a candidate.
                row.update(nominal=m,placement=stress,skipped="silent: no fold-4 taps found")
                reports.append(row);atomic_json(out/"progress.json",reports)
                trial.set_user_attr("size_bytes",size)
                print("SILENT MODEL REJECTED",trial.number+1,flush=True)
                raise optuna.TrialPruned("silent model")
            key=rank(m,stress,caps,size)
            protection={"nominal":cap_details(m,caps),"placement":cap_details(stress,caps)}
            row.update(nominal=m,placement=stress,passes_caps=bool(key[0]),rank_key=list(key),
                       protection=protection,cap_violation=float(-key[1]))
            trial.set_user_attr("size_bytes",size)
            trial.set_user_attr("passes_caps",bool(key[0]))
            trial.set_user_attr("nominal_recall",float(m["recall"]))
            trial.set_user_attr("placement_recall",float(stress["recall"]))
            trial.set_user_attr("four_fraction",float(m["four_fraction"]))
            trial.set_user_attr("peak_near_one_fraction",float(m["peak_near_one_fraction"]))
            # Keep the original fitted model for each viable trial; do not
            # refit after selecting against fold 4 and change its measured behavior.
            model_path=_save_candidate(model,out,trial.number,names)
            candidates.append((key,row,model_path))
            reports.append(row);atomic_json(out/"progress.json",reports)
            print("OPTUNA",trial.number+1,"/",trials,row["model"],size,
                  "recall",m["recall"],"proxy_four" if cont else "four",m["four_fraction"],
                  "strict_four",m["strict_four_observed_fraction"],"caps",key[0],
                  "stress_recall",stress["recall"],"violation",float(-key[1]),flush=True)
            print("PROTECTION",json.dumps(protection,separators=(",",":")),flush=True)
            # Multi-objective search: violation, worst recall / robust peak
            # coverage, model size. Final ranking keeps caps first.
            return float(-key[1]),float(key[2]),float(size)

        def after_trial(study,trial):
            atomic_json(out/"optuna_trials.json",[
                dict(number=z.number,state=z.state.name,params=z.params,
                     values=list(z.values) if z.values is not None else None,
                     metrics=z.user_attrs) for z in study.trials
                if z.state.is_finished()])
            train_progress(out,"optuna",len(reports),total=trials,trial=trial.number+1)
        study.optimize(objective,n_trials=trials,n_jobs=1,callbacks=[after_trial],
                       show_progress_bar=False)
        if not candidates:raise RuntimeError(f"No regression model within {budget//1024} KiB found any fold-4 taps")
        candidates.sort(key=lambda x:(x[0],-x[1]["trial"]),reverse=True)
        selected=[];export_errors=[]
        # Continue down the ranking if any C export is rejected. Every
        # selected candidate must pass actual exporter validation and size.
        for key,row,model_path in candidates:
            if len(selected)>=TOP_MODELS:break
            number=len(selected)+1
            train_progress(out,"export",len(reports),exported=len(selected),export_total=TOP_MODELS)
            model=load(model_path)["model"]
            folder=out/f"rank_{number:02d}"
            try:
                detail=_export_candidate(model,row,folder,schema,caps,names,budget)
            except Exception as exc:
                export_errors.append(dict(trial=row["trial"],error=str(exc)))
                shutil.rmtree(folder,ignore_errors=True)
                print("EXPORT REJECTED",row["trial"],str(exc),flush=True)
                continue
            selected.append(dict(rank=number,folder=folder.name,**detail))
            del model
        if not selected:raise RuntimeError("No model passed validated C export: "+str(export_errors[:3]))
        winner=selected[0]
        for name in ("TAP_EVENT.h","model.joblib","model_info.json"):
            shutil.copyfile(out/winner["folder"]/name,out/name)
        report={"id":stamp,"pipeline":SELFLEARN_REGRESSION_POLICY if selflearn_regression else V10_CHECK_POLICY if v10c else REGRESSION_POLICY,"winner":winner,"trials":reports,"caps":caps,
                "size_bytes":winner["size_bytes"],"export":winner["export"],
                "round":st.get("round"),"snapshot_sha256":digest((out/"events.json").read_bytes()),
                "status":winner["status"],"review_revision":review_at_fit,"fit_revision":fit_at_fit,
                "budget_bytes":budget,
                "tap_score_v2_session":v2_session,"tap_score_v2_review":v2_snapshot,"v10_check":v10c_summary,
                "selflearn_run":selflearn_data["run"] if selflearn_regression else None,
                "selflearn_regression":({"gate":selflearn_gate,"review_revision":review_at_fit,
                    "v10_check_summary":selflearn_data["v10_check_summary"],
                    "v10_check_annotations":sum(len(v) for v in selflearn_data["v10_check_reviews"].values()),
                    "v10_check_digest":selflearn_data["v10_check_digest"]}
                    if selflearn_regression else None),
                "label_snapshot":v2_snapshot,
                "readiness":winner["readiness"],"selected_models":selected,
                "search":{"method":"Optuna TPE multi-objective temporal regression (XGBoost and LightGBM)" if cont else "Optuna TPE temporal regression","requested_trials":trials,
                    "completed_trials":len(reports),"within_budget":len(candidates),
                    "requested_models":TOP_MODELS,"exported_models":len(selected),
                    "export_errors":export_errors,"threshold_optimized":False},
                "validation_fold":VALID,"final_fold":FINAL,
                "reference":("V10 self-learning final tri-state labels from development folds; original V10 continuous event profiles; -1 rows receive zero training weight; fold 4 used only for model selection" if selflearn_regression else
                    "fixed negative recording protocol; repaired pointer / rhythm / sensor proxy for positive event timing; fold 4 used for selection"),
                "target_policy":(CT.SELFLEARN_TARGET_POLICY if selflearn_regression else
                    (VC.POLICY+" + "+CT.TARGET_POLICY) if v10c else CT.TARGET_POLICY if v2_session else "legacy measured ACC core"),
                "feature_policy":RF.CONTINUOUS_POLICY if cont else "legacy fixed features",
                "feature_count":len(names),
                "label_diagnostics":matrices,
                "four_sample_metric":("Cadence-adjusted 2–4 observed-row Q20 moving-mean proxy; strict four-row availability and success reported separately" if cont else "Strict four observed rows at nominal cadence; not verified device inference runs"),
                "peak_metric":"fraction of reference TAP events with a model readiness peak >= 0.98 in the event window",
                "firmware":"Device rule remains four inference runs. Historical host logs lack verified inference counters; cadence-adjusted replay is approximate, gaps reset it, and no missing feature vectors are synthesized. FP exposure uses observed proxy duration; >=80% coverage per represented negative subtype. Firmware parity unverified; not deployed"}
        atomic_json(out/"report.json",report)
        st.set("latest_student",stamp)
        train_progress(out,"mining",len(reports),total=trials,exported=len(selected),export_total=TOP_MODELS)
        if cont:
            report["mining"]={"skipped":("V10 self-learning owns label updates; uncertain rows remain weight-zero" if selflearn_regression else
                "V10 CHECK owns label checking" if v10c else "TAP SCORE V2 owns the next active-learning anchor queue")}
        else:
            try:
                report["mining"]=mine_student(st,load(out/"model.joblib")["model"],stamp)
            except Exception as exc:
                report["mining"]={"error":str(exc)}
                print("MINING FAILED",str(exc),flush=True)
        atomic_json(out/"report.json",report)
        train_progress(out,"packaging",len(reports),total=trials,exported=len(selected),export_total=TOP_MODELS)
        _bundle(out)
        train_progress(out,"complete",len(reports),total=trials,exported=len(selected),export_total=TOP_MODELS)
        print("TRAIN COMPLETE",stamp,report["status"],"exported",len(selected),flush=True)
    except BaseException as exc:
        train_progress(out,"failed",len(reports),error=str(exc))
        raise
    finally:
        shutil.rmtree(work,ignore_errors=True)

def final_eval(st):
    stamp=st.get("latest_student")
    if not stamp:raise RuntimeError("Train first")
    if st.get("final_used"):raise RuntimeError("Final holdout already opened")
    out=st.path/"students"/stamp
    saved=json.loads((out/"report.json").read_text())
    if saved.get("pipeline")=="v10-selflearn-temporal-regression-v1":
        if not saved.get("readiness",{}).get("passed"):
            raise RuntimeError("Development-fold readiness thresholds were not met; the final holdout remains sealed")
        from . import selflearn as M,selflearn_review as H,v10_check as VC
        latest,_,_=M.completed_round(st)
        current_review_revision,_=H.snapshot(st,saved["selflearn_run"])
        try:current_v10_digest=VC.annotations_digest(st)
        except (ValueError,RuntimeError,OSError,KeyError):current_v10_digest=None
        expected_v10_digest=saved.get("selflearn_regression",{}).get("v10_check_digest")
        if (latest["run"]!=saved["selflearn_run"] or current_review_revision!=saved.get("review_revision")
                or current_v10_digest!=expected_v10_digest):
            raise RuntimeError("V10 self-learning round, reviews, or V10 CHECK answers changed after training; retrain before opening the final holdout")
    # One-shot lock BEFORE reading final signals; even a failed eval consumes
    # the final holdout for development purposes.
    st.set("final_used",{"student":stamp,"time":time.time()})
    if saved.get("pipeline","").startswith("legacy-f1-"):
        from .binary_f1 import final_eval as binary_final_eval
        binary_final_eval(st,stamp)
        return
    model=load(out/"model.joblib")["model"]
    names=None
    if saved.get("feature_policy") in (RF.POLICY,RF.CONTINUOUS_POLICY):
        schema=json.loads((out/"feature_schema.json").read_text())
        names=schema["feature_names"]
    rec=(validation_records(st,FINAL,final=True,names=names) if names is not None
         else validation_records(st,FINAL,final=True))
    from . import continuous_tap as CT
    cadence_proxy=saved.get("target_policy") in (TT.POLICY,TT.ROBUST_POLICY,CT.TARGET_POLICY,CT.SELFLEARN_TARGET_POLICY)
    report={"nominal":metrics(model,rec,"nominal",cadence_proxy=cadence_proxy),
            "placement":metrics(model,rec,"stress",cadence_proxy=cadence_proxy),
            "reference":"weak repaired pointer/rhythm proxy; no physical truth",
            "firmware_parity_verified":False}
    atomic_json(out/"final_report.json",report)
    print("FINAL EVALUATION COMPLETE",stamp,flush=True)
