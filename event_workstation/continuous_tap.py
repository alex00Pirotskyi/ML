"""Continuous TAP supervision derived from V10's impact confidence.

No state column, binary learner or thresholded model label is consumed.
Human YES/NO/UNCERTAIN are event annotations, not row-classification targets.
V10's original continuous profile is retained as a control; the plateau
variant adapts the high-score duration to the observed logging cadence.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

from . import engine as E, log_cadence as LC, regression_features as RF
import tap_f1_augment as AUG
import unified_tap_labeler_deterministic as V10

POLICY="v10-continuous-score-v2-matched-augmentation"
LEGACY_CONTINUOUS_POLICIES={"v10-continuous-score-v1"}


def is_continuous_policy(value):
    return value==POLICY or value in LEGACY_CONTINUOUS_POLICIES
TARGET_POLICY="v10-continuous-readiness-v1"
WARMUP=1100.


def v10_seed(df,path,kind):
    """Read the legacy deterministic impact shape, never its state labels."""
    n=len(df)
    if kind in E.NEG:
        return np.zeros(n,np.float32),np.zeros(n,np.int64)
    path=Path(path)
    rep,events,_,out=V10.process_positive_file(path,path.parent.parent,path,1,
                                               strict_motion=kind=="SWIPE")
    if not np.array_equal(df["Timestamp"].to_numpy(),out["Timestamp"].to_numpy()):
        raise RuntimeError("V10 continuous profile changed row alignment: "+str(path))
    seed=out["regression"].to_numpy(np.float32)
    ids=out["tap_id"].to_numpy(np.int64)
    if not np.isfinite(seed).all() or np.any((seed<0)|(seed>1)):
        raise RuntimeError("Invalid V10 continuous confidence: "+str(path))
    return seed,ids


def event_spans(ids):
    """Return the exact original V10 event identities, not merged runs."""
    ids=np.asarray(ids)
    cuts=np.r_[0,np.flatnonzero(np.diff(ids)!=0)+1,len(ids)]
    return [(int(a),int(b)) for a,b in zip(cuts,cuts[1:]) if b>a and ids[a]>0]


def profile(t,k,cadence,lo,hi,flat):
    """Short observed-row score shape around the exact impact anchor.

    The Gaussian control uses the original V10 sigma=2 row shape.
    A plateau is shaped to span approximately four device runs, not
    assumed to prove consecutive firmware inference runs.
    """
    if k<lo or k>=hi:return np.empty(0,int),np.empty(0,np.float32)
    # Never assign labels across a large logging gap.
    a=k
    while a>lo and k-a<6 and 0<=t[a]-t[a-1]<=cadence.gap_ms:a-=1
    b=k+1
    while b<hi and b-k<7 and 0<=t[b]-t[b-1]<=cadence.gap_ms:b+=1
    ix=np.arange(a,b)
    if flat:
        before=(cadence.window-1)//2
        left=k-before
        right=left+cadence.window-1
        dist=np.maximum(np.maximum(left-ix,ix-right),0)
        # A fast, smooth release; 1.0 at the observed impact and core.
        val=np.exp(-.5*(dist/1.)**2)
        val[dist>3]=0.
    else:
        val=np.exp(-.5*((ix-k)/2.)**2)
    return ix,val.astype(np.float32)


def build(t,seed,ids,reviews,kind,score=None,flat=False):
    """Continuous labels, separate sample weights and audited review coverage.

    Keep V10's full continuous evidence, including background negatives.
    Model-only hypotheses are not positives. Mask a local unsupported
    high-score peak until reviewed. Human confirmations/rejections override
    the corresponding event, not the whole recording.
    """
    t=np.asarray(t,dtype=np.float64)
    seed=np.asarray(seed,dtype=np.float32);ids=np.asarray(ids,dtype=np.int64)
    n=len(t)
    if seed.shape!=(n,) or ids.shape!=(n,) or not np.isfinite(seed).all() or np.any((seed<0)|(seed>1)):
        raise ValueError("Invalid continuous seed")
    if not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid recording timestamps")
    if score is not None:
        score=np.asarray(score,dtype=np.float32)
        if score.shape!=(n,) or not np.isfinite(score).all() or np.any((score<0)|(score>1)):
            raise ValueError("Invalid continuous OOF score")
    if kind in E.NEG:
        return np.zeros(n,np.float32),np.ones(n,np.float32),[],Counter()
    if kind not in E.POS:raise ValueError("Invalid TAP category")
    cadence=LC.estimate(t)
    y=seed.copy();w=np.ones(n,np.float32)
    # Preserve the conservative V10 negatives next to TAPs rather than
    # ignoring the entire waveform. Downweight near-edge background.
    spans=event_spans(ids)
    for a,b in spans:
        w[max(0,a-5):min(n,b+5)]*=.5
        w[a:b]=1.
    stats=Counter(recordings=1,v10_events=len(spans))
    explicit_no=np.zeros(n,bool);explicit_unknown=np.zeros(n,bool)
    human_yes=[];trace=[]
    replaced=set()
    # Review identity is stored independently of score runs and remains
    # compatible with every earlier session.
    for review in reviews:
        lo,hi,d=int(review["lo"]),int(review["hi"]),int(review["decision"])
        if not 0<=lo<=hi<n or d not in (-1,0,1):
            raise ValueError("Invalid review anchor")
        stats[{1:"human_yes",0:"human_no",-1:"human_uncertain"}[d]]+=1
        if d==1:
            # The exact reviewed interval is authoritative. Use its
            # strongest continuous evidence only to resolve old multi-row reviews.
            evidence=seed if score is None else np.maximum(seed,score)
            k=lo+int(np.argmax(evidence[lo:hi+1]))
            human_yes.append((k,review))
        elif d==0:
            explicit_no[lo:hi+1]=True
        else:
            explicit_unknown[lo:hi+1]=True
    # Associate a review with an original V10 event only when it overlaps
    # the event's identity. Do not erase a neighboring genuine tap.
    associations={}
    for k,r in human_yes:
        if not spans:break
        # The review UI may place an exact anchor on a nearby score maximum
        # just outside the original V10 support. Associate only the nearest
        # original event and only within a small observed neighborhood.
        nearest=min(spans,key=lambda ab:abs(t[k]-t[min(max(k,ab[0]),ab[1]-1)]))
        a,b=nearest
        if abs(t[k]-t[min(max(k,a),b-1)])<=20.:
            associations[r["seq"]]=nearest
    for a,b in spans:
        local_yes=[(k,r) for k,r in human_yes if associations.get(r["seq"])==(a,b)]
        if local_yes:
            replaced.add((a,b));y[a:b]=0.;w[a:b]=.5
        elif explicit_no[a:b].any():
            # A human negative within the original event vetoes its seed.
            replaced.add((a,b));y[a:b]=0.;w[a:b]=3.
        elif explicit_unknown[a:b].any():
            replaced.add((a,b));y[a:b]=-1.;w[a:b]=0.
        elif flat:
            k=a+int(np.argmax(seed[a:b]))
            # Keep the exact V10 event center and constrain the shape to
            # the midpoint of adjacent event identities.
            j=spans.index((a,b))
            left=0 if j==0 else (spans[j-1][1]+a)//2
            right=n if j+1==len(spans) else (b+spans[j+1][0])//2
            ix,val=profile(t,k,cadence,left,right,True)
            y[a:b]=0.;y[ix]=np.maximum(y[ix],val)
            w[ix]=np.maximum(w[ix],.75)
        if score is not None and (a,b) not in replaced:
            k=a+int(np.argmax(seed[a:b]))
            support=float(np.max(score[max(0,k-2):min(n,k+3)]))
            # A teacher disagreement does not delete V10's proven labels.
            w[a:b]*=.5+.5*support
            stats["v10_retained_with_low_support"]+=int(support<.5)
    # Preserve the legacy background, except for unsupported model peaks
    # far from V10 events. This is uncertainty, not automatic positive truth.
    if score is not None:
        known=(ids>0)|(y>0)
        near=known.copy()
        for offset in range(1,5):
            near[offset:]|=known[:-offset];near[:-offset]|=known[offset:]
        suspect=(score>=.5)&~near
        mask=suspect.copy()
        for offset in (1,2):
            mask[offset:]|=suspect[:-offset];mask[:-offset]|=suspect[offset:]
        mask&=~near
        y[mask]=-1.;w[mask]=0.
        stats["model_disagreement_rows"]=int(mask.sum())
    # A rejected model-only event supplies actual local negative evidence.
    # Do not overwrite any other V10 event or a confirmed/uncertain anchor.
    for review in reviews:
        if int(review["decision"])!=0:continue
        lo,hi=int(review["lo"]),int(review["hi"])
        if (ids[lo:hi+1]>0).any():continue
        k=(lo+hi)//2
        ix,_=profile(t,k,cadence,0,n,False)
        nearby_yes=np.zeros(n,bool)
        for center,_ in human_yes:
            nearby_yes[max(0,center-4):min(n,center+5)]=True
        ix=ix[(ids[ix]==0)&~nearby_yes[ix]&~explicit_unknown[ix]&(np.abs(t[ix]-t[k])<=20.)]
        y[ix]=0.;w[ix]=3.
    # A manually confirmed missed TAP is not forced to be a V10 event.
    # Use a short continuous profile, and bound it by all other event centers.
    centers=sorted(set([a+int(np.argmax(seed[a:b])) for a,b in spans if (a,b) not in replaced]
                       +[k for k,_ in human_yes]))
    for k,review in sorted(human_yes,key=lambda x:x[0]):
        if t[k]<WARMUP or explicit_no[k] or explicit_unknown[k]:
            reason="warmup" if t[k]<WARMUP else "review_conflict"
            stats["human_v2_rejected:"+reason]+=1
            trace.append(dict(id=review["seq"],peak=k,usable=False,reason=reason))
            continue
        j=centers.index(k)
        left=0 if j==0 else (centers[j-1]+k)//2+1
        right=n if j+1==len(centers) else (k+centers[j+1])//2+1
        ix,val=profile(t,k,cadence,left,right,flat)
        keep=~(explicit_no[ix]|explicit_unknown[ix])
        ix,val=ix[keep],val[keep]
        y[ix]=val;w[ix]=3.
        y[k]=1.;w[k]=3.
        stats["human_v2_usable"]+=1
        high=int(np.count_nonzero(val>=.85))
        full=high>=cadence.window
        stats["human_v2_full_proxy_core"]+=int(full)
        stats["human_v2_partial"]+=int(not full)
        trace.append(dict(id=review["seq"],peak=k,usable=True,reason="continuous_human_profile",core_rows=high))
    # Only reviewed points are hard overrides; all targets are float scores.
    y[explicit_no]=0.;w[explicit_no]=3.
    y[explicit_unknown]=-1.;w[explicit_unknown]=0.
    y[t<WARMUP]=-1.;w[y<0]=0.
    stats["unique_trainable_events"]=sum(bool(np.any(y[a:b]>0)) for a,b in spans if (a,b) not in replaced)+stats["human_v2_usable"]
    stats["untrainable_events"]=stats["human_yes"]-stats["human_v2_usable"]
    stats["core_rows"]=int((y==1).sum())
    stats["positive_rows"]=int((y>0).sum())
    stats["negative_rows"]=int((y==0).sum())
    stats["unknown_rows"]=int((y<0).sum())
    stats["fractional_rows"]=int(((y>0)&(y<1)).sum())
    return y,w,trace,stats


def prepare(df,path,row,names,raw,cache):
    """Cache immutable V10 scores and firmware-compatible feature vectors."""
    key=E.digest(json.dumps([POLICY,V10.SCRIPT_VERSION,names,raw,AUG.VERSION],
                            sort_keys=True).encode())[:20]
    local=Path(cache)/key;local.mkdir(parents=True,exist_ok=True)
    target=local/(row["sha"]+".npz")
    timestamp=df["Timestamp"].to_numpy(np.int64)
    if not target.exists():
        seed,ids=v10_seed(df,path,row["kind"])
        cols=RF.base_columns(raw)
        x=RF.transform(RF.base_fields(df,raw),cols,names)
        aug=RF.transform(RF.base_fields(df,raw,AUG.draw(Path(path).name)),cols,names)
        tmp=target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,seed=seed,ids=ids,timestamp=timestamp,x=x,aug=aug)
        tmp.replace(target)
    with np.load(target,allow_pickle=False) as z:
        if not np.array_equal(timestamp,z["timestamp"]):raise RuntimeError("Continuous cache timestamp mismatch")
        seed=z["seed"].copy();ids=z["ids"].copy()
    return dict(row=row,feature=target,seed=seed,ids=ids,ts=timestamp,t=(timestamp-timestamp[0]).astype(float))


def training_pool(items,max_rows=650000):
    xs=[];ys=[];ws=[];priorities=[]
    for item in items:
        row=item["row"];t=item["t"]
        y,w,_,_=build(t,item["seed"],item["ids"],item.get("human",[]),row["kind"])
        if row["kind"] in E.NEG:
            w*=3. if row.get("subtype") in ("fist","hand") else 2. if row.get("subtype")=="finger" else 1.
        keep=(y>=0)&(t>=WARMUP)
        # Retain every nonzero target and every manually resolved point.
        keep&=((np.arange(len(y))%2==0)|(y>0)|(w>=3))
        if not keep.any():continue
        priority=(y[keep]>0)|(w[keep]>=3)
        with np.load(item["feature"],allow_pickle=False) as z:
            # Match the final student's original + placement-augmented mix.
            for key,variant_weight in (("x",1.),("aug",.7)):
                xs.append(z[key][keep])
                ys.append(y[keep])
                ws.append(w[keep]*variant_weight)
                priorities.append(priority.copy())
    X=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws)
    priority=np.concatenate(priorities)
    if len(y)>max_rows:
        rng=np.random.default_rng(20261215)
        fixed=np.flatnonzero(priority);rest=np.flatnonzero(~priority)
        room=max(50000,max_rows-len(fixed))
        ix=np.sort(np.r_[fixed,rng.choice(rest,min(len(rest),room),replace=False)])
        X,y,w=X[ix],y[ix],w[ix]
    if not np.any(y>0) or not np.any(y==0):
        raise RuntimeError("Continuous score fit lacks positive or background evidence")
    # Smooth importance as a function of the continuous score, not class weight.
    return X,y,w*(1.+5.*y*y)


def fit(items,threads):
    X,y,w=training_pool(items)
    model=LGBMRegressor(objective="regression",n_estimators=240,num_leaves=24,
                        max_depth=7,learning_rate=.07,min_child_samples=24,
                        n_jobs=threads,verbosity=-1,deterministic=True,
                        force_col_wise=True,random_state=20261215)
    model.fit(X,y,sample_weight=w)
    return model,len(y)


def predict(model,x):
    return np.clip(model.booster_.predict(x,num_threads=1),0.,1.).astype(np.float32)
