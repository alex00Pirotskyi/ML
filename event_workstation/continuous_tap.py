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

POLICY="v10-continuous-score-v1"
TARGET_POLICY="v10-continuous-readiness-v1"
SELFLEARN_TARGET_POLICY="v10-selflearn-continuous-readiness-v1"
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
        # A direct human answer weighs 3; a label inferred for a whole checked
        # group (V10 CHECK) may carry the weight of an ordinary V10 label.
        weight=float(review.get("weight",3.))
        if not 0.<weight<=3.:raise ValueError("Invalid review weight")
        y[ix]=val;w[ix]=weight
        y[k]=1.;w[k]=weight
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



def _runs(mask):
    mask=np.asarray(mask,dtype=bool)
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2])]


def build_selflearn(t,seed,ids,state,ml_prob=None,selflearn_reviews=(),
                    v10_check_reviews=(),kind="TAP",human_mask=None,certainty=None):
    """Build regression targets from the ORIGINAL V10 self-learning output.

    V10 self-learning remains the sole automatic labeler. Its final tri-state
    labels are consumed downstream: -1 is excluded (weight 0), 0 is background,
    and 1 preserves/recovers a tap event. The original V10 continuous profile
    supplies the temporal shape. Explicit V10 CHECK answers are optional
    additional review evidence; they never replace the self-learning labels.
    """
    t=np.asarray(t,dtype=np.float64)
    seed=np.asarray(seed,dtype=np.float32)
    ids=np.asarray(ids,dtype=np.int64)
    state=np.asarray(state,dtype=np.int8)
    n=len(t)
    if seed.shape!=(n,) or ids.shape!=(n,) or state.shape!=(n,):
        raise ValueError("Self-learning target arrays must align with timestamps")
    if not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid recording timestamps")
    if not np.isfinite(seed).all() or np.any((seed<0)|(seed>1)):
        raise ValueError("Invalid V10 continuous seed")
    if not np.isin(state,(-1,0,1)).all():
        raise ValueError("Self-learning state must contain only -1, 0, and 1")
    if ml_prob is None:
        prob=np.zeros(n,dtype=np.float32)
    else:
        prob=np.asarray(ml_prob,dtype=np.float32)
        if prob.shape!=(n,) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):
            raise ValueError("Invalid self-learning probability")
    if certainty is not None:
        certainty=np.asarray(certainty,dtype=np.float32)
        if certainty.shape!=(n,) or not np.isfinite(certainty).all():
            raise ValueError("Invalid self-learning certainty")
    human_mask=np.zeros(n,dtype=bool) if human_mask is None else np.asarray(human_mask,dtype=bool)
    if human_mask.shape!=(n,):raise ValueError("Invalid self-learning human-review mask")
    if kind in E.NEG:
        y=np.zeros(n,dtype=np.float32);w=np.ones(n,dtype=np.float32)
        return y,w,[],Counter(recordings=1,negative_rows=n,positive_rows=0,unknown_rows=0)
    if kind not in E.POS:raise ValueError("Invalid TAP category")

    cadence=LC.estimate(t)
    spans=event_spans(ids)
    evidence=np.maximum(seed,prob)
    y=seed.copy()
    w=np.ones(n,dtype=np.float32)
    # Known self-learning background must never inherit positive V10 shoulders.
    # Unknown (-1) rows are masked; human YES reviews may explicitly override
    # known background only inside their reviewed region.
    y[state==0]=0.;w[state==0]=1.
    y[state<0]=-1.;w[state<0]=0.
    stats=Counter(recordings=1,v10_events=len(spans),
                  selflearn_positive_rows=int(np.count_nonzero(state==1)),
                  selflearn_negative_rows=int(np.count_nonzero(state==0)),
                  selflearn_unknown_rows=int(np.count_nonzero(state<0)))
    if certainty is not None:
        known=state>=0
        stats["mean_selflearn_certainty_milli"]=int(round(1000.*float(certainty[known].mean()))) if known.any() else 0

    supports=[]
    for a,b in spans:
        k=a+int(np.argmax(evidence[a:b]))
        ix,_=profile(t,k,cadence,0,n,False)
        supports.append((a,b,k,ix))

    def event_mask(lo,hi):
        mask=np.zeros(n,dtype=bool)
        mask[max(0,lo):min(n,hi+1)]=True
        for a,b,k,ix in supports:
            if (a<=hi and b-1>=lo) or np.any((ix>=lo)&(ix<=hi)):
                mask[ix]=True
        # A review on a recovered self-learning event must cover its temporal
        # profile too, not only the short positive core rows.
        for k in centers:
            if lo<=k<=hi:
                ix,_=profile(t,k,cadence,0,n,False)
                mask[ix]=True
        return mask

    def normalize(items,source):
        out=[]
        for index,r in enumerate(items or []):
            lo,hi,d=int(r["lo"]),int(r["hi"]),int(r["decision"])
            src=str(r.get("source",source))
            if src=="left_out":d=-1
            if not 0<=lo<=hi<n or d not in (-1,0,1):
                raise ValueError("Invalid review annotation")
            weight=float(r.get("weight",1. if src=="group_tap" or r.get("auto_batch") else 3.))
            if not 0.<weight<=3.:raise ValueError("Invalid review weight")
            anchors=[]
            if d==1:
                positive=r.get("positive") or [(lo,hi)]
                for pair in positive:
                    a,b=int(pair[0]),int(pair[1])
                    a=max(lo,0,a);b=min(hi,n-1,b)
                    if a<=b:
                        anchors.append(a+int(np.argmax(evidence[a:b+1])))
                if not anchors:anchors=[lo+int(np.argmax(evidence[lo:hi+1]))]
            out.append(dict(raw=r,lo=lo,hi=hi,decision=d,source=src,
                            weight=weight,anchors=anchors,index=index,external=source=="v10_check"))
        return out

    external=normalize(v10_check_reviews,"v10_check")
    internal=normalize(selflearn_reviews,"selflearn")
    all_reviews=external+internal
    base_centers=[]
    uncertain_event_mask=np.zeros(n,dtype=bool)
    for a,b,k,ix in supports:
        local=state[a:b]
        if np.all(local==0):
            y[ix]=0.;w[ix]=1.
            stats["v10_events_rejected_by_selflearn"]+=1
            continue
        if np.all(local<0):
            y[ix]=-1.;w[ix]=0.
            uncertain_event_mask[ix]=True
            stats["v10_events_uncertain"]+=1
            continue
        overridden=any(np.any((item["lo"]<=ix)&(ix<=item["hi"])) or
                       (a<=item["hi"] and b-1>=item["lo"])
                       for item in all_reviews)
        if not overridden:
            base_centers.append(k)
        w[max(0,a-5):min(n,b+5)]*=.5
        w[a:b]=1.
        stats["v10_events_retained_by_selflearn"]+=1

    y[state==0]=0.;w[state==0]=1.
    y[uncertain_event_mask]=-1.;w[uncertain_event_mask]=0.
    y[state<0]=-1.
    w[state<0]=0.

    auto_positive=np.zeros(n,dtype=bool)
    for review in selflearn_reviews:
        if review.get("auto_batch") and int(review.get("decision",0))==1:
            lo,hi=int(review["lo"]),int(review["hi"])
            if 0<=lo<=hi<n:auto_positive[lo:hi+1]=True
    recovered=[]
    recovered_mask=(state==1)&(ids==0)&(seed<=0)&~human_mask
    for a,b in _runs(recovered_mask):
        if b-a>9 or (b-a<3 and not auto_positive[a:b].any()):
            y[a:b]=-1.;w[a:b]=0.
            stats["unanchored_selflearn_positive_runs"]+=1
            continue
        k=a+int(np.argmax(evidence[a:b]))
        recovered.append((k,a,b))
    stats["selflearn_recovered_events"]=len(recovered)

    review_centers=[]
    for item in all_reviews:
        if item["decision"]!=1:continue
        for k in item["anchors"]:
            if item["external"] and human_mask[k]:continue
            if item["source"]=="group_tap" and np.any(state[max(0,k-4):min(n,k+5)]==1):
                continue
            review_centers.append(k)
    centers=sorted(set(base_centers+[k for k,_,_ in recovered]+review_centers))

    def bounds(k):
        j=int(np.searchsorted(centers,k))
        left=0 if j==0 else (centers[j-1]+k)//2+1
        right=n if j>=len(centers)-1 else (k+centers[j+1])//2+1
        return left,right

    trace=[]
    def apply_review(item):
        lo,hi,d=item["lo"],item["hi"],item["decision"]
        weight=item["weight"]
        external_source=item["external"]
        src=item["source"]
        eligible=np.ones(n,dtype=bool)
        if external_source:eligible&=~human_mask
        if d in (0,-1):
            mask=event_mask(lo,hi)
            if external_source:mask&=~human_mask
            if d==0:
                y[mask]=0.;w[mask]=weight
            else:
                y[mask]=-1.;w[mask]=0.
            stats[("v10_check_" if external_source else "selflearn_")+("no" if d==0 else "uncertain")]+=1
            trace.append(dict(source=src,decision=d,lo=lo,hi=hi,usable=True))
            return
        for k in item["anchors"]:
            if external_source and human_mask[k]:continue
            if src=="group_tap" and np.any(state[max(0,k-4):min(n,k+5)]==1):
                continue
            if weight>=3.:
                for a,b,ek,event_ix in supports:
                    if (a<=hi and b-1>=lo) or np.any((event_ix>=lo)&(event_ix<=hi)):
                        use=event_ix[~human_mask[event_ix]] if external_source else event_ix
                        y[use]=0.;w[use]=.5
            left,right=bounds(k)
            ix,val=profile(t,k,cadence,left,right,False)
            keep=eligible[ix]&(state[ix]>=0)&((state[ix]>0)|((ix>=lo)&(ix<=hi)))
            if external_source:keep&=~human_mask[ix]
            ix,val=ix[keep],val[keep]
            y[ix]=val;w[ix]=weight
            y[k]=1.;w[k]=weight
            trace.append(dict(source=src,decision=1,peak=k,usable=True,weight=weight))
        stats[("v10_check_" if external_source else "selflearn_")+"yes"]+=1

    for k,a,b in recovered:
        left,right=bounds(k)
        ix,val=profile(t,k,cadence,left,right,False)
        keep=state[ix]>0
        ix,val=ix[keep],val[keep]
        y[ix]=val;w[ix]=1.
        y[k]=1.;w[k]=1.
        trace.append(dict(source="selflearn_recovered",peak=k,lo=a,hi=b,usable=True))

    for item in external:apply_review(item)
    for item in internal:apply_review(item)

    y[t<WARMUP]=-1.
    w[y<0]=0.
    positive_centers=sorted(set(base_centers+[k for k,_,_ in recovered]+review_centers))
    usable_centers=[]
    for k in positive_centers:
        if 0<=k<n and y[k]>0 and t[k]>=WARMUP:
            if not usable_centers or all(abs(k-old)>2 for old in usable_centers):
                usable_centers.append(k)
    yes_anchors=sum(len(item["anchors"]) for item in all_reviews if item["decision"]==1)
    usable_anchors=sum(1 for item in all_reviews if item["decision"]==1
                       for k in item["anchors"] if 0<=k<n and y[k]>0 and t[k]>=WARMUP)
    stats["unique_trainable_events"]=len(usable_centers)
    stats["untrainable_events"]=max(0,yes_anchors-usable_anchors)
    stats["core_rows"]=int(np.count_nonzero(y>=.85))
    stats["positive_rows"]=int(np.count_nonzero(y>0))
    stats["negative_rows"]=int(np.count_nonzero(y==0))
    stats["unknown_rows"]=int(np.count_nonzero(y<0))
    stats["fractional_rows"]=int(np.count_nonzero((y>0)&(y<1)))
    return y.astype(np.float32),w.astype(np.float32),trace,stats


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
        with np.load(item["feature"],allow_pickle=False) as z:
            xs.append(z["aug"][keep])
        ys.append(y[keep]);ws.append(w[keep]);priorities.append((y[keep]>0)|(w[keep]>=3))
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
