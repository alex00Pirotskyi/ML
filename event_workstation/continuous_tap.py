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

from . import engine as E, log_cadence as LC, regression_features as RF, tap_evidence
import tap_f1_augment as AUG
import unified_tap_labeler_deterministic as V10

POLICY="v10-dual-view-regression-v3"
LEGACY_CONTINUOUS_POLICIES={"v10-continuous-score-v1","v10-continuous-score-v2-matched-augmentation"}


def is_continuous_policy(value):
    return value==POLICY or value in LEGACY_CONTINUOUS_POLICIES
TARGET_POLICY="v10-continuous-readiness-v2"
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


def profile(t,k,cadence,lo,hi,flat,*,extra_row=False):
    """Short observed-row score shape around the exact impact anchor.

    The Gaussian control uses the original V10 sigma=2 row shape.
    A plateau is shaped to span approximately four device runs, not
    assumed to prove consecutive firmware inference runs.
    """
    if k<lo or k>=hi:return np.empty(0,int),np.empty(0,np.float32)
    # Never assign labels across a large logging gap.
    a=k
    while a>lo and k-a<4 and 0<=t[a]-t[a-1]<=cadence.gap_ms:a-=1
    b=k+1
    while b<hi and b-k<5 and 0<=t[b]-t[b-1]<=cadence.gap_ms:b+=1
    ix=np.arange(a,b)
    if flat:
        before=(cadence.window-1)//2
        left=k-before
        right=left+cadence.window-1+int(extra_row)
        dist=np.maximum(np.maximum(left-ix,ix-right),0)
        # A fast, smooth release; 1.0 at the observed impact and core.
        val=np.exp(-.5*(dist/1.)**2)
        val[dist>3]=0.
    else:
        val=np.exp(-.5*((ix-k)/2.)**2)
    return ix,val.astype(np.float32)


def aligned_peak(t, seed, score, context, a, b):
    """Allow up to two rows of timing correction inside one seed identity.

    Both out-of-fold views must support a shift. Ties prefer the measured
    seed, and a missing observation cannot be crossed to improve the label.
    """
    center = a + int(np.argmax(seed[a:b]))
    if score is None or context is None:
        return center
    ix = np.arange(max(a, center-2), min(b, center+3))
    ix = ix[(np.abs(t[ix]-t[center]) <= 15.) & ((t[ix]>=WARMUP)==(t[center]>=WARMUP))]
    joint = np.minimum(score[ix], context[ix])
    utility = joint - .05 * np.abs(ix-center)
    k = int(ix[np.argmax(utility)])
    if min(score[k], context[k]) < .5 or score[k] < score[center] or context[k] < context[center]:
        return center
    return k


def build(t,seed,ids,reviews,kind,score=None,flat=False,*,context=None,evidence=None,align=False):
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
    if context is not None:
        context=np.asarray(context,np.float32)
        if score is None or context.shape!=(n,) or not np.isfinite(context).all() or np.any((context<0)|(context>1)):
            raise ValueError("Invalid context score")
    if evidence is not None and np.shape(evidence)!=(n,):
        raise ValueError("Invalid impact evidence")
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
            support=seed if score is None else np.maximum(seed,score)
            k=lo+int(np.argmax(support[lo:hi+1]))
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
        nearest=min(spans,key=lambda ab:abs(k-min(max(k,ab[0]),ab[1]-1)))
        a,b=nearest
        edge=min(max(k,a),b-1)
        if abs(k-edge)<=4 and abs(t[k]-t[edge])<=20.:
            associations[r["seq"]]=nearest
    for j,(a,b) in enumerate(spans):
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
            if align:
                adjusted=aligned_peak(t,seed,score,context,a,b)
                stats["aligned_seeds"]+=int(k!=adjusted)
                k=adjusted
            # Constrain support to the midpoint of adjacent identities.
            left=0 if j==0 else (spans[j-1][1]+a)//2
            right=n if j+1==len(spans) else (b+spans[j+1][0])//2
            ix,val=profile(t,k,cadence,left,right,True,extra_row=align)
            y[a:b]=0.;y[ix]=np.maximum(y[ix],val)
            w[ix]=np.maximum(w[ix],.75)
        if score is not None and (a,b) not in replaced:
            k=a+int(np.argmax(seed[a:b]))
            local=slice(max(a,k-2),min(b,k+3))
            support=float(np.max(score[local]))
            if context is not None:
                # Require joint support for full weight. Scores never become
                # binary row targets or overwrite a reviewed contact.
                support=np.sqrt(support*float(np.max(context[local])))
            # A teacher disagreement does not delete V10's proven labels.
            w[a:b]*=.5+.5*support
            stats["v10_retained_with_low_support"]+=int(support<.5)
    # Preserve the legacy background, except for unsupported model peaks
    # far from V10 events. This is uncertainty, not automatic positive truth.
    if score is not None or evidence is not None:
        known=(ids>0)|(y>0)
        near=known.copy()
        for offset in range(1,5):
            near[offset:]|=known[:-offset];near[:-offset]|=known[offset:]
        suspect=np.zeros(n,bool)
        if score is not None:suspect|=score>=.5
        if context is not None:suspect|=context>=.5
        if evidence is not None:suspect|=np.asarray(evidence)>0
        suspect&=~near
        mask=suspect.copy()
        for offset in (1,2,3,4):
            close=(t[offset:]-t[:-offset])<=cadence.gap_ms
            mask[offset:]|=suspect[:-offset]&close
            mask[:-offset]|=suspect[offset:]&close
        mask&=~near
        # Missing pointer cycles can leave an entire positive recording
        # unseeded. Do not train either teacher to call the whole file rest.
        if not spans and evidence is not None:
            mask[:]=True
            stats["unseeded_recordings"]=1
        y[mask]=-1.;w[mask]=0.
        stats["model_disagreement_rows"]=int(mask.sum())
    # An uncertain unseeded event must not turn into a row of unknown
    # surrounded by high-weight negatives in the next teacher fit.
    for review in reviews:
        if int(review["decision"])!=-1:continue
        a,b=int(review["lo"]),int(review["hi"])
        if (ids[a:b+1]>0).any():continue
        ix,_=profile(t,(a+b)//2,cadence,0,n,False)
        ix=ix[ids[ix]==0]
        y[ix]=-1.;w[ix]=0.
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
        ix,val=profile(t,k,cadence,left,right,flat,extra_row=align)
        keep=~(explicit_no[ix]|explicit_unknown[ix])
        ix,val=ix[keep],val[keep]
        y[ix]=val;w[ix]=3.
        y[k]=1.;w[k]=3.
        stats["human_v2_usable"]+=1
        high=int(np.count_nonzero((val>=.85)&(t[ix]>=WARMUP)))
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
    key=E.digest(json.dumps([POLICY,V10.SCRIPT_VERSION,names,raw,AUG.VERSION,row["kind"]],
                            sort_keys=True).encode())[:20]
    local=Path(cache)/key;local.mkdir(parents=True,exist_ok=True)
    target=local/(row["sha"]+".npz")
    timestamp=df["Timestamp"].to_numpy(np.int64)
    if not target.exists():
        seed,ids=v10_seed(df,path,row["kind"])
        cols=RF.base_columns(raw)
        x=RF.transform(RF.base_fields(df,raw),cols,names)
        aug=RF.transform(RF.base_fields(df,raw,AUG.draw(Path(path).name)),cols,names)
        context,evidence=tap_evidence.extract(df,ids)
        tmp=target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,seed=seed,ids=ids,timestamp=timestamp,x=x,aug=aug,
                            context=context,evidence=evidence)
        tmp.replace(target)
    with np.load(target,allow_pickle=False) as z:
        if not np.array_equal(timestamp,z["timestamp"]):raise RuntimeError("Continuous cache timestamp mismatch")
        seed=z["seed"].copy();ids=z["ids"].copy();evidence=z["evidence"].copy()
    return dict(row=row,feature=target,seed=seed,ids=ids,ts=timestamp,evidence=evidence,
                t=(timestamp-timestamp[0]).astype(float))


def training_pool(items, max_rows=650000, *, contextual=False):
    """Choose rows before decoding large feature arrays.

    Both teachers see the same reviewed events. Only the causal view has
    placement augmentation. Never drop confirmed profiles or rejections.
    """
    views = (("context", 1.),) if contextual else (("x", 1.), ("aug", .7))
    plan, priorities = [], []
    for item in items:
        row = item["row"]
        t = item["t"]
        y, w, _, _ = build(t, item["seed"], item["ids"], item.get("human", []),
                           row["kind"], evidence=item.get("evidence"))
        reviewed = (w >= 3) & (y >= 0)
        if row["kind"] in E.NEG:
            w *= {"fist": 3., "hand": 3., "finger": 2.}.get(row.get("subtype"), 1.)
        keep = (y >= 0) & (t >= WARMUP)
        keep &= (np.arange(len(y)) % 2 == 0) | (y > 0) | reviewed
        ix = np.flatnonzero(keep)
        if len(ix):
            for key, weight in views:
                plan.append((item["feature"], key, ix, y[ix], w[ix] * weight))
                priorities.append((y[ix] > 0) | reviewed[ix])
    if not plan:
        raise RuntimeError("No trainable TAP rows after quality checks")
    priority = np.concatenate(priorities)
    selected = priority.copy()
    rest = np.flatnonzero(~priority)
    # Preserve representation of background even on a larger corpus.
    room = max(min(50000, max_rows // 10), max_rows - int(priority.sum()))
    rng = np.random.default_rng(20261215)
    selected[rng.choice(rest, min(len(rest), room), replace=False)] = True
    size = int(selected.sum())
    y, w = np.empty((2, size), np.float32)
    X = None
    start = dest = 0
    for path, key, ix, labels, weights in plan:
        take = selected[start:start+len(ix)]
        start += len(ix)
        n = int(take.sum())
        if not n:
            continue
        with np.load(path, allow_pickle=False) as z:
            features = z[key]
        if X is None:
            X = np.empty((size, features.shape[1]), np.float32)
        X[dest:dest+n] = features[ix[take]]
        y[dest:dest+n] = labels[take]
        w[dest:dest+n] = weights[take]
        dest += n
    if not np.any(y > 0) or not np.any(y == 0):
        raise RuntimeError("Continuous score fit lacks positive or background evidence")
    return X, y, w * (1. + 5. * y * y)


def fit(items,threads,*,contextual=False):
    X,y,w=training_pool(items,contextual=contextual)
    model=LGBMRegressor(objective="regression",n_estimators=240,num_leaves=24,
                        max_depth=7,learning_rate=.07,min_child_samples=24,
                        n_jobs=threads,verbosity=-1,deterministic=True,
                        force_col_wise=True,random_state=20261215)
    model.fit(X,y,sample_weight=w)
    return model,len(y)


def predict(model,x):
    return np.clip(model.booster_.predict(x,num_threads=1),0.,1.).astype(np.float32)
