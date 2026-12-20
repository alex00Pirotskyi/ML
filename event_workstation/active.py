"""Two-view teacher, pattern coverage and conservative bidirectional acceptance.

All operations use development folds only. No teacher consumes pseudo-labels.
Clusters organize questions; membership alone never grants a label.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np
from pathlib import Path

POLICY="two-view-pattern-v1"
RARE={"weak","second","recovered","missing_contact"}
PROTECTED=RARE|{"contact","verified"}
POS={"TAP","SWIPE"}
MIN_AUDIT_FILES=75

def compact_view(X):
    """Offline waveform summary preserving intensity, duration and chronology."""
    X=np.asarray(X,np.float32)
    if X.ndim!=2 or X.shape[1]!=17*39:
        raise ValueError("Expected 17x39 event waveform features")
    v=X.reshape(-1,17,39)
    # Full teacher uses all 663 samples; compact teacher pools different
    # temporal regions while preserving each axis, channel and spectral bin.
    f=[]
    for a,b in ((0,5),(5,7),(7,9),(9,12),(12,17)):
        w=v[:,a:b]
        f.extend([w.mean(axis=1),w.max(axis=1)])
    return np.concatenate(f,axis=1).astype(np.float32,copy=False)

def cluster_view(X):
    v=np.asarray(X,np.float32).reshape(-1,17,39)
    # ACC and EMG orientation-insensitive envelopes, with original peak
    # magnitudes retained so weak gestures cannot be normalized into strong.
    acc=v[:,:,33:36].max(2)
    emg=v[:,:,18:33].reshape(len(v),17,3,5).mean(3).max(2)
    wl=v[:,:,36:39].max(2)
    features=[]
    for arr in (acc,emg,wl):
        amp=np.maximum(np.abs(arr).max(1,keepdims=True),.1)
        features.extend([arr/amp,amp,arr.mean(1,keepdims=True)])
    return np.concatenate(features,axis=1).astype(np.float32,copy=False)

def patterns(st,rows,X):
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    n=len(rows)
    pos=np.array([r["kind"] in POS for r in rows])
    ids=[r["id"] for r,p in zip(rows,pos) if p]
    labels=np.full(n,-1,np.int32);dist=np.zeros(n,np.float32)
    if not ids:return labels,dist
    # Cache the unsupervised groups across rounds. Stable ID order and
    # unchanged raw source hashes are part of the state invariant.
    key=hashlib.sha256((POLICY+":"+":".join(ids)).encode()).hexdigest()
    cache=st.path/"pattern-cache.npz"
    if cache.exists():
        try:
            with np.load(cache,allow_pickle=False) as old:
                if str(old["key"].item())==key and len(old["labels"])==len(ids):
                    labels[pos]=old["labels"];dist[pos]=old["dist"]
                    return labels,dist
        except (ValueError,OSError,KeyError):pass
    Z=cluster_view(X[pos])
    center=np.median(Z,axis=0);scale=np.maximum(Z.std(axis=0),.05)
    Z=np.clip((Z-center)/scale,-8,8)
    k=min(len(Z),192,max(1,int(math.sqrt(len(Z))/2)))
    with threadpool_limits(limits=4):
        km=MiniBatchKMeans(n_clusters=k,n_init=3,batch_size=2048,max_iter=40,random_state=20261203)
        cl=km.fit_predict(Z)
    ds=np.sqrt(np.mean((Z-km.cluster_centers_[cl])**2,axis=1))
    labels[pos]=cl;dist[pos]=ds
    tmp=st.path/"pattern-cache.tmp.npz"
    np.savez_compressed(tmp,key=key,labels=cl,dist=ds)
    tmp.replace(cache)
    return labels,dist

def temporal_candidates(rows,a,b):
    """Conservative eligible classes, -1 = abstain.

    Negative candidates need release/inpress evidence AND both models low,
    and must be separated from potential tap anchors. Positive candidates
    require a measured anchor plus repaired contact/rhythm evidence.
    """
    n=len(rows);cls=np.full(n,-1,np.int8)
    by={}
    for i,r in enumerate(rows):
        if r["kind"] in POS:by.setdefault(r["sha"],[]).append(i)
    for group in by.values():
        protected=[]
        known=[]
        for i in group:
            r=rows[i]
            # Do not use audit human labels to choose or calibrate strata.
            human=r["human"] if not r["audit"] else None
            if r["role"] in PROTECTED or r["beat"]=="on_empty" or human==1 or r["seed"]==1:
                protected.append(float(r["human_at"] if human==1 and r["human_at"] is not None else r["at"]))
            if human==1 or r["seed"]==1:
                known.append(float(r["human_at"] if human==1 and r["human_at"] is not None else r["at"]))
        protected=np.sort(protected);known=np.sort(known)
        def near(t,arr,radius):
            ix=np.searchsorted(arr,t-radius,side="left")
            return ix<len(arr) and arr[ix]<=t+radius
        for i in group:
            r=rows[i];t=float(r["at"])
            if (a[i]>=.98 and b[i]>=.98 and r["anchor"] and
                    (r["role"] in PROTECTED-{"missing_contact"} or r["beat"]=="on_empty")):
                # Audit/seed cases still need to be evaluable; unresolved
                # neighboring hypotheses must not duplicate known taps.
                if r["seed"]==1 or (r["human"]==1 and not r["audit"]) or not near(t,known,70):
                    cls[i]=1
            elif (a[i]<=.02 and b[i]<=.02 and r["role"] in ("release","inpress")
                  and r["beat"]!="on_empty" and not near(t,protected,110)):
                cls[i]=0
    return cls

def audit_partition(ident):
    return "verification" if int(ident[8],16)<8 else "audit"

def gate_classes(rows,cls,audit,labels,wilson,verification,scores=None,frozen_pass=()):
    """Empirical held-out checks by distinct recording; not formal risk control.

    The verification cohort informs promotion. Monitoring audits are separate.
    Repeated adaptive rounds and correlated recordings limit statistical claims.
    """
    auto=np.full(len(rows),-1,np.int8);gate={}
    for target in (0,1):
        chosen={}
        for i,r in enumerate(rows):
            if (cls[i]==target and audit[i] and r["seed"]==-1 and r["id"] in verification and
                audit_partition(r["id"])=="verification" and r["human"] in (0,1) and not r["evidence"]):
                # deterministic one representative per recording
                chosen.setdefault(r["sha"],i)
        n=len(chosen);ok=sum(labels[i]==target for i in chosen.values())
        lower=wilson(ok,n);empirical=n>=MIN_AUDIT_FILES and lower>=.95
        enabled=empirical or target in frozen_pass
        if enabled:
            auto[(cls==target)&~audit&(labels==-1)&np.array([r["human"] is None for r in rows])]=target
        gate[str(target)]={"blind_audits":n,"agree":int(ok),"wilson_lower":float(lower),
            "enabled":bool(enabled),"empirical":bool(empirical),"frozen_verified":target in frozen_pass,"eligible_unresolved":int(np.sum((cls==target)&~audit&(labels==-1))),
            "promoted":int(np.sum(auto==target)),"unit":"distinct recordings"}
    # Non-maximum suppression among promoted TAPs in a recording. Do not
    # force suppressed neighboring candidates to be negative.
    by={}
    for i in np.flatnonzero(auto==1):by.setdefault(rows[i]["sha"],[]).append(i)
    for group in by.values():
        accepted=[]
        for i in sorted(group,key=lambda i:(-(scores[i] if scores is not None else 0),rows[i]["at"])):
            t=float(rows[i]["at"])
            if any(abs(t-v)<70 for v in accepted):auto[i]=-1
            else:accepted.append(t)
    gate["1"]["promoted"]=int(np.sum(auto==1))
    return auto,gate
