"""V11: WL-free recording copies, nested cross-fitted offline TAP score and area review.

Original source paths/hashes and recording folds never change. Only development
folds are scored for review; fold 4 retains its frozen V10 reference labels and
fold 0 is not opened. The automatic score is silver supervision, not physical truth.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid
from collections import defaultdict

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.signal import find_peaks
from joblib import dump
from . import engine as E, selflearn as M, selflearn_review as H, student as S
from . import binary_f1 as BF
import tap_f1_features as F

POLICY="tap-v11-no-wl-score-v1"
STRICT_THRESHOLD=.80
POS={"TAP","SWIPE"}
NEG=E.NEG|{"OBJECT"}
DEV=E.DEV
ID=re.compile(r"\d{8}-\d{6}-[a-f0-9]{12}")
SHA=re.compile(r"[a-f0-9]{64}")
REVIEW_SQL="""CREATE TABLE IF NOT EXISTS v11_review(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, sha TEXT NOT NULL, run TEXT NOT NULL,
 lo INTEGER NOT NULL, hi INTEGER NOT NULL, label INTEGER NOT NULL,
 request TEXT NOT NULL UNIQUE, created REAL NOT NULL, undone REAL)"""
SESSION_SQL="""CREATE TABLE IF NOT EXISTS v11_session(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, run TEXT NOT NULL,
 created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS v11_session_updated ON v11_session(updated);
CREATE TABLE IF NOT EXISTS v11_adjustment(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,
 session_id TEXT NOT NULL REFERENCES v11_session(id),
 sha TEXT NOT NULL, lo INTEGER NOT NULL, hi INTEGER NOT NULL,
 delta REAL NOT NULL CHECK(delta BETWEEN -0.050001 AND -0.049999 OR delta BETWEEN 0.049999 AND 0.050001),
 scope TEXT NOT NULL CHECK(scope IN('region','window')),
 request TEXT NOT NULL UNIQUE, created REAL NOT NULL, undone REAL);
CREATE INDEX IF NOT EXISTS v11_adjustment_session_file ON v11_adjustment(session_id,sha,seq);"""
def root(st):return st.path/"v11"
def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default
def stamp():return time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:12]
def init(st):
    root(st).mkdir(parents=True,exist_ok=True)
    with st.connect() as c:
        c.execute(REVIEW_SQL)
        c.executescript(SESSION_SQL)
def progress(st,stage,**kw):E.atomic_json(root(st)/"progress.json",dict(stage=stage,**kw))
def normalized(name):return re.sub(r"[^a-z0-9]","",name.lower())
def group(kind,name):
    n=normalized(name)
    if "taponarm" in n:return "ARM","negative"
    if "taponmotion" in n and kind in POS:return "SWIPE","strict"
    if kind=="SWIPE" or (kind=="TAP" and "slowpinch" in n):return kind,"strict"
    if kind=="TAP":return kind,"sensitive"
    return kind,"negative"
def forbidden(name):
    n=name.lower()
    return bool(F.is_wl(n) or re.search(r"\bwl(?:_head|_tail)?\b",n)
                or "cload_lite" in n or "cload_lean" in n or "lean8" in n or "lean_8" in n)
def assert_names(names):
    bad=[n for n in names if forbidden(n)]
    if bad:raise ValueError("WL-derived input forbidden: "+str(bad[:5]))
def runs(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,np.int8),0])
    return list(zip(np.flatnonzero(edges==1).tolist(),(np.flatnonzero(edges==-1)-1).tolist()))
def duplicate(raw,dest):
    """Exact string cells/row order; only excluded feature columns are removed."""
    inp=csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header=next(inp)
    keep=[i for i,n in enumerate(header) if not forbidden(n)]
    if len(set(header))!=len(header):raise ValueError("Duplicate source column names")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+".tmp")
    count=0
    with gzip.open(tmp,"wt",encoding="utf-8",newline="") as f:
        out=csv.writer(f);out.writerow([header[i] for i in keep])
        for row in inp:
            if not row:continue
            if len(row)!=len(header):raise ValueError("Malformed source CSV row")
            out.writerow([row[i] for i in keep]);count+=1
    os.replace(tmp,dest)
    return count,[header[i] for i in keep]
def inventory(st):
    """Use the existing checked inventory; add roadmap OBJECT if present."""
    rows=M._records(st)
    client=E.load_roadmap(E.ROOT/"DATA"/"fold_roadmap_files.json",E.ROOT/"DATA")
    seen={r["sha"] for r in rows}
    contact=None
    for rec in client.get_records("DATA_TAP"):
        if rec.fold_id not in (*DEV,E.VALID) or rec.category!="OBJECT":continue
        path=rec.path.resolve();df,sha=E.read_df(path)
        if sha in seen:continue
        info=client.get_file_info(path,"DATA_TAP")
        if info.organized_content_sha256 and sha!=info.organized_content_sha256:
            raise RuntimeError("OBJECT source hash mismatch")
        contact=contact or E.ContactModel()
        if E.contact_quality(df,contact)!="checked":continue
        rows.append(dict(sha=sha,path=str(path.relative_to(E.ROOT/"DATA")),fold=rec.fold_id,
                         kind=rec.category,subtype="object",quality="checked"))
        seen.add(sha)
    return rows
def build_dataset(st):
    base=root(st)
    old=read(base/"dataset.json")
    if old and old.get("policy")==POLICY:
        if old.get("roadmap")!=E.digest((E.ROOT/"DATA"/"fold_roadmap_files.json").read_bytes()):
            raise RuntimeError("Roadmap changed; start a new V11 state")
        for r in old["records"]:
            if not (Path(old["dataset"])/r["copy"]).is_file():raise RuntimeError("V11 copy missing: "+r["copy"])
        return old
    rows=inventory(st)
    dest=base/"datasets"/stamp()/"DATA_TAP_NO_WL"
    out=[];used=set();common=None
    for i,r in enumerate(rows,1):
        original=E.data_path(r["path"])
        raw=E.raw(original)
        if E.digest(raw)!=r["sha"]:raise RuntimeError("Source changed: "+r["path"])
        kind,policy=group(r["kind"],original.name)
        name=original.name if original.name.endswith(".gz") else original.name+".gz"
        rel=str(Path(kind)/name)
        if rel in used:raise RuntimeError("V11 destination collision: "+rel)
        used.add(rel)
        count,cols=duplicate(raw,dest/rel)
        raw_cols=[c for c in cols if c.startswith("p_core->")]
        assert_names(raw_cols)
        common=raw_cols if common is None else [c for c in common if c in raw_cols]
        out.append(dict(r,copy=rel,group=kind,policy=policy,rows=count,
                        copy_sha=E.digest(E.raw(dest/rel))))
        if i%25==0 or i==len(rows):progress(st,"Duplicating without WL",current=i,total=len(rows))
    if not out or not common or {r["fold"] for r in out}!={1,2,3,4}:
        raise RuntimeError("Missing checked development/validation data")
    doc=dict(policy=POLICY,dataset=str(dest),records=out,raw_cols=common,
             roadmap=E.digest((E.ROOT/"DATA"/"fold_roadmap_files.json").read_bytes()))
    E.atomic_json(base/"dataset.json",doc)
    return doc
def copied(doc,row):
    return Path(doc["dataset"])/row["copy"]
def frame(doc,row,verify=False):
    path=copied(doc,row)
    if verify:
        df,_=E.read_df(path,row["copy_sha"])
    else:df=pd.read_csv(path,low_memory=False)
    if len(df)!=row["rows"]:raise RuntimeError("V11 row count changed")
    assert_names(df.columns)
    return df
def feature_names(raw):
    # Standard raw, historical legacy, ACC-ratio and within-EMG derived pool.
    # Offline learner is not constrained to the firmware's 254-input limit.
    names=F.pool("new",raw,wl=False)
    good=[]
    for n in names:
        if forbidden(n):continue
        try:F.FeatureMaker(raw,[n])
        except KeyError:continue
        good.append(n)
    assert_names(good)
    if not good:raise RuntimeError("No standard non-WL features")
    return good
def local_bounds(signal,k,lo=0,hi=None):
    """Topology-based contact lobe: local peak and half-prominence crossings.
    No prescribed number of samples or time padding.
    """
    s=np.asarray(signal,float);hi=len(s)-1 if hi is None else hi
    k=max(lo,min(hi,int(k)))
    a=b=k
    while a>lo and s[a-1]<=s[a]:a-=1
    while b<hi and s[b+1]<=s[b]:b+=1
    level=(s[k]+max(s[a],s[b]))/2
    left=right=k
    while left>a and s[left-1]>level:left-=1
    while right<b and s[right+1]>level:right+=1
    return left,right
def nearest_distance(t,edges):
    if not len(edges):return np.full(len(t),1000.,np.float32)
    j=np.searchsorted(edges,t)
    a=np.abs(t-edges[np.maximum(j-1,0)])
    b=np.abs(t-edges[np.minimum(j,len(edges)-1)])
    return np.minimum(np.minimum(a,b),1000.).astype(np.float32)
def evidence(df,row,path):
    s=E.TS.signals(df);t=s["t"];n=len(t)
    if not n or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid timestamps")
    p=E.TS.prepare(s)
    acc=p["ex"].max(1).astype(np.float32)
    emg=p["exE"].mean(2).astype(np.float32)
    down,up,_=E.TS.presses(t,s["ptr"]);beats=E.TS.beats(t,s["met"])
    strict=row["policy"]=="strict"
    support=np.zeros(n,bool)
    if row["policy"]=="negative":
        seed=np.zeros(n,np.int8);v10=seed.copy()
        jolts=E.TS.jolts(s,p)
    else:
        # V10 baseline computed on the WL-free duplicate, not an old trained
        # teacher. The deterministic V10 labeler uses ACC/EMG/pointer signals.
        v10,_=BF.B.labels(df,row["group"],path.name,"v10",path)
        seed,jolts,_=E.TS.label(s,row["group"],path.name,"pressed")
        if len(v10)!=n or len(seed)!=n:raise RuntimeError("Baseline labels do not align with original rows")
        if strict:
            for _,j in jolts.iterrows():
                if bool(j.get("strict",False)) and j.get("role") in ("contact","second","recovered") and max(float(j.get("m"+str(c),0)) for c in (1,2,3))>=E.TS.SIG_EMG_DB:
                    k=int(j["k"]);a,b=local_bounds(p["ex"][:,int(j["axis"])],k)
                    support[a:b+1]=True
            # Conflicting weak positives do not become training truth.
            positive=(seed==1)|(v10==1)
            seed=np.where(positive&support,1,np.where(positive,-1,seed)).astype(np.int8)
        else:
            seed=np.where((seed==1)|(v10==1),1,seed).astype(np.int8)
    context=np.column_stack([p["ex"],emg,acc,nearest_distance(t,down),nearest_distance(t,up),
                             nearest_distance(t,beats),s["ptr"],np.full(n,strict),support]).astype(np.float32)
    return seed,np.asarray(v10,np.int8),context,acc,emg,support,s,jolts
def history(st):
    init(st)
    _,old=H.snapshot(st)
    from . import zones
    with st.connect() as c:
        z=zones.corrections(c)
        point=defaultdict(list)
        for r in c.execute(E.LIGHT+" AND r.fold IN(1,2,3) AND h.decision IN(0,1) ORDER BY h.seq"):
            point[r["sha"]].append(dict(r))
        new=defaultdict(list)
        for r in c.execute("SELECT * FROM v11_review WHERE undone IS NULL ORDER BY seq"):
            new[r["sha"]].append(dict(r))
        revision=int(c.execute("SELECT COALESCE(MAX(seq),0) FROM v11_review").fetchone()[0])
    return old,z,point,new,revision
def human_arrays(row,n,t,acc,jolts,hist):
    h=np.full(n,-2,np.int8)  # -2 unreviewed; -1 explicit legacy unsure
    if row["policy"]=="negative" or row["fold"] not in DEV:return h,0
    old,z,point,new,_=hist;sha=row["sha"];unmatched=0
    # Earlier point-only answers need an identifiable recorded contact;
    # otherwise preserve the source answer, flag it rather than invent rows.
    for q in point.get(sha,[]):
        at=q["human_at"] if q["human_at"] is not None else q["at"]
        if not len(jolts):unmatched+=1;continue
        j=jolts.iloc[int(np.argmin(np.abs(jolts.t.to_numpy()-at)))]
        if abs(float(j.t)-at)>40:unmatched+=1;continue
        a,b=local_bounds(acc,int(j.k))
        h[a:b+1]=int(q["human"])
    for q in [*z.get(sha,[]),*old.get(sha,[])]:
        if q.get("auto_batch"):continue
        a,b=int(q["lo"]),int(q["hi"])
        if not 0<=a<=b<n:unmatched+=1;continue
        val=int(q["decision"]);h[a:b+1]=0 if val==1 else val
        for lo,hi in q["positive"]:
            if not a<=lo<=hi<=b:raise RuntimeError("Invalid migrated human interval")
            h[lo:hi+1]=1
    for q in new.get(sha,[]):
        a,b=int(q["lo"]),int(q["hi"])
        if not 0<=a<=b<n:raise RuntimeError("V11 review outside immutable recording")
        h[a:b+1]=q["label"]
    return h,unmatched
def sample(seed,h,acc,sha):
    rng=np.random.default_rng(int(sha[:16],16))
    y=np.where(h!=-2,h,seed)
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    take=lambda x,n: rng.choice(x,min(n,len(x)),replace=False)
    hard=neg[np.argsort(acc[neg],kind="stable")[-min(192,len(neg)):]] if len(neg) else neg
    # Explicit decisions survive sampling up to a separate reviewed cap.
    return np.unique(np.r_[take(pos,256),take(neg,192),hard,take(np.flatnonzero(h>=0),512)])
def matrix(df,raw,maker,augmentation=None):
    x=df[raw].to_numpy(np.float32)
    if not np.isfinite(x).all():raise ValueError("Nonfinite firmware data")
    if augmentation is not None:x=BF.B.AUG.apply(x,raw,augmentation)
    return maker(x)
def fit(x,y,w,seed=42,meta=False):
    if len(np.unique(y))!=2:raise RuntimeError("Offline fold missing a TAP or NOT TAP class")
    model=lgb.LGBMClassifier(n_estimators=100 if not meta else 70,num_leaves=31 if not meta else 15,
        max_depth=8 if not meta else 5,learning_rate=.07,min_child_samples=24,
        verbosity=-1,random_state=seed,n_jobs=min(16,S.threads()),deterministic=True,force_col_wise=True)
    model.fit(x,y,sample_weight=w)
    return model
def predict(model,x):return model.booster_.predict(x,num_threads=1).astype(np.float32)
def concat(parts):
    if not parts:raise RuntimeError("Empty offline training fold")
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def fit_pair(parts):
    """Train teacher and cleaned student using cross-fold predictions from
    the supplied training folds only. No scores from the outer test fold.
    """
    all_=concat(parts)
    teacher=fit(all_["x"],all_["y"],all_["w"])
    cleaned=[]
    # If only one fold remains (inner stacking), split by recording hash.
    if len(parts)==1:
        rec=all_["rec"]
        ids=np.unique(rec);parts=[]
        for group_ in (ids[::2],ids[1::2]):
            mask=np.isin(rec,group_)
            if mask.any():parts.append({k:v[mask] for k,v in all_.items()})
    if len(parts)>=2:
        for i,p in enumerate(parts):
            other=concat([q for j,q in enumerate(parts) if j!=i])
            if len(np.unique(other["y"]))!=2:
                cleaned.append(p);continue
            m=fit(other["x"],other["y"],other["w"],seed=43)
            pred=predict(m,p["nom"])
            # Contradictory pseudo-targets are excluded, not flipped.
            keep=p["locked"]|(((p["y"]==1)&(pred>.05))|((p["y"]==0)&(pred<.95)))
            cleaned.append({k:v[keep] for k,v in p.items()})
    else:cleaned=[all_]
    clean=concat(cleaned)
    student=fit(clean["x"],clean["y"],clean["w"],seed=44) if len(np.unique(clean["y"]))==2 else teacher
    return teacher,student
def stack(parts):
    """Nested stacking: each meta training prediction is out of its own
    recording fold; the outer review/validation fold is never fitted.
    """
    from sklearn.linear_model import LogisticRegression
    meta_x=[];meta_y=[];meta_w=[]
    for i,p in enumerate(parts):
        a,b=fit_pair([q for j,q in enumerate(parts) if j!=i])
        meta_x.append(np.column_stack([predict(a,p["nom"]),predict(b,p["nom"]),p["context"]]))
        meta_y.append(p["y"]);meta_w.append(p["w"])
    m=fit(np.concatenate(meta_x),np.concatenate(meta_y),np.concatenate(meta_w),meta=True)
    # Calibrate a monotonic score against existing explicit review evidence,
    # using only inner-fold predictions. Review selection is biased, so this
    # is not a guarantee of a calibrated physical probability.
    cal_p=[];cal_y=[];cal_rec=[]
    for i,p in enumerate(parts):
        reviewed=p["reviewed"]
        if not reviewed.any():continue
        xx=np.concatenate([q for j,q in enumerate(meta_x) if j!=i])
        yy=np.concatenate([q for j,q in enumerate(meta_y) if j!=i])
        ww=np.concatenate([q for j,q in enumerate(meta_w) if j!=i])
        if len(np.unique(yy))!=2:continue
        inner=fit(xx,yy,ww,meta=True)
        cal_p.append(predict(inner,meta_x[i][reviewed]));cal_y.append(p["y"][reviewed])
        cal_rec.append(p["rec"][reviewed])
    cal=None;info=dict(status="insufficient_review_evidence")
    if cal_y:
        y=np.concatenate(cal_y);p=np.concatenate(cal_p);rec=np.concatenate(cal_rec)
        if (y==0).sum()>=40 and (y==1).sum()>=40 and len(np.unique(rec))>=5:
            pp=np.clip(p,1e-5,1-1e-5);logit=np.log(pp/(1-pp))[:,None]
            candidate=LogisticRegression(C=1.,random_state=42).fit(logit,y)
            if candidate.coef_[0,0]>0:
                cal=candidate
                info=dict(status="inner_fold_human_calibration",samples=len(y),recordings=len(np.unique(rec)))
    a,b=fit_pair(parts)
    return a,b,m,cal,info

def calibrated(p,cal):
    if cal is None:return p
    p=np.clip(p,1e-5,1-1e-5)
    return cal.predict_proba(np.log(p/(1-p))[:,None])[:,1].astype(np.float32)
def score_policy(prob,support,policy):
    p=np.asarray(prob,np.float32).clip(0,1)
    if policy=="negative":return np.zeros_like(p)
    if policy=="strict":
        # A single display threshold, but strict evidence requires a higher
        # internal score and corroborated contact morphology.
        q=np.where(p<=STRICT_THRESHOLD,.5*p/STRICT_THRESHOLD,
                   .5+.5*(p-STRICT_THRESHOLD)/(1-STRICT_THRESHOLD))
        return np.where(support,q,np.minimum(q,.499)).astype(np.float32)
    return p
def effective(score,human):
    score=np.asarray(score,np.float32).copy()
    score[human==0]=0;score[human==1]=1
    y=(score>.5).astype(np.int8);y[human==-1]=-1
    return score,y
def counts(y,p):
    ok=y>=0;y=y[ok];p=p[ok]
    return np.array([np.sum((y==1)&p),np.sum((y==0)&p),np.sum((y==1)&~p),np.sum((y==0)&~p)],np.int64)
def metric(c):
    tp,fp,fn,tn=map(int,c)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn),
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))
def event_counts(y,p):
    # Event-level overlap, with one-to-one matching. Unknown reference rows
    # are not treated as negative evidence. For partial review, only the
    # reviewed rows enter this proxy event metric.
    known=y>=0
    true=runs((y==1)&known);pred=runs(p&known)
    used=set();tp=0
    for a,b in true:
        matches=[(min(b,d)-max(a,c)+1,i) for i,(c,d) in enumerate(pred)
                 if i not in used and c<=b and d>=a]
        if matches:
            _,i=max(matches);used.add(i);tp+=1
    return np.array([tp,len(pred)-tp,len(true)-tp,0],np.int64)

def run(st):
    init(st)
    if st.get("final_used"):raise RuntimeError("Final fold already opened")
    doc=build_dataset(st);raw=doc["raw_cols"];names=feature_names(raw);maker=F.FeatureMaker(raw,names)
    hist=history(st);run=stamp();folder=root(st)/"runs"/run
    (folder/"labels").mkdir(parents=True)
    parts=defaultdict(list);unmatched=0
    development=[r for r in doc["records"] if r["fold"] in DEV]
    for i,row in enumerate(development,1):
        df=frame(doc,row,verify=True);path=copied(doc,row)
        seed,v10,ctx,acc,emg,support,s,jolts=evidence(df,row,path)
        h,missing=human_arrays(row,len(df),s["t"],acc,jolts,hist);unmatched+=missing
        ix=sample(seed,h,acc,row["sha"])
        y=np.where(h!=-2,h,seed)
        if len(ix):
            # Exclude only explicit/seed unknown, not a negative substitute.
            ix=ix[y[ix]>=0]
            if len(ix):
                sub=df.iloc[ix]
                nom=matrix(sub,raw,maker)
                aug=matrix(sub,raw,maker,BF.B.AUG.draw(path.name))
                w=BF.B.row_weights(y,s["t"],row["group"],path.name)[ix]
                w[h[ix]>=0]=np.maximum(w[h[ix]>=0],5.)
                parts[row["fold"]].append(dict(x=aug,nom=nom,y=y[ix],w=w,
                    locked=(h[ix]>=0)|(row["policy"]=="negative"),reviewed=h[ix]>=0,context=ctx[ix],
                    rec=np.full(len(ix),i,np.int32)))
        # Small evidence cache; never store an old WL-dependent prediction.
        np.savez_compressed(folder/"labels"/(row["sha"]+".npz"),seed=seed,v10=v10,context=ctx,
                            acc=acc,emg=emg,support=support,t=s["t"],timestamp=s["ts"],human=h)
        if i%20==0 or i==len(development):progress(st,"Preparing WL-free teacher data",current=i,total=len(development))
    pools={f:concat(parts[f]) for f in DEV};del parts
    manifest=[];audit=defaultdict(lambda:np.zeros(4,np.int64));old_audit=defaultdict(lambda:np.zeros(4,np.int64));events=defaultdict(lambda:np.zeros(4,np.int64));old_events=defaultdict(lambda:np.zeros(4,np.int64));noise=defaultdict(lambda:dict(minutes=0.,v11=0,v10=0))
    calibration={}
    for fold in (*DEV,E.VALID):
        progress(st,"Nested teacher / self-learning / score",current=fold,total=4)
        training=[pools[f] for f in DEV if f!=fold]
        a,b,m,cal,cal_info=stack(training)
        calibration[str(fold)]=cal_info
        dump(dict(teacher=a,selflearn=b,score=m,calibration=cal,features=names),folder/("fold-%d.joblib"%fold),compress=3)
        for row in [r for r in doc["records"] if r["fold"]==fold]:
            df=frame(doc,row,verify=True)
            path=folder/"labels"/(row["sha"]+".npz")
            if fold in DEV:
                with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
            else:
                seed,v10,ctx,acc,emg,support,s,jolts=evidence(df,row,copied(doc,row))
                d=dict(seed=seed,v10=v10,context=ctx,acc=acc,emg=emg,support=support,t=s["t"],
                       timestamp=s["ts"],human=np.full(len(df),-2,np.int8))
            x=matrix(df,raw,maker)
            prob=calibrated(predict(m,np.column_stack([predict(a,x),predict(b,x),d["context"]])),cal)
            score=score_policy(prob,d["support"],row["policy"])
            tap_score,labels=effective(score,d["human"])
            # Compare automatic (pre-override) predictions with held-out
            # human rows in dev folds and immutable V10 reference on fold 4.
            reference=d["v10"] if fold==E.VALID else np.where(d["human"]>=0,d["human"],-1)
            for key in [str(fold)+"/all",str(fold)+"/"+row["subtype"]]:
                audit[key]+=counts(reference,score>.5)
                old_audit[key]+=counts(reference,d["v10"]==1)
                events[key]+=event_counts(reference,score>.5)
                old_events[key]+=event_counts(reference,d["v10"]==1)
            if row["policy"]=="negative":
                key=row["subtype"];n=noise[key];n["minutes"]+=float(d["t"][-1]/60000)
                n["v11"]+=len(runs(prob>.5));n["v10"]+=len(runs(d["v10"]==1))
            # Fold 4 is not reviewable or pseudo-labeled for final training.
            np.savez_compressed(path,automatic_score=score,tap_score=tap_score,human=d["human"],
                                v10=d["v10"],acc=d["acc"],emg=d["emg"],t=d["t"],timestamp=d["timestamp"])
            manifest.append(dict(row,positive=int((labels==1).sum()),reviewed=int((d["human"]>=0).sum()),
                                 areas=len(runs(tap_score>.5))+len(runs(tap_score<=.5))))
        print("V11 fold",fold,"complete",flush=True)
    report=dict(policy=POLICY,run=run,records=manifest,features=names,dataset=doc["dataset"],
                migrated_unmatched=unmatched,review_revision=hist[-1],
                score_threshold=.5,strict_internal_threshold=STRICT_THRESHOLD,calibration=calibration,
                benchmark={k:dict(v11=metric(v),v10=metric(old_audit[k]),events_v11=metric(events[k]),events_v10=metric(old_events[k])) for k,v in audit.items()},
                negative_diagnostics={k:dict(minutes=n["minutes"],ungated_score_activations=n["v11"],v10_label_activations=n["v10"]) for k,n in noise.items()},
                note="Development human rows scored out of fold; fold 4 compares to V10 silver reference, not physical truth.")
    E.atomic_json(folder/"manifest.json",report)
    E.atomic_json(root(st)/"latest.json",report)
    progress(st,"Complete",current=4,total=4)
    return report
def latest(st):
    return read(root(st)/"latest.json")
def manifest_for_run(st,run):
    if not isinstance(run,str) or not ID.fullmatch(run):
        raise ValueError("Invalid score run")
    info=read(root(st)/"runs"/run/"manifest.json")
    if info is None:
        info=latest(st)
    if not info or info.get("run")!=run:
        raise ValueError("Score run not found")
    return info

def create_session(st,name=None,run=None):
    init(st)
    info=manifest_for_run(st,run) if run else latest(st)
    if not info:raise ValueError("Generate TAP scores before starting a session")
    run=info["run"]
    sid=stamp();now=time.time()
    with st.connect() as c:
        count=c.execute("SELECT COUNT(*) FROM v11_session").fetchone()[0]+1
        label=(str(name).strip()[:80] if name and str(name).strip() else f"Session {count}")
        c.execute("INSERT INTO v11_session(id,name,run,created,updated) VALUES(?,?,?,?,?)",
                  (sid,label,run,now,now))
    return session_info(st,sid)

def session_info(st,session_id):
    if not isinstance(session_id,str) or not ID.fullmatch(session_id):
        raise ValueError("Invalid session")
    with st.connect() as c:
        row=c.execute("SELECT * FROM v11_session WHERE id=?",(session_id,)).fetchone()
        if row is None:raise ValueError("Session not found")
        counts=c.execute("""SELECT COUNT(*),COUNT(DISTINCT sha) FROM v11_adjustment
            WHERE session_id=? AND undone IS NULL""",(session_id,)).fetchone()
    info=manifest_for_run(st,row["run"])
    return dict(id=row["id"],name=row["name"],run=row["run"],created=row["created"],
                updated=row["updated"],adjustments=int(counts[0]),recordings=int(counts[1]),
                score_run=info["run"])

def list_sessions(st):
    init(st)
    with st.connect() as c:
        rows=[dict(r) for r in c.execute("""SELECT s.*,
            (SELECT COUNT(*) FROM v11_adjustment a WHERE a.session_id=s.id AND a.undone IS NULL) adjustments,
            (SELECT COUNT(DISTINCT sha) FROM v11_adjustment a WHERE a.session_id=s.id AND a.undone IS NULL) recordings
            FROM v11_session s ORDER BY s.updated DESC,s.created DESC""")]
    out=[]
    for r in rows:
        try:
            manifest_for_run(st,r["run"])
            out.append({k:r[k] for k in ("id","name","run","created","updated","adjustments","recordings")})
        except ValueError:
            out.append({k:r[k] for k in ("id","name","run","created","updated","adjustments","recordings")}|{"stale":True})
    return out

def revision_key(c,sha,session_id=None):
    r=c.execute("SELECT COALESCE(MAX(seq),0),COUNT(undone) FROM v11_review WHERE sha=?",(sha,)).fetchone()
    if session_id:
        a=c.execute("""SELECT COALESCE(MAX(seq),0),COUNT(undone) FROM v11_adjustment
            WHERE session_id=? AND sha=?""",(session_id,sha)).fetchone()
    else:a=(0,0)
    return f"{r[0]}:{r[1]}:{a[0]}:{a[1]}"

def locate(st,run,sha,review=True,session_id=None):
    if session_id:
        session=session_info(st,session_id)
        if session["run"]!=run:raise ValueError("Session belongs to a different score run")
        info=manifest_for_run(st,run)
    else:
        info=latest(st)
        if not info or run!=info["run"]:raise ValueError("Stale score version; create or resume a session")
    if not info or not ID.fullmatch(run) or not SHA.fullmatch(sha):
        raise ValueError("Unknown score run or recording")
    row=next((r for r in info["records"] if r["sha"]==sha),None)
    if row is None or (review and (row["fold"] not in DEV or row["policy"]=="negative")):
        raise ValueError("Recording is not editable development TAP/SWIPE")
    path=root(st)/"runs"/run/"labels"/(sha+".npz")
    with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    h=d["human"].copy()
    # Legacy binary decisions are retained as immutable overrides.
    with st.connect() as c:
        for q in c.execute("""SELECT * FROM v11_review WHERE sha=? AND run=?
            AND undone IS NULL AND seq>? ORDER BY seq""",(sha,run,info["review_revision"])):
            h[q["lo"]:q["hi"]+1]=q["label"]
        revision=revision_key(c,sha,session_id)
        ops=(list(c.execute("""SELECT lo,hi,delta FROM v11_adjustment
            WHERE session_id=? AND sha=? AND undone IS NULL ORDER BY seq""",(session_id,sha)))
            if session_id else [])
    score,y=effective(d["automatic_score"],h)
    adjusted=np.zeros(len(score),bool)
    # Replay deltas in click order. Sequential clipping matters at 0 and 1.
    for op in ops:
        lo,hi=int(op["lo"]),int(op["hi"])
        if not 0<=lo<=hi<len(score):raise ValueError("Saved adjustment outside recording")
        score[lo:hi+1]=np.clip(score[lo:hi+1]+float(op["delta"]),0,1)
        adjusted[lo:hi+1]=True
    d["adjusted"]=adjusted
    return info,row,d,h,score,y,revision

def regions(score,h,acc,adjusted=None):
    out=[]
    adjusted=np.zeros(len(score),bool) if adjusted is None else np.asarray(adjusted,bool)
    for val in (False,True):
        for lo,hi in runs((score>.5)==val):
            for reviewed in (False,True):
                for is_adjusted in (False,True):
                    mask=((h[lo:hi+1]>=0)==reviewed)&(adjusted[lo:hi+1]==is_adjusted)
                    for a,b in runs(mask):
                        a+=lo;b+=lo
                        spans=[(a,b)]
                        if not val and not reviewed and b>a:
                            peaks=find_peaks(acc[a:b+1],prominence=.15)[0]+a
                            if len(peaks)>1:
                                cuts=[int(x+np.argmin(acc[x:z+1])) for x,z in zip(peaks[:-1],peaks[1:])]
                                edges=[a,*[k+1 for k in sorted(set(cuts)) if a<=k<b],b+1]
                                spans=[(x,z-1) for x,z in zip(edges[:-1],edges[1:])]
                        for x,z in spans:
                            k=x+int(np.argmax(score[x:z+1] if val else acc[x:z+1]))
                            out.append(dict(lo=x,hi=z,label=int(val),reviewed=reviewed,
                                            adjusted=is_adjusted,peak=k,
                                            priority=float(score[x:z+1].max()) if val else float(acc[x:z+1].max())))
    return sorted(out,key=lambda r:r["lo"])

def apply_adjustment(st,session_id,sha,revision,scope,delta,lo,hi,request):
    if scope not in ("region","window"):raise ValueError("Unknown adjustment scope")
    if float(delta) not in (-.05,.05):raise ValueError("Adjustment must be exactly +/-0.05")
    if not isinstance(request,str) or len(request)<8 or len(request)>128:raise ValueError("Invalid request id")
    session=session_info(st,session_id)
    _,row,d,h,score,y,current=locate(st,session["run"],sha,session_id=session_id)
    if current!=revision:raise ValueError("Recording changed; reload")
    n=len(score)
    if not 0<=lo<=hi<n:raise ValueError("Adjustment window outside recording")
    if scope=="region":
        area=next((r for r in regions(score,h,d["acc"],d["adjusted"]) if r["lo"]==lo and r["hi"]==hi),None)
        if area is None:raise ValueError("Selected region changed; reload")
    else:
        if hi-lo+1>max(n,1):raise ValueError("Invalid visible window")
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM v11_adjustment WHERE request=?",(request,)).fetchone():
            return dict(saved=True)
        if revision_key(c,sha,session_id)!=revision:raise ValueError("Recording changed; reload")
        c.execute("""INSERT INTO v11_adjustment(session_id,sha,lo,hi,delta,scope,request,created)
            VALUES(?,?,?,?,?,?,?,?)""",(session_id,sha,lo,hi,float(delta),scope,request,time.time()))
        c.execute("UPDATE v11_session SET updated=? WHERE id=?",(time.time(),session_id))
    return dict(saved=True,lo=lo,hi=hi,delta=float(delta),scope=scope)

def undo_adjustment(st,session_id,sha):
    session=session_info(st,session_id)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        r=c.execute("""SELECT seq FROM v11_adjustment WHERE session_id=? AND sha=?
            AND undone IS NULL ORDER BY seq DESC LIMIT 1""",(session_id,sha)).fetchone()
        if not r:raise ValueError("No adjustment to undo")
        c.execute("UPDATE v11_adjustment SET undone=? WHERE seq=?",(time.time(),r["seq"]))
        c.execute("UPDATE v11_session SET updated=? WHERE id=?",(time.time(),session_id))
    return dict(undone=True)

def proposal(score,acc,lo,hi,point):
    if not lo<=point<=hi:raise ValueError("Select a point within the red region")
    # Choose the nearest actual local ACC peak inside the clicked red region.
    peaks=find_peaks(acc[lo:hi+1])[0]+lo
    if len(peaks):k=int(peaks[np.argmin(np.abs(peaks-point))])
    else:k=int(point)
    # Sensor topology provides a bounded proposal even for flat zero scores.
    a,b=local_bounds(acc,k,lo,hi)
    return [a,b]
def view(st,run,sha,session_id=None):
    _,row,d,h,score,y,revision=locate(st,run,sha,session_id=session_id)
    return dict(record=row,revision=revision,t=d["t"].tolist(),tap_score=score.tolist(),
                acc=d["acc"].tolist(),emg=d["emg"].tolist(),human=h.tolist(),
                adjusted=d["adjusted"].tolist(),areas=regions(score,h,d["acc"],d["adjusted"]),
                session=session_info(st,session_id) if session_id else None)
def answer(st,run,sha,revision,lo,hi,correct,point,request):
    with st.connect() as c:
        if c.execute("SELECT 1 FROM v11_review WHERE request=?",(request,)).fetchone():
            return {"saved":True}
    _,row,d,h,score,y,current=locate(st,run,sha)
    if current!=revision:raise ValueError("Recording changed by another reviewer; reload")
    area=next((r for r in regions(score,h,d["acc"]) if r["lo"]==lo and r["hi"]==hi),None)
    if area is None:raise ValueError("Stale area; reload")
    label=area["label"] if correct else 1-area["label"]
    if not correct and area["label"]==0:lo,hi=proposal(score,d["acc"],lo,hi,point)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        current2=revision_key(c,sha)
        if current2!=revision:raise ValueError("Recording changed; reload")
        c.execute("INSERT INTO v11_review(sha,run,lo,hi,label,request,created) VALUES(?,?,?,?,?,?,?)",
                  (sha,run,lo,hi,label,request,time.time()))
    return dict(saved=True,lo=lo,hi=hi,label=label)
def undo(st,run,sha):
    # Never undo across a frozen training snapshot: next cycle will carry it.
    info,_,_,_,_,_,_=locate(st,run,sha)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        r=c.execute("SELECT seq FROM v11_review WHERE sha=? AND run=? AND undone IS NULL ORDER BY seq DESC LIMIT 1",(sha,run)).fetchone()
        if not r or r["seq"]<=info["review_revision"]:raise ValueError("No new review to undo")
        c.execute("UPDATE v11_review SET undone=? WHERE seq=?",(time.time(),r["seq"]))
        # A separate tombstone row would confuse score overlays. Revision uses
        # max seq plus undone count so stale clients cannot submit on undo.
    return {"undone":True}
def training_records(st,session_id):
    session=session_info(st,session_id)
    info=manifest_for_run(st,session["run"]);doc=read(root(st)/"dataset.json")
    if not info or not doc or info["policy"]!=POLICY:raise RuntimeError("Generate V11 scores first")
    client=E.load_roadmap(E.ROOT/"DATA"/"fold_roadmap_files.json",E.ROOT/"DATA")
    by={BF.B._rel(rec):rec for rec in client.get_records("DATA_TAP")}
    pairs=[]
    for r in info["records"]:
        rec=by.get(r["path"].removesuffix(".gz"))
        if rec is None or rec.fold_id!=r["fold"] or rec.category!=r["kind"]:
            raise RuntimeError("Canonical recording identity changed")
        if E.digest(E.raw(E.data_path(r["path"])))!=r["sha"]:
            raise RuntimeError("Original source changed")
        if E.digest(E.raw(copied(doc,r)))!=r["copy_sha"]:
            raise RuntimeError("WL-free duplicate changed")
        pairs.append((rec,r))
    return client,pairs,{}
def copy_labels(st,records,label_dir,session_id):
    session=session_info(st,session_id);info=manifest_for_run(st,session["run"]);summaries=[]
    for rec,row in records:
        _,_,d,h,score,y,_=locate(st,info["run"],row["sha"],review=False,session_id=session_id)
        if row["fold"]==E.VALID:
            y=d["v10"].copy();h=np.full(len(y),-2,np.int8);d["adjusted"][:]=False
        else:
            y=(score>.5).astype(np.int8);y[(h==-1)&~d["adjusted"]]=-1
        if row["policy"]=="negative":y[:]=0;h[:]=-2;d["adjusted"][:]=False
        path=label_dir/rec.category/(Path(BF.B._rel(rec)).name+".npy")
        path.parent.mkdir(parents=True,exist_ok=True);np.save(path,y,allow_pickle=False)
        protected=(h>=0)|d["adjusted"]
        if protected.any():np.save(path.with_suffix(".zone.npy"),protected,allow_pickle=False)
        summaries.append(dict(row,tap=int((y==1).sum()),not_tap=int((y==0).sum()),uncertain=int((y<0).sum()),
                              human_resolved=int((h>=0).sum()),score_adjusted=int(d["adjusted"].sum()),
                              boundary_ignored=0,boundary_promoted=0))
    return dict(info,label_revision=history(st)[-1],session_id=session_id,
                session_name=session["name"],adjustments=session["adjustments"]),summaries
