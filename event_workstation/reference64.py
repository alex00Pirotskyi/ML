"""Fixed-capacity embedded binary reference monitor.

Three development file folds, no final/validation-fold access and no
teacher pseudo-labels (which could indirectly use the held-out fold's
human reviews). All human-reviewed predictions are out of fold.
A fixed historical feature list and model recipe make rounds comparable.
"""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
from joblib import dump

from . import binary_f1 as BF, engine as E, student as S

POLICY = "reference64-oof-zone-v3"
BUDGET = 64 * 1024
N_TREES = 144
N_LEAVES = 31
FIRE = S.FIRE


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def status(st):
    root=st.path/"reference64"
    return {"progress":_read_json(root/"progress.json"),
            "latest":_read_json(root/"latest.json"),
            "policy":POLICY,"budget_bytes":BUDGET}


def needs_refresh(st):
    p=status(st)["progress"]
    from .zones import AUTO_INTERVAL
    return (not p or p.get("policy")!=POLICY or p.get("round")!=st.get("round",0)
            or st.get("zone_revision",0)-p.get("zone_revision",0)>=AUTO_INTERVAL)


def snapshot(st):
    with st.connect() as c:
        c.execute("BEGIN")
        rows=[dict(r) for r in c.execute("""SELECT * FROM rec
            WHERE quality='checked' AND fold IN(1,2,3) ORDER BY fold,sha""")]
        reviews=defaultdict(list)
        for e in c.execute(E.LIGHT+" AND r.fold IN(1,2,3) AND h.seq IS NOT NULL ORDER BY e.sha,e.at,e.id"):
            item={k:e[k] for k in ("id","at","human_at","human","seed","role","audit","evidence")}
            item["auto"]=-1
            reviews[e["sha"]].append(item)
        from .zones import corrections
        for sha,z in corrections(c).items():reviews[sha].extend(z)
        return E.counter(c,"round"),E.revision(c),E.counter(c,"fit_revision"),E.counter(c,"zone_revision"),rows,reviews


def confusion(y,pred):
    y=np.asarray(y);pred=np.asarray(pred,dtype=bool);valid=np.isin(y,[0,1])
    if y.shape!=pred.shape:raise ValueError("Confusion matrix shape mismatch")
    return dict(tp=int(np.sum(valid&(y==1)&pred)),tn=int(np.sum(valid&(y==0)&~pred)),
                fp=int(np.sum(valid&(y==0)&pred)),fn=int(np.sum(valid&(y==1)&~pred)))


def add_counts(total,part):
    for k in ("tp","tn","fp","fn"):total[k]+=part[k]


def summarize(c):
    tp,tn,fp,fn=(int(c[k]) for k in ("tp","tn","fp","fn"))
    ratio=lambda a,b: a/b if b else None
    recall=ratio(tp,tp+fn);specificity=ratio(tn,tn+fp)
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,n=tp+tn+fp+fn,
                accuracy=ratio(tp+tn,tp+tn+fp+fn),
                precision=ratio(tp,tp+fp),recall=recall,specificity=specificity,
                balanced=(recall+specificity)/2 if recall is not None and specificity is not None else None,
                f1=ratio(2*tp,2*tp+fp+fn))


def reviewed_event_confusion(t,clicks,reviews):
    """One click can match at most one reviewed event. Match TAPs first.

    References before the replay warm-up are excluded. Unreviewed clicks
    do not become true/false negatives. Negatives match only residual clicks.
    """
    pos=[];neg=[]
    zones=[e for e in reviews if e.get("zone")]
    covered=np.zeros(len(t),bool)
    for z in zones:
        covered[z["lo"]:z["hi"]+1]=True
        if z["decision"]==1:
            for a,b in z["positive"]:
                at=float(t[(a+b)//2])
                if at>=1100:pos.append((at,z))
        elif z["decision"]==0 and t[z["hi"]]>=1100:
            # Interval negatives are evaluated against any remaining replay
            # click in the reviewed activation, not only its midpoint.
            neg.append((float(t[(z["lo"]+z["hi"])//2]),z))
    for e in reviews:
        if e.get("zone"):continue
        at=e["human_at"] if e["human"]==1 and e["human_at"] is not None else e["at"]
        if at<1100 or at>t[-1] or covered[int(np.argmin(np.abs(t-at)))]:continue
        if e["human"]==1:pos.append((float(at),e))
        elif e["human"]==0:neg.append((float(at),e))
    matches=S.one_to_one([v[0] for v in pos],clicks)
    hit={i for i,_ in matches};used={j for _,j in matches}
    residual=[v for j,v in enumerate(clicks) if j not in used]
    fired=set();used=set()
    for i,(at,z) in enumerate(neg):
        if not z.get("zone"):continue
        matches=[j for j,v in enumerate(residual) if j not in used and t[z["lo"]]-40<=v<=t[z["hi"]]+80]
        if matches:fired.add(i);used.update(matches)
    indices=[i for i,(_,z) in enumerate(neg) if not z.get("zone")]
    rest=[v for j,v in enumerate(residual) if j not in used]
    false=S.one_to_one([neg[i][0] for i in indices],rest,-100,150)
    fired.update(indices[i] for i,_ in false)
    total=confusion([1]*len(pos)+[0]*len(neg),
                    [i in hit for i in range(len(pos))]+[i in fired for i in range(len(neg))])
    return total


def _atomic_npz(path,**arrays):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:np.savez(f,**arrays)
    tmp.replace(path)


def _cached_record(row,reviews,cache,names):
    """Reuse immutable features and unchanged label arrays across rounds."""
    sha=row["sha"];rel=row["path"].removesuffix(".gz")
    feat=cache/(sha+".features.npz");label=cache/(sha+".labels.npz")
    training_reviews=[e for e in reviews if not e.get("audit",False)]
    signature=E.digest(json.dumps(training_reviews,sort_keys=True).encode())
    df=None
    if not feat.exists():
        df,_=E.read_df(E.data_path(row["path"]),sha)
        t=E.TS.signals(df)["t"]
        x=BF.feature_matrix(df,rel,names)
        aug=BF.feature_matrix(df,rel,names,BF.B.AUG.draw(Path(rel).name))
        _atomic_npz(feat,t=t,x=x,aug=aug)
    y=None
    if label.exists():
        with np.load(label,allow_pickle=False) as z:
            if str(z["signature"].item())==signature:y=z["y"]
    if y is None:
        if df is None:df,_=E.read_df(E.data_path(row["path"]),sha)
        y,_=BF.binary_labels(df,row["kind"],Path(rel).name,training_reviews)
        _atomic_npz(label,signature=np.array(signature),y=y)
    return feat,y


def refresh(st):
    if st.get("final_used"):raise RuntimeError("Final fold already opened")
    rnd,rev,fit_rev,zone_rev,rows,reviews=snapshot(st)
    if not rnd or {r["fold"] for r in rows}!={1,2,3}:raise RuntimeError("Initialize all three development folds first")
    root=st.path/"reference64";root.mkdir(parents=True,exist_ok=True)
    started=time.time()
    def progress(stage,**extra):
        E.atomic_json(root/"progress.json",dict(policy=POLICY,round=rnd,review_revision=rev,
            fit_revision=fit_rev,zone_revision=zone_rev,stage=stage,started=started,**extra))
    try:
        progress("preparing")
        # These are the fixed 95 historically used firmware inputs, not a
        # feature search against the evaluation fold.
        names=BF.B.F.legacy_model_inputs()
        if not names or len(names)>254:raise RuntimeError("Invalid reference feature list")
        key=E.digest(json.dumps([POLICY,BF.BINARY_POLICY,BF.B.AUG.VERSION,names],sort_keys=True).encode())[:20]
        cache=root/"cache"/key;cache.mkdir(parents=True,exist_ok=True)
        folder=root/f"round-{rnd:04d}-rev-{rev}-{time.time_ns()}";folder.mkdir(parents=True,exist_ok=False)
        zone_dir=folder/"zone_predictions";zone_dir.mkdir()
        zone_index=[]
        by=defaultdict(list);train_x=defaultdict(list);train_y=defaultdict(list);train_w=defaultdict(list)
        for i,row in enumerate(rows,1):
            feat,y=_cached_record(row,reviews[row["sha"]],cache,names)
            with np.load(feat,allow_pickle=False) as z:
                t=z["t"];thin=BF.B.thin_tap_rows(y,row["kind"],BF.B.DEFAULT_TAP_ROW_SHARE)
                from .zones import training_mask
                mask=training_mask(len(y),[e for e in reviews[row["sha"]] if e.get("zone")])
                if mask.any():
                    thin=thin.copy();thin[mask]=y[mask]
                keep=thin>=0
                if keep.any():
                    train_x[row["fold"]].append(z["aug"][keep])
                    train_y[row["fold"]].append(thin[keep])
                    weights=BF.B.row_weights(y,t,row["kind"],Path(row["path"]).name)
                    weights[mask]=np.maximum(weights[mask],3.)
                    train_w[row["fold"]].append(weights[keep])
            by[row["fold"]].append((row,feat,y))
            if i%50==0 or i==len(rows):progress("preparing",files=i,total_files=len(rows))
        xs={f:np.concatenate(train_x.pop(f)) for f in E.DEV}
        ys={f:np.concatenate(train_y.pop(f)) for f in E.DEV}
        ws={f:np.concatenate(train_w.pop(f)) for f in E.DEV}
        blank=lambda:dict(tp=0,tn=0,fp=0,fn=0)
        total_rows=blank();total_reviewed=blank();total_zones=blank()
        kinds=defaultdict(blank);row_kinds=defaultdict(blank);negative=defaultdict(lambda:dict(clicks=0,minutes=0.))
        sizes=[];fold_reports=[]
        for i,fold in enumerate(E.DEV,1):
            progress("fitting",fold=fold,completed_folds=i-1,total_folds=3)
            other=[f for f in E.DEV if f!=fold]
            X=np.concatenate([xs[f] for f in other]);y=np.concatenate([ys[f] for f in other]);w=np.concatenate([ws[f] for f in other])
            if len(np.unique(y))!=2:raise RuntimeError(f"Missing training class outside fold {fold}")
            model=lgb.LGBMClassifier(n_estimators=N_TREES,num_leaves=N_LEAVES,max_depth=7,
                learning_rate=.07,min_child_samples=30,scale_pos_weight=7.78,
                n_jobs=min(32,S.threads()),verbosity=-1,random_state=20261206)
            model.fit(X,y,sample_weight=w)
            del X,y,w
            size=BF.T.estimate_model_size_bytes(model)
            if size>BUDGET:raise RuntimeError(f"Reference fold {fold} exceeds 64 KiB: {size}")
            sizes.append(size)
            dump(model,folder/f"fold-{fold}.joblib",compress=3)
            progress("evaluating",fold=fold,completed_folds=i-1,total_folds=3)
            fold_rows=blank();fold_reviewed=blank()
            for row,feat,truth in by[fold]:
                with np.load(feat,allow_pickle=False) as z:
                    t=z["t"];p=model.booster_.predict(z["x"],num_threads=1)
                raw=confusion(truth,p>=FIRE)
                add_counts(fold_rows,raw);add_counts(row_kinds[row["subtype"]],raw)
                clicks=S.replay(t,p)
                if row["kind"] in E.NEG:
                    d=negative[row["subtype"]];d["clicks"]+=len(clicks);d["minutes"]+=max(0.,float(t[-1]-1100))/60000
                else:
                    c=reviewed_event_confusion(t,clicks,reviews[row["sha"]])
                    add_counts(fold_reviewed,c);add_counts(kinds[row["subtype"]],c)
                    # Save immutable row predictions from the out-of-fold
                    # model. A plan keeps this generation even after refit.
                    _atomic_npz(zone_dir/(row["sha"]+".npz"),t=t,p=np.asarray(p,np.float32),y=truth)
                    priority=float(np.sum((p>=.85)&(truth==0))+np.sum((p<.5)&(truth==1)))
                    zone_index.append(dict(sha=row["sha"],priority=priority))
                    z=[v for v in reviews[row["sha"]] if v.get("zone")]
                    if z:
                        from .zones import apply
                        exact=np.full(len(t),-1,np.int8)
                        apply(exact,z)
                        add_counts(total_zones,confusion(exact,p>=FIRE))
            add_counts(total_rows,fold_rows);add_counts(total_reviewed,fold_reviewed)
            fold_reports.append(dict(fold=fold,bytes=size,rows=summarize(fold_rows),reviewed=summarize(fold_reviewed)))
            print("REFERENCE64",fold,"bytes",size,"reviewed",summarize(fold_reviewed),flush=True)
        for v in negative.values():v["fp_min"]=v["clicks"]/v["minutes"] if v["minutes"] else None
        E.atomic_json(zone_dir/"index.json",zone_index)
        report=dict(policy=POLICY,round=rnd,review_revision=rev,fit_revision=fit_rev,zone_revision=zone_rev,
                    zone_run=folder.name,zone_rows=summarize(total_zones),
                    budget_bytes=BUDGET,max_bytes=max(sizes),folds=fold_reports,threshold=FIRE,
                    reviewed=summarize(total_reviewed),rows=summarize(total_rows),
                    reviewed_by_kind={k:summarize(v) for k,v in kinds.items()},
                    rows_by_kind={k:summarize(v) for k,v in row_kinds.items()},negative=dict(negative),
                    files=len(rows),features=len(names),duration_s=time.time()-started,completed_at=time.time(),
                    note="Three development file folds; human + deterministic baseline, no teacher pseudo-labels; row truth is heuristic; event truth is reviewed candidates only.")
        E.atomic_json(folder/"report.json",report)
        E.atomic_json(root/"latest.json",report)
        progress("complete",completed_folds=3,total_folds=3)
        return report
    except BaseException as exc:
        progress("failed",error=str(exc))
        raise
