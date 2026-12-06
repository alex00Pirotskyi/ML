"""V10 + conservative cross-fitted disagreement self-learning.

No event discovery, review queue, pointer repair or automatic teacher votes.
For each outer development fold, all fitting and iterative disagreement
cleaning happens exclusively on the other two folds. Original V10 labels
remain the only fitting targets during cleaning; disagreements are withheld,
not fed back as pseudo-labels. Stable high-confidence corrections are
materialized only at the end. Fold 4 retains the V10 validation labels;
fold 0 is not opened. Source recordings and manual review tables are untouched.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import dump

from . import binary_f1 as BF, engine as E, reference64 as R, student as S, selflearn_review as H

POLICY="v10-disagreement-selflearn-v1"
ROUNDS=3
NEG_DISAGREEMENT=.5
POS_DISAGREEMENT=.05
PROMOTE=.90
REJECT=.05
MIN_NEW_ROWS=3
MAX_NEW_ROWS=9
BUDGET=64*1024

def disagreement(y,p,locked=False):
    y=np.asarray(y);p=np.asarray(p)
    if y.shape!=p.shape or not np.isfinite(p).all():raise ValueError("Invalid model probabilities")
    if locked:return np.zeros(y.shape,bool)
    return ((y==0)&(p>NEG_DISAGREEMENT))|((y==1)&(p<=POS_DISAGREEMENT))

def runs(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,np.int8),0])
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1)

def resolve(original,previous,current,uncertain,locked=False):
    """Conservative class changes; confidence is score support, not truth."""
    y=np.asarray(original,np.int8);a=np.asarray(previous,float);b=np.asarray(current,float)
    unsure=np.asarray(uncertain,bool)
    if not(y.shape==a.shape==b.shape==unsure.shape) or not np.isin(y,[0,1]).all():
        raise ValueError("Mismatched binary labels")
    if not(np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError("Nonfinite probability")
    if locked:return np.zeros_like(y),np.ones(len(y),np.float32)
    low=np.maximum(a,b);high=np.minimum(a,b)
    out=y.copy();out[unsure]=-1
    # Restore uncertain original labels only with consistent support.
    out[unsure&(y==0)&(low<=REJECT)]=0
    out[unsure&(y==1)&(high>=PROMOTE)]=1
    # Do not remove a real contact just because its leading/trailing rows
    # score low. Delete a V10 TAP only if its whole original block is low.
    for lo,hi in runs(y==1):
        if np.all(low[lo:hi+1]<=REJECT):
            out[lo:hi+1]=0
    # New TAPs need a short, sustained high-probability region. Broad
    # activations stay unknown; they are especially dangerous false clicks.
    candidates=unsure&(y==0)&(high>=PROMOTE)
    for lo,hi in runs(candidates):
        if not MIN_NEW_ROWS<=hi-lo+1<=MAX_NEW_ROWS:continue
        # Do not extend a neighboring original contact beyond its V10 cap.
        left=lo;right=hi
        while left>0 and out[left-1]==1:left-=1
        while right+1<len(y) and out[right+1]==1:right+=1
        if right-left+1<=BF.B.V10.MAXIMUM_LABEL_SAMPLES:out[lo:hi+1]=1
    cert=np.where(out==1,high,np.where(out==0,1-low,0)).astype(np.float32)
    return out,cert

def _read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None

def status(st):
    root=st.path/"selflearn"
    return dict(progress=_read(root/"progress.json"),latest=_read(root/"latest.json"))

def _records(st):
    # Use the existing checked recording inventory, not old event labels.
    # If no workstation inventory exists, check source files directly
    # without creating event candidates, fitting a teacher or opening fold 0.
    root=E.ROOT/"DATA"
    roadmap=root/"fold_roadmap_files.json"
    client=E.load_roadmap(roadmap,root)
    if client.plan!=E.FILE_PLAN or client.n_folds!=5:raise RuntimeError("Expected five gesture-aware recording folds")
    if st.get("scan_complete"):
        if st.get("roadmap") not in (None,E.digest(roadmap.read_bytes())):
            raise RuntimeError("Recording roadmap changed; use a new state or migrate explicitly")
        expected={BF.B._rel(rec):rec for rec in client.get_records("DATA_TAP") if rec.fold_id in (1,2,3,4)}
        with st.connect() as c:
            rows=[dict(r) for r in c.execute("SELECT * FROM rec WHERE quality='checked' AND fold IN(1,2,3,4) ORDER BY path")]
        for row in rows:
            rec=expected.get(row["path"].removesuffix(".gz"))
            if rec is None or rec.fold_id!=row["fold"] or rec.category!=row["kind"]:
                raise RuntimeError("Recording no longer matches canonical roadmap: "+row["path"])
        return rows
    contact=E.ContactModel()
    rows=[];seen={}
    for rec in client.get_records("DATA_TAP"):
        if rec.fold_id not in (1,2,3,4) or rec.category not in E.POS|E.NEG:continue
        path=rec.path.resolve()
        rel=str(path.relative_to(root))
        df,sha=E.read_df(path)
        info=client.get_file_info(path,"DATA_TAP")
        if info.organized_content_sha256 and sha!=info.organized_content_sha256:
            raise RuntimeError("Roadmap content hash mismatch: "+path.name)
        identity=(rec.fold_id,rec.category)
        if sha in seen:
            if seen[sha]!=identity:raise RuntimeError("Duplicate crosses folds or category")
            continue
        seen[sha]=identity
        if E.contact_quality(df,contact)!="checked":continue
        rows.append(dict(sha=sha,path=rel,fold=rec.fold_id,kind=rec.category,
            subtype=E.subtype(rec.category,path.name),quality="checked"))
        if len(rows)%50==0:print("SELFLEARN INVENTORY",len(rows),"checked recordings",flush=True)
    return rows

def prepare(st,row,names,cache):
    sha=row["sha"];rel=row["path"].removesuffix(".gz")
    src=E.data_path(row["path"])
    df,_=E.read_df(src,sha)
    y,info=BF.B.labels(df,row["kind"],Path(rel).name,"v10",src)
    y=np.asarray(y,np.int8)
    if len(y)!=len(df) or not np.isin(y,[0,1]).all():raise RuntimeError("V10 did not return binary labels")
    ts=df["Timestamp"].to_numpy(np.int64)
    t=(ts-ts[0]).astype(np.float64)
    # Reuse the existing nominal/augmented 95-feature cache if available.
    key=E.digest(json.dumps([R.POLICY,BF.BINARY_POLICY,BF.B.AUG.VERSION,names],sort_keys=True).encode())[:20]
    old=st.path/"reference64"/"cache"/key/(sha+".features.npz")
    local=cache/key;local.mkdir(parents=True,exist_ok=True)
    path=old if old.is_file() else local/(sha+".features.npz")
    if not path.exists():
        x=BF.feature_matrix(df,rel,names)
        aug=BF.feature_matrix(df,rel,names,BF.B.AUG.draw(Path(rel).name)) if row["fold"] in E.DEV else x
        R._atomic_npz(path,t=t,x=x,aug=aug)
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(t,z["t"]):raise RuntimeError("Feature cache timestamp mismatch")
    return dict(row=row,feature=path,y=y,t=t,ts=ts,info=info)

def training_pool(items,use_human=True):
    xs=[];nominal=[];ys=[];ws=[];locked=[]
    for it in items:
        row=it["row"];y=it["y"]
        human=np.zeros(len(y),bool)
        if use_human and row["kind"] in E.POS:y,human=H.apply(y,it.get("human",[]))
        thin=BF.B.thin_tap_rows(y,row["kind"],BF.B.DEFAULT_TAP_ROW_SHARE)
        if human.any():
            thin=thin.copy();thin[human]=y[human]
        keep=thin>=0
        if not keep.any():continue
        with np.load(it["feature"],allow_pickle=False) as z:
            xs.append(z["aug"][keep]);nominal.append(z["x"][keep])
        ys.append(y[keep])
        weights=BF.B.row_weights(y,it["t"],row["kind"],Path(row["path"]).name)
        weights[human]=np.maximum(weights[human],3.)
        ws.append(weights[keep])
        locked.append((human|(row["kind"] in E.NEG))[keep])
    if not xs:raise RuntimeError("Empty development fold")
    return dict(x=np.concatenate(xs),nominal=np.concatenate(nominal),y=np.concatenate(ys),
                w=np.concatenate(ws),locked=np.concatenate(locked))

def fit(pools,masks):
    # No pseudo-labels ever enter these fits: only unmasked original labels.
    X=np.concatenate([p["x"][m] for p,m in zip(pools,masks)])
    y=np.concatenate([p["y"][m] for p,m in zip(pools,masks)])
    w=np.concatenate([p["w"][m] for p,m in zip(pools,masks)])
    if len(np.unique(y))!=2:raise RuntimeError("Self-learning removed a whole training class")
    model=lgb.LGBMClassifier(n_estimators=R.N_TREES,num_leaves=R.N_LEAVES,max_depth=7,
        learning_rate=.07,min_child_samples=30,scale_pos_weight=7.78,
        n_jobs=min(32,S.threads()),verbosity=-1,random_state=20261206)
    model.fit(X,y,sample_weight=w)
    size=BF.T.estimate_model_size_bytes(model)
    if size>BUDGET:raise RuntimeError(f"Reference model exceeds 64 KiB: {size}")
    return model,size

def predict(model,x):
    return np.asarray(model.booster_.predict(x,num_threads=1),np.float32)

def clean_pair(pools,masks):
    """Cross-score each training fold from the other training fold only."""
    a,b=pools;ma,mb=masks
    model_a,_=fit([a],[ma])
    model_b,_=fit([b],[mb])
    pa=predict(model_b,a["nominal"]);pb=predict(model_a,b["nominal"])
    da=disagreement(a["y"],pa)&~a["locked"]
    db=disagreement(b["y"],pb)&~b["locked"]
    return [ma&~da,mb&~db]

def counts(y,state,ever):
    return dict(rows=len(y),original_tap=int(np.sum(y==1)),tap=int(np.sum(state==1)),
        not_tap=int(np.sum(state==0)),uncertain=int(np.sum(state<0)),
        disagreed=int(np.sum(ever)),recovered_tap_rows=int(np.sum((y==0)&(state==1))),
        removed_tap_rows=int(np.sum((y==1)&(state==0))))

def _sum(rows):
    return {k:sum(int(r[k]) for r in rows) for k in rows[0]} if rows else {}

def save_labels(folder,it,state,certainty,previous,current,ever,validation=False,initial=None,automatic_state=None):
    row=it["row"];sha=row["sha"];y=it["y"]
    target=folder/"labels"/(sha+".npz")
    initial=previous if initial is None else initial
    automatic_state=state if automatic_state is None else automatic_state
    R._atomic_npz(target,t=it["t"],timestamp=it["ts"],original=y,state=state,automatic_state=automatic_state,certainty=certainty,
                  ml_prob=current,ml_prob_prev=previous,ml_prob_initial=initial,disagreed=ever)
    # Portable per-row diagnostics, keyed by the immutable source SHA and
    # original row index. No copying millions of raw sensor feature columns.
    csv=folder/"labels"/(sha+".csv.gz")
    tmp=csv.with_suffix(".tmp")
    pd.DataFrame(dict(row=np.arange(len(y)),timestamp=it["ts"],state_original=y,
        state=state,ml_prob=current,ml_prob_prev=previous,ml_prob_initial=initial,label_certainty=certainty,
        label_uncertain=(state<0).astype(np.int8),label_disagreed=ever.astype(np.int8))).to_csv(
        tmp,index=False,compression="gzip",float_format="%.7g")
    tmp.replace(csv)
    return dict(sha=sha,path=row["path"],fold=row["fold"],kind=row["kind"],
                validation_original=validation,**counts(y,state,ever))

def validation_report(model,items):
    conf=dict(tp=0,tn=0,fp=0,fn=0);negative=defaultdict(lambda:dict(clicks=0,minutes=0.))
    by=defaultdict(lambda:dict(ref=0,matched=0))
    for it in items:
        row=it["row"];t=it["t"];y=it["y"]
        with np.load(it["feature"],allow_pickle=False) as z:p=predict(model,z["x"])
        R.add_counts(conf,R.confusion(y,p>=S.FIRE))
        clicks=S.replay(t,p)
        if row["kind"] in E.NEG:
            d=negative[row["subtype"]];d["clicks"]+=len(clicks);d["minutes"]+=max(0.,float(t[-1]-1100))/60000
        else:
            refs=[float(t[(a+b)//2]) for a,b in runs(y==1) if t[(a+b)//2]>=1100]
            d=by[row["subtype"]];d["ref"]+=len(refs);d["matched"]+=len(S.one_to_one(refs,clicks))
    for d in negative.values():d["fp_min"]=d["clicks"]/d["minutes"] if d["minutes"] else None
    for d in by.values():d["recall"]=d["matched"]/d["ref"] if d["ref"] else None
    return dict(rows=R.summarize(conf),negative=dict(negative),v10_event_proxy=dict(by))

def run(st,rounds=ROUNDS):
    if st.get("final_used"):raise RuntimeError("Final fold already opened")
    if not 2<=rounds<=5:raise ValueError("Use 2–5 self-learning rounds")
    root=st.path/"selflearn";root.mkdir(parents=True,exist_ok=True)
    stamp=time.strftime("%Y%m%d-%H%M%S")+"-"+str(time.time_ns())
    folder=root/stamp;folder.mkdir();(folder/"labels").mkdir()
    cache=root/"cache";cache.mkdir(exist_ok=True)
    started=time.time()
    def progress(stage,**extra):
        E.atomic_json(root/"progress.json",dict(policy=POLICY,run=stamp,stage=stage,rounds=rounds,**extra))
    try:
        progress("inventory")
        rows=_records(st)
        if {r["fold"] for r in rows}!={1,2,3,4}:raise RuntimeError("Checked inventory must contain development folds 1–3 and validation 4")
        names=BF.B.F.legacy_model_inputs()
        # Only development features are prepared before fitting. Validation
        # data cannot influence masks, selection, thresholds or any model fit.
        dev=defaultdict(list)
        human_revision_new,human_reviews=H.snapshot(st)
        development=[r for r in rows if r["fold"] in E.DEV]
        for i,row in enumerate(development,1):
            it=prepare(st,row,names,cache)
            it["human"]=human_reviews.get(row["sha"],[]) if row["kind"] in E.POS else []
            dev[row["fold"]].append(it)
            if i%25==0 or i==len(development):progress("v10_baseline",files=i,total_files=len(development))
        pools={fold:training_pool(dev[fold]) for fold in E.DEV}
        # Previously saved human labels are an evaluation-only diagnostic.
        # They are never used to choose masks, thresholds or pseudo-labels.
        _,human_revision,_,_,_,reviewed=R.snapshot(st)
        audit=defaultdict(lambda:defaultdict(lambda:dict(tp=0,tn=0,fp=0,fn=0)))
        manifests=[];summaries=[];sizes=[]
        for fold in E.DEV:
            other=[pools[f] for f in E.DEV if f!=fold]
            masks=[np.ones(len(p["y"]),bool) for p in other]
            predictions={};previous={};initial={};uncertain={it["row"]["sha"]:np.zeros(len(it["y"]),bool) for it in dev[fold]}
            for step in range(1,rounds+1):
                progress("fitting",fold=fold,round=step,kept_training_rows=sum(int(m.sum()) for m in masks))
                model,size=fit(other,masks);sizes.append(size)
                dump(model,folder/f"fold-{fold}-round-{step}.joblib",compress=3)
                previous=predictions;predictions={}
                conf=dict(tp=0,tn=0,fp=0,fn=0)
                for it in dev[fold]:
                    row=it["row"];sha=row["sha"];y=it["y"]
                    with np.load(it["feature"],allow_pickle=False) as z:p=predict(model,z["x"])
                    predictions[sha]=p
                    if step==1:initial[sha]=p.copy()
                    uncertain[sha]|=disagreement(y,p,row["kind"] in E.NEG)
                    R.add_counts(conf,R.confusion(y,p>=S.FIRE))
                    if reviewed.get(sha) and row["kind"] in E.POS:
                        c=R.reviewed_event_confusion(it["t"],S.replay(it["t"],p),reviewed[sha])
                        R.add_counts(audit[step]["all"],c)
                        R.add_counts(audit[step][row["subtype"]],c)
                summary=dict(fold=fold,round=step,bytes=size,agreement_with_v10=R.summarize(conf),
                    uncertain_rows=sum(int(v.sum()) for v in uncertain.values()),
                    training_rows=sum(int(m.sum()) for m in masks))
                summaries.append(summary);E.atomic_json(folder/"rounds.json",summaries)
                print("SELFLEARN",json.dumps(summary),flush=True)
                if step<rounds:
                    progress("cleaning_training_folds",fold=fold,round=step)
                    masks=clean_pair(other,masks)
            for i,it in enumerate(dev[fold],1):
                row=it["row"];sha=row["sha"]
                state,certainty=resolve(it["y"],previous[sha],predictions[sha],uncertain[sha],row["kind"] in E.NEG)
                automatic_state=state
                state,human=H.apply(state,it.get("human",[]))
                manifests.append(save_labels(folder,it,state,certainty,previous[sha],predictions[sha],uncertain[sha],initial=initial[sha],automatic_state=automatic_state))
                if i%25==0 or i==len(dev[fold]):
                    E.atomic_json(folder/"manifest.partial.json",manifests)
                    progress("saving_labels",fold=fold,files=len(manifests),total_files=len(development))
        del other,masks,model
        # Train one baseline and one cleaned reference model using all
        # development folds. Validation 4 is opened only after both are fixed.
        progress("validation_models")
        if any(it.get("human") for items in dev.values() for it in items):
            del pools
            baseline_pools=[training_pool(dev[f],use_human=False) for f in E.DEV]
            baseline,size0=fit(baseline_pools,[np.ones(len(p["y"]),bool) for p in baseline_pools])
            del baseline_pools
        else:
            baseline,size0=fit(list(pools.values()),[np.ones(len(p["y"]),bool) for p in pools.values()])
            del pools
        clean=defaultdict(list)
        for fold,items in dev.items():
            for it in items:
                with np.load(folder/"labels"/(it["row"]["sha"]+".npz"),allow_pickle=False) as z:y=z["state"]
                clean[fold].append(dict(it,y=y))
        final_pools=[training_pool(clean[f]) for f in E.DEV]
        final,size1=fit(final_pools,[np.ones(len(p["y"]),bool) for p in final_pools])
        del final_pools
        dump(baseline,folder/"v10-baseline-64k.joblib",compress=3)
        dump(final,folder/"selflearn-64k.joblib",compress=3)
        valid=[]
        for row in rows:
            if row["fold"]!=S.VALID:continue
            it=prepare(st,row,names,cache);valid.append(it)
            with np.load(it["feature"],allow_pickle=False) as z:p=predict(final,z["x"])
            y=it["y"]
            cert=np.where(y==1,p,1-p).astype(np.float32)
            if row["kind"] in E.NEG:cert[:]=1
            with np.load(it["feature"],allow_pickle=False) as z:p0=predict(baseline,z["x"])
            manifests.append(save_labels(folder,it,y,cert,p,p,np.zeros(len(y),bool),validation=True,initial=p0))
        progress("evaluating_validation")
        comparison=dict(v10=validation_report(baseline,valid),selflearn=validation_report(final,valid),
                        baseline_bytes=size0,selflearn_bytes=size1)
        count_keys=("rows","original_tap","tap","not_tap","uncertain","disagreed","recovered_tap_rows","removed_tap_rows")
        totals=_sum([{k:m[k] for k in count_keys} for m in manifests if m["fold"] in E.DEV])
        report=dict(policy=POLICY,run=stamp,folder=str(folder),rounds=rounds,files=len(manifests),
            totals=totals,folds=summaries,validation=comparison,feature_count=len(names),
            human_revision=human_revision,selflearn_review_revision=human_revision_new,
            human_audit={str(step):{k:R.summarize(v) for k,v in kinds.items()} for step,kinds in audit.items()},
            v10_signature=BF.B.label_signature("v10"),budget_bytes=BUDGET,
            duration_s=time.time()-started,note="Development scores compare against imperfect V10 labels, not physical truth. Validation fold 4 is never relabeled or fitted. Certainty is stable model score support, not a calibrated probability of correctness.")
        E.atomic_json(folder/"manifest.json",manifests)
        E.atomic_json(folder/"report.json",report)
        E.atomic_json(root/"latest.json",report)
        progress("complete")
        return report
    except BaseException as exc:
        progress("failed",error=str(exc))
        raise

def copy_labels(st,records,label_dir):
    latest=status(st)["latest"]
    if not latest or latest.get("policy")!=POLICY:raise RuntimeError("Run V10 self-learning first")
    run_id=latest["run"]
    if not re.fullmatch(r"\d{8}-\d{6}-\d+",run_id):raise RuntimeError("Invalid self-learning run ID")
    folder=st.path/"selflearn"/run_id
    manifest={r["sha"]:r for r in json.loads((folder/"manifest.json").read_text())}
    if set(manifest)!={r["sha"] for _,r in records}:raise RuntimeError("Recording inventory changed; rerun self-learning")
    summaries=[]
    _,human_reviews=H.snapshot(st)
    for rec,row in records:
        m=manifest[row["sha"]]
        if any(m[k]!=row[k] for k in ("path","fold","kind")):raise RuntimeError("Recording metadata changed")
        if E.digest(E.raw(E.data_path(row["path"])))!=row["sha"]:raise RuntimeError("Recording content changed; rerun self-learning")
        with np.load(folder/"labels"/(row["sha"]+".npz"),allow_pickle=False) as z:
            y=z["automatic_state"] if "automatic_state" in z.files else z["state"];original=z["original"]
        if not np.isin(y,[-1,0,1]).all() or len(y)!=m["rows"]:raise RuntimeError("Invalid self-learned labels")
        if row["fold"]==S.VALID and (not m["validation_original"] or not np.array_equal(y,original)):
            raise RuntimeError("Validation labels must remain V10")
        if row["kind"] in E.NEG and np.any(y!=0):raise RuntimeError("Hard negative relabeled")
        if row["fold"] in E.DEV and row["kind"] in E.POS:y,_=H.apply(y,human_reviews.get(row["sha"],[]))
        rel=BF.B._rel(rec);path=label_dir/rec.category/(Path(rel).name+".npy")
        path.parent.mkdir(parents=True,exist_ok=True);np.save(path,y,allow_pickle=False)
        summaries.append(dict(rel=rel,**m))
    return latest,summaries
