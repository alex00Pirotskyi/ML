"""Read-only V10/Optuna comparison on a common, frozen validation fold.

Raw score runs are not firmware clicks. Counts are based on observed samples
at the exact trainer threshold, without quantization, rearming or extrapolation.
The existing labeling, replay, training and readiness logic is untouched.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np

from . import engine as E, selflearn as M, student as S, student_artifacts as A
from . import binary_f1 as BF, reference64 as R
from .tap_contacts import GAP_MS
from .tap_report import extra_rows

VERSION=2
THRESHOLD=S.FIRE
NEAR_MS=40


def run_lengths(t,p,threshold=THRESHOLD,max_gap=S.MAX_GAP):
    """Length of each maximal contiguous >= threshold run, per recording."""
    t=np.asarray(t,dtype=np.float64);p=np.asarray(p)
    if t.ndim!=1 or p.shape!=t.shape:raise ValueError("Probability/timestamp shape mismatch")
    if not np.isfinite(t).all():raise ValueError("Invalid timestamps")
    indices=np.flatnonzero(np.isfinite(p)&(p>=threshold))
    if not len(indices):return np.empty(0,dtype=np.int64)
    dt=np.diff(t[indices])
    breaks=np.flatnonzero((np.diff(indices)!=1)|(dt<=0)|(dt>max_gap))+1
    return np.diff(np.r_[0,breaks,len(indices)])


def trainer_rows(y,kind,finite=None):
    """The standard final builder's fold-4 row policy.

    Fold 4 has no human override mask and no augmentation. Reference models
    use their own feature matrix; finite can be supplied from the actual
    selected final-model schema to restrict every model to the same rows.
    """
    y=np.asarray(y,np.int8)
    thin=BF.B.thin_tap_rows(y,kind,BF.B.DEFAULT_TAP_ROW_SHARE)
    keep=thin>=0
    if keep.sum()<BF.B.MIN_ROWS:keep[:]=False
    if finite is not None:
        finite=np.asarray(finite,bool)
        if finite.shape!=keep.shape:raise ValueError("Invalid finite-row mask")
        keep&=finite
    return keep


def subtype(row):
    return row.get("subtype") or E.subtype(row["kind"],Path(row["path"]).name)


class Accumulator:
    def __init__(self):
        self.full=dict(tp=0,tn=0,fp=0,fn=0)
        self.trainer=dict(tp=0,tn=0,fp=0,fn=0)
        self.extras=Counter()
        self.by_kind={}
        self.skipped_files=0

    def add(self,row,t,y,p,keep):
        t=np.asarray(t);y=np.asarray(y,np.int8);p=np.asarray(p)
        keep=np.asarray(keep,bool)
        if not(t.shape==y.shape==p.shape==keep.shape) or y.ndim!=1:
            raise ValueError("Validation arrays do not align")
        if not np.isin(y,[0,1]).all():raise ValueError("Holdout labels are not binary")
        known=np.isfinite(p)
        if np.any((p[known]<0)|(p[known]>1)):raise ValueError("Invalid model probability")
        R.add_counts(self.full,R.confusion(np.where(known,y,-1),p>=THRESHOLD))
        R.add_counts(self.trainer,R.confusion(y[keep&known],p[keep&known]>=THRESHOLD))
        self.extras.update(extra_rows(t,y,p>=THRESHOLD,row["kind"] in E.NEG,NEAR_MS))
        if not keep.any():self.skipped_files+=1
        k=self.by_kind.setdefault(subtype(row),dict(recordings=0,samples=0,
            scored_samples=0,above_samples=0,reference_curves=0,negative=row["kind"] in E.NEG,
            lengths=Counter()))
        k["recordings"]+=1;k["samples"]+=len(t);k["scored_samples"]+=int(known.sum())
        lengths=run_lengths(t,p)
        k["reference_curves"]+=len(run_lengths(t,y,threshold=1.0))
        k["above_samples"]+=int(lengths.sum())
        k["lengths"].update(map(int,lengths))

    def report(self):
        if sum(self.extras.values()) != self.full["fp"]:
            raise ValueError("Extra samples do not reconcile with fold 4 false positives")
        groups={}
        for name,k in sorted(self.by_kind.items()):
            h=k["lengths"]
            groups[name]={**{key:value for key,value in k.items() if key!="lengths"},
                "length_histogram":{str(n):int(c) for n,c in sorted(h.items())},
                "curves":int(sum(h.values())),"max_consecutive":max(h,default=0)}
        return dict(full=R.summarize(self.full),trainer=R.summarize(self.trainer),
                    extra_samples={k:self.extras[k] for k in
                                   ("overhang","detached_near","detached_far","locked_negative")},
                    skipped_trainer_files=self.skipped_files,groups=groups)


def native_metrics(winner):
    """Exact values already computed by train_tap_f1, not a proxy CV score."""
    info=winner.get("training_info") or {}
    def at_threshold(key):
        m=next((m for m in info.get(key,[]) if abs(float(m["threshold"])-THRESHOLD)<1e-9),None)
        if m is None:return None
        return R.summarize({k:int(m[k.upper()]) for k in ("tp","tn","fp","fn")})
    return dict(cv_f1=winner.get("cv_f1"),holdout_f1=winner.get("f1"),
        train=at_threshold("train_metrics_by_threshold"),holdout=at_threshold("test_metrics_by_threshold"),
        model=winner.get("model"),bytes=winner.get("bytes",winner.get("size_bytes")),
        trial=winner.get("trial"),cv_folds=info.get("roadmap_cv_validation_folds"),
        holdout_fold=info.get("roadmap_test_fold"))


def read_scores(folder,row):
    with np.load(folder/"labels"/(row["sha"]+".npz"),allow_pickle=False) as z:
        t=z["t"];y=z["original"];p0=z["ml_prob_initial"];p1=z["ml_prob"];ts=z["timestamp"]
    if len(t)!=row["rows"] or not (t.shape==y.shape==p0.shape==p1.shape==ts.shape):
        raise ValueError("Saved validation rows do not align: "+row["path"])
    return t,y,p0,p1,ts


def final_predictor(st,run_id,ref_run):
    if not run_id:return None
    folder=A.run_path(st,run_id)
    report=A.read_json(folder/"report.json",{})
    if report.get("selflearn_run")!=ref_run or report.get("pipeline")!=M.POLICY:
        return None
    if A.read_json(folder/"training_status.json",{}).get("stage")!="complete":
        return None
    from joblib import load
    schema=A.read_json(folder/"feature_schema.json",{})
    names=schema.get("feature_names")
    if not names:raise ValueError("Missing final feature schema")
    if report.get("wl_free"):BF.B.F.assert_no_wl(names)
    return folder,report,names,BF.Predictor(load(A.artifact_path(st,run_id,"model.joblib")))


def final_predictions(row,ts,y,names,predictor,wl_free):
    """Use the saved final export model and standard feature extraction."""
    df,_=E.read_df(E.data_path(row["path"]),row["sha"])
    if not np.array_equal(df["Timestamp"].to_numpy(np.int64),ts):
        raise ValueError("Validation source timestamps changed")
    target=BF.T.derive_binary_target(df["class_id"].to_numpy(),BF.T.TARGET_CLASS_ID,y)
    if not np.array_equal(target,y):
        raise ValueError("Validation target differs from saved binary V10 labels")
    if wl_free:df=BF.B.no_wl_frame(df)
    X=BF.feature_matrix(df,row["path"].removesuffix(".gz"),names)
    finite=np.isfinite(X).all(axis=1)
    p=np.full(len(y),np.nan,dtype=np.float64)
    if finite.any():p[finite]=predictor.predict(X[finite])
    return p,finite


def build(st,run,final_run=None):
    latest=M.status(st)["latest"]
    if not latest or latest.get("run")!=run:
        raise ValueError("Open the latest completed V10 run")
    info,folder,rows=M.completed_round(st,latest)
    if info.get("policy")!=M.POLICY:raise ValueError("Generate current WL-free V10 labels first")
    validation=[r for r in rows if r["fold"]==S.VALID]
    if not validation:raise ValueError("No validation fold")
    # Cache only immutable completed outputs. A new final export gets its
    # own file, and no existing learning/model artifact is rewritten.
    final_folder=None
    if final_run:
        f=A.run_path(st,final_run)
        report=A.read_json(f/"report.json",{})
        if (report.get("selflearn_run")==run and report.get("pipeline")==M.POLICY
                and A.read_json(f/"training_status.json",{}).get("stage")=="complete"):
            final_folder=f
    cache=folder/("comparison-v%d.json"%VERSION if final_folder is None else
                  "comparison-v%d-%s.json"%(VERSION,final_run))
    saved=A.read_json(cache,None)
    if (saved and saved.get("version")==VERSION and saved.get("run")==run
            and saved.get("final_run")==(final_run if final_folder else None)):
        return saved
    final=final_predictor(st,final_run,run) if final_folder else None
    accum={"original":Accumulator(),"cleaned":Accumulator()}
    if final:accum["optimized"]=Accumulator()
    for row in validation:
        t,y,p0,p1,ts=read_scores(folder,row)
        scores={"original":p0,"cleaned":p1}
        if final:
            _,report,names,predictor=final
            scores["optimized"],_=final_predictions(row,ts,y,names,predictor,bool(report.get("wl_free")))
        # Compare on identical rows even if only one model lacks a score.
        finite=np.logical_and.reduce([np.isfinite(p) for p in scores.values()])
        keep=trainer_rows(y,row["kind"],finite)
        for name,p in scores.items():
            accum[name].add(row,t,y,np.where(finite,p,np.nan),keep)
    result=dict(version=VERSION,run=run,fold=S.VALID,threshold=THRESHOLD,
        near_ms=NEAR_MS,contact_gap_ms=GAP_MS,
        max_gap_ms=S.MAX_GAP,tap_row_share=BF.B.DEFAULT_TAP_ROW_SHARE,recordings=len(validation),
        models={k:v.report() for k,v in accum.items()},
        final_run=final_run if final else None,
        optuna=native_metrics(final[1]["winner"]) if final else None,
        trainer_mask=("standard row thinning, file minimum and final schema finite rows" if final else
                      "standard row thinning and file minimum; final schema not available"))
    if final:
        native=result["optuna"]["holdout"]
        scored=result["models"]["optimized"]["trainer"]
        result["native_holdout_matches"]=(
            all(native[k]==scored[k] for k in ("tp","tn","fp","fn")) if native else None)
    E.atomic_json(cache,result)
    return result
