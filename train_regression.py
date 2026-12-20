"""Standard feature/RFE/Optuna training adapter for continuous multi-output models.

Reuses the TAP feature engine, shared recursive elimination, trainer's
preprocessing/sampler/size estimator, and export_plus. The native multi-output
RF path is the regression model family already supported by export_plus.
No task-specific C generator, feature math, or size estimate lives here.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestRegressor

import export_plus as EX
import tap_f1_features as F
import select_tap_f1_features as RFE
import train_tap_f1 as T


def candidate_names(base_cols, *, include_lite=False):
    # Same full feature universe as the standard TAP RFE, without the
    # TAP-specific exclusions of absolute WL and absolute/cross-channel EMG.
    names=F.candidates(base_cols,wl=True,lite=include_lite,emg="all")
    # The standard WL-ratio family is optional in TAP but useful for contact.
    for name in F.TF.RATIO_NAMES:
        try:
            F.FeatureMaker(base_cols,[name])
        except KeyError:
            continue
        names.append(name)
    names=list(dict.fromkeys(names))
    EX.validate_feature_schema_accessors(names)
    return names


def regression_metrics(y,p,w):
    y,p,w=map(np.asarray,(y,p,w))
    known=(y>=0)&(w>0)
    if not known.any():
        return None
    d=p[known]-y[known]
    weight=w[known]
    return dict(mae=float(np.average(np.abs(d),weights=weight)),
                rmse=float(np.sqrt(np.average(d*d,weights=weight))),
                samples=int(known.sum()))


def prep(mode,x,other=None):
    if mode=="none":
        return T.fit_preprocessor(mode,x,other)
    if mode in ("normalize_l1","normalize_l2","normalize_max"):
        # Use the standard exporter's exact normalization implementation.
        scaler=EX.FirmwareNormalizer(norm=mode.split("_",1)[1],copy=True)
        a=scaler.fit_transform(np.asarray(x,np.float32))
        b=None if other is None else scaler.transform(np.asarray(other,np.float32))
        if not np.isfinite(a).all() or (b is not None and not np.isfinite(b).all()):
            raise ValueError("Nonfinite normalized input")
        return a,b,scaler
    return T.fit_preprocessor(mode,x,other)


def predict(model,scaler,x):
    raw=np.asarray(x,np.float32)
    return model.predict(raw if scaler is None else scaler.transform(raw.copy()))


def check_compiled_export(header,group,x,expected):
    """Compile the standard exporter's array interface; never generate trees here."""
    cc=shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return dict(status="not_run",reason="No host C compiler")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        shutil.copyfile(header,p/"model.h")
        (p/"check.c").write_text(
            "#define "+group.upper()+"_ARRAY_ONLY\n"
            '#include "model.h"\n'
            "int check(const float *x,float *y){return "+group+"_predict_probabilities_array(x,y);}\n")
        proc=subprocess.run([cc,"-std=c99","-O2","-fno-fast-math","-ffp-contract=off","-shared","-fPIC",
                             str(p/"check.c"),"-o",str(p/"check.so"),"-lm"],
                            capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError("export_plus C compile failed: "+proc.stderr[-3000:])
        lib=ctypes.CDLL(str(p/"check.so"))
        fn=lib.check; ptr=ctypes.POINTER(ctypes.c_float)
        fn.argtypes=[ptr,ptr];fn.restype=ctypes.c_int
        x=np.ascontiguousarray(x[:min(1024,len(x))],dtype=np.float32)
        expected=np.asarray(expected[:len(x)])
        out=np.empty(expected.shape,np.float32)
        for i in range(len(x)):
            if not fn(x[i].ctypes.data_as(ptr),out[i].ctypes.data_as(ptr)):
                raise ValueError("Compiled exporter rejected finite inputs")
        error=float(np.max(np.abs(out-expected)))
        if error>7.5e-5:
            raise ValueError(f"Compiled export parity failed: {error:g}")
        return dict(status="passed",max_abs_error=error,samples=len(x))


def train_regression(base,y,w,fold,record,base_cols,out,*,group="fit_3ch",
                     output_names=("CH1","CH2","CH3"),budget=4096,trials=1300,
                     include_lite=False,
                     threads=None,progress=lambda **kw:None):
    import optuna
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base,y,w,fold,record=map(np.asarray,(base,y,w,fold,record))
    if y.ndim!=2 or y.shape[1]!=len(output_names) or y.shape!=w.shape:
        raise ValueError("Multi-output target/weight shape mismatch")
    if np.any(fold<0) or not np.isfinite(base).all():
        raise ValueError("Invalid feature data/folds")
    threads=int(threads or os.environ.get("FIT_CHECK_THREADS",min(8,os.cpu_count() or 1)))
    complete=np.all((y>=0)&(w>0),axis=1)
    dev=fold!=0;test=fold==0
    fit=dev&complete
    folds=sorted(set(fold[fit].tolist()))
    if len(folds)<2 or not test.any() or not fit.any():
        raise ValueError("Need complete three-channel labels in separate development folds and a reserved fold")
    # All recordings are preserved for evaluation; RF cannot fit missing
    # output targets, so only complete three-channel rows enter training.
    # Partial rows are not relabeled as negatives or fabricated targets.
    B=base[fit];Y=y[fit];W=w[fit].mean(1);FOLD=fold[fit]
    names=candidate_names(base_cols,include_lite=include_lite)
    progress(stage="Standard feature extraction / RFE",current=0,total=1)
    selected,rfe=RFE.select_regression(B,Y,FOLD,list(base_cols),names,W,threads=threads)
    (out/"rfe_report.json").write_text(json.dumps(rfe,indent=2))
    (out/"feature_schema.json").write_text(json.dumps(dict(
        feature_map={str(i):n for i,n in enumerate(names)},
        output_names=list(output_names)),indent=2))
    # RFE creates nested feature pools. Tune the pool size along with
    # preprocessing and RF parameters, not a manually chosen feature list.
    options=[r for r in rfe["rounds"] if r["n"]<=254]
    if not options:
        raise ValueError("No exportable RFE round")
    # All options are selected by RFE using development data only.
    by_size={r["n"]:r["inputs"] for r in options}
    sizes=sorted(by_size)
    cols={n:i for i,n in enumerate(names)}
    union=sorted(set(n for v in by_size.values() for n in v),key=cols.__getitem__)
    maker=F.FeatureMaker(base_cols,union)
    X=maker(B)
    lookup={n:i for i,n in enumerate(union)}
    index_sets={n:[lookup[s] for s in by_size[n]] for n in sizes}
    # Four development folds, with the final holdout never used by RFE or Optuna.
    splits=[(np.flatnonzero(FOLD!=f),np.flatnonzero(FOLD==f)) for f in folds]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction="minimize",sampler=T.make_optuna_sampler(1,trials))
    def params(values):
        trees=int(values["n_estimators"])
        # 3-output RF: two children per branch, 6-byte compact nodes and
        # two extra float outputs per leaf. This is a proposal bound only;
        # the actual budget is always the standard export_plus estimator.
        max_leaves=max(2,min(64,budget//(20*trees)))
        leaves=2+int(float(values["leaf_fraction"])*(max_leaves-2))
        return dict(n_estimators=trees,max_leaf_nodes=leaves,
                    max_depth=int(values["max_depth"]),
                    min_samples_leaf=int(values["min_samples_leaf"]),
                    max_features=float(values["max_features"]),
                    max_samples=float(values["max_samples"]),
                    random_state=42,n_jobs=threads,criterion="squared_error")
    def fit_one(x,yy,ww,mode,cfg,other=None):
        a,b,scaler=prep(mode,x,other)
        model=RandomForestRegressor(**cfg)
        model.fit(a,yy,sample_weight=T.active_weights(ww))
        size=T.estimate_model_size_bytes(model)
        return model,scaler,b,size
    def objective(trial):
        n=trial.suggest_categorical("n_features",sizes)
        mode=trial.suggest_categorical("preprocessing",["none","normalize_l1","normalize_l2","normalize_max"])
        trial.suggest_int("n_estimators",4,min(48,budget//42))
        trial.suggest_float("leaf_fraction",0.,1.)
        trial.suggest_int("max_depth",2,12)
        trial.suggest_int("min_samples_leaf",2,64,log=True)
        trial.suggest_float("max_features",.35,1.)
        trial.suggest_float("max_samples",.65,1.)
        cfg=params(trial.params);selected=index_sets[n]
        scores=[];payload=[]
        for tr,va in splits:
            model,_,b,size=fit_one(X[tr][:,selected],Y[tr],W[tr],mode,cfg,X[va][:,selected])
            if size>budget:
                raise optuna.TrialPruned()
            d=model.predict(b)-Y[va]
            scores.append(float(np.average(np.mean(d*d,axis=1),weights=W[va])))
            payload.append(size)
        trial.set_user_attr("size_bytes",max(payload))
        return float(np.sqrt(np.mean(scores)))
    task_label={"lp_activity":"LP ACTIVITY","fit_3ch":"FIT CHECK"}.get(group,str(group).upper())
    def callback(study,trial):
        progress(stage=f"{task_label} Optuna regression training",current=trial.number+1,total=trials)
        if (trial.number+1)%10==0:
            print(f"{task_label} trials {trial.number+1}/{trials}",flush=True)
    # A reproducible sane seed trial makes smoke testing and short runs useful.
    seed_n=min(sizes,key=lambda n:abs(n-len(selected)))
    study.enqueue_trial(dict(n_features=seed_n,preprocessing="none",n_estimators=8,
                             leaf_fraction=.65,max_depth=6,min_samples_leaf=4,
                             max_features=1.,max_samples=.85))
    study.optimize(objective,n_trials=trials,callbacks=[callback],gc_after_trial=True)
    valid=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    if not valid:
        raise RuntimeError("No regression trial met the 4096-byte budget")
    best=min(t.value for t in valid)
    # The user's budget is a ceiling, not a reason to sacrifice quality.
    # Among statistically close candidates prefer the smaller implementation.
    close=[t for t in valid if t.value<=best+.005]
    ordered=sorted(close,key=lambda t:(t.user_attrs["size_bytes"],t.params["n_features"],t.value))
    ordered+=sorted([t for t in valid if t not in close],key=lambda t:t.value)
    for trial in ordered:
        chosen=by_size[trial.params["n_features"]]
        mode=trial.params["preprocessing"];cfg=params(trial.params)
        model,scaler,_,size=fit_one(X[:,index_sets[len(chosen)]],Y,W,mode,cfg)
        if size<=budget:
            break
    else:
        raise RuntimeError("Final model exceeds budget; no compliant candidate")
    indices=[cols[n] for n in chosen]
    artifact=dict(model=model,indices=indices,preprocessing=mode,preprocessor=scaler,
                  target_columns=list(output_names))
    info=dict(group_name=group,selected_indices=indices,preprocessing=mode,
              output_names=list(output_names),params=dict(trial.params),
              core_return_void=True)
    dump(artifact,out/"model.pkl")
    (out/"model_info.json").write_text(json.dumps(info,indent=2))
    progress(stage="export_plus validation",current=trials,total=trials)
    header=out/(group.upper()+".h")
    export=EX.export_to_c_header(artifact,info,header,out/"feature_schema.json",validate=True)
    if export["total_static_data_bytes"]!=size or size>budget:
        raise RuntimeError("Standard exporter size differs from budget estimator")
    selected_maker=F.FeatureMaker(base_cols,chosen)
    dev_x=selected_maker(base[fit])
    parity=check_compiled_export(header,group,dev_x,predict(model,scaler,dev_x))
    test_x=selected_maker(base[test])
    prediction=predict(model,scaler,test_x)
    avg=np.average(Y,axis=0,weights=W)
    return dict(model_bytes=size,budget_bytes=budget,features=chosen,
                feature_indices=indices,n_candidates=len(names),rfe_selected=len(selected),
                preprocessing=mode,parameters=cfg,trials=trials,
                cv_rmse=trial.value,best_cv_rmse=best,
                holdout=regression_metrics(y[test],prediction,w[test]),
                constant_baseline=regression_metrics(y[test],np.broadcast_to(avg,y[test].shape),w[test]),
                c_parity=parity,export=export,training_rows=int(fit.sum()),
                excluded_partial_development_rows=int((dev&~complete).sum()),
                development_recordings=int(len(np.unique(record[fit]))),
                heldout_recordings=int(len(np.unique(record[test]))),
                heldout_by_channel={str(c+1):regression_metrics(y[test,c],prediction[:,c],w[test,c])
                                    for c in range(y.shape[1])})
