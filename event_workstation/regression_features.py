"""Standard relative TAP feature pipeline for continuous readiness regression.

RFE preserves every fractional target and uses weighted regression error
on folds 1-3. The final model fits continuous temporal targets.
Never use absolute EMG/WL as model inputs or fold 4/0 for feature selection.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

import tap_f1_features as F
import tap_f1_augment as AUG
import generate_lean8_features as G
import select_tap_f1_features as RFE


POLICY = "standard-robust-relative-rfe-v1"
CONTINUOUS_POLICY = "standard-continuous-regression-rfe-v4-review-max250"
PREVIOUS_CONTINUOUS_POLICY = "standard-continuous-regression-rfe-v3-max250"
MAX_SELECTED_FEATURES = 250


def base_columns(raw):
    return list(raw)+list(F.LITE_COLUMNS)


def base_fields(df,raw,placement=None):
    """Same frame and augmentation contract as build_tap_f1_dataset."""
    raw=list(raw)
    B=df[raw].to_numpy(np.float32)
    if not np.isfinite(B).all():
        raise ValueError("nonfinite raw feature inputs")
    rows=G.frame_rows(df[G.PSD_NOW].to_numpy(np.int64),
                      df[G.WL].to_numpy(np.float64))
    frames=np.zeros(len(B),np.int64)
    frames[rows]=1
    frames=np.cumsum(frames)
    if placement is not None:
        B=AUG.apply(B,raw,placement)
    return np.hstack([B,F.lite_rows(B,raw,frames)]).astype(np.float32,copy=False)


def candidate_names(raw):
    # The standard relative within-channel diffs plus the robust
    # same-zone/time ratios. No absolute EMG codes or WL inputs.
    out=list(dict.fromkeys(F.candidates(raw,wl=False,lite=True,emg="within")
                          +F.candidates(raw,wl=False,lite=True,emg="robust")))
    F.assert_no_wl(out)
    return out


def transform(base,cols,names):
    maker=F.FeatureMaker(cols,names)
    X=maker(base)
    integer=np.setdiff1d(np.arange(len(names)),maker.float_columns)
    if len(integer):
        X[:,integer]=np.round(X[:,integer])
    return X


def hard_rows(t,score,limit=256):
    """High-scoring rows in LOCKED negative files, with temporal diversity.

    Cross-fitted scores rank known negatives; they never change their labels.
    Keep a neighborhood around each selected peak, including all nearby rows.
    """
    t=np.asarray(t,dtype=float);score=np.asarray(score,dtype=float)
    if t.shape!=score.shape or not np.isfinite(score).all():
        raise ValueError("Invalid negative OOF score alignment")
    eligible=np.flatnonzero(t>=1100.)
    if not len(eligible):return np.zeros(len(t),bool)
    order=eligible[np.argsort(-score[eligible],kind="stable")]
    out=np.zeros(len(t),bool)
    # Top local peaks even when the teacher is already quite confident
    # that the entire file is negative: no threshold can starve a subtype.
    centers=[]
    for k in order:
        if any(abs(t[k]-t[j])<40. for j in centers):continue
        centers.append(int(k))
        out|=(abs(t-t[k])<=20.)&(t>=1100.)
        if len(centers)>=24 or out.sum()>=limit:break
    ix=np.flatnonzero(out)
    if len(ix)>limit:
        keep=ix[np.argsort(-score[ix],kind="stable")[:limit]]
        out[:]=False;out[keep]=True
    return out


def sample_indices(y,fold,hard,max_rows=160000,seed=20261203,*,reviewed=None):
    """Development-fold-stratified RFE sample retaining fractional scores."""
    y=np.asarray(y);fold=np.asarray(fold);hard=np.asarray(hard,dtype=bool)
    if not (y.shape==fold.shape==hard.shape):
        raise ValueError("Feature selection sample alignment")
    if set(np.unique(fold))!={1,2,3}:
        raise RuntimeError("RFE requires all three development folds only")
    rng=np.random.default_rng(seed)
    blocks=[]
    # Equal fold quotas, roughly equal core/background, and keep hard
    # negatives at least as well represented as easy negatives.
    for f in (1,2,3):
        masks=[(fold==f)&(y>0),(fold==f)&(y==0)&hard,
               (fold==f)&(y==0)&~hard]
        groups=[np.flatnonzero(m) for m in masks]
        if not len(groups[0]) or not (len(groups[1])+len(groups[2])):
            raise RuntimeError(f"RFE fold {f} lacks supervised positive or negative rows")
        for a,frac in zip(groups,(.40,.35,.25)):
            n=min(len(a),max(1,int(max_rows*frac/3)))
            if n:blocks.append(rng.choice(a,n,replace=False))
    selected=np.sort(np.concatenate(blocks))
    if reviewed is None:
        return selected
    reviewed=np.asarray(reviewed,dtype=bool)
    if reviewed.shape!=y.shape or np.any(reviewed & (y<0)):
        raise ValueError("Reviewed RFE samples must be aligned and supervised")
    # A single explicit rejection can be much rarer than a mined negative.
    # It and every confirmed peak survive even when a fold quota is full.
    return np.union1d(selected,np.flatnonzero(reviewed))


def select_features(base,y,fold,hard,raw,folder,threads,weights=None,*,reviewed=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ix=sample_indices(y,fold,hard,reviewed=reviewed)
    cols=base_columns(raw)
    target=np.asarray(y[ix],np.float32)
    if not np.isfinite(target).all() or np.any((target<0)|(target>1)):
        raise ValueError("Invalid continuous RFE target")
    w=np.ones(len(ix),np.float64) if weights is None else np.asarray(weights[ix],np.float64)
    w*=1.+3.*target*target
    np.save(folder/"y.npy",target,allow_pickle=False)
    np.save(folder/"fold.npy",fold[ix],allow_pickle=False)
    (folder/"meta.json").write_text(json.dumps({"base_cols":cols,"target":"continuous"}))
    names,report=RFE.select_regression(base[ix],target,fold[ix],cols,candidate_names(raw),w,threads=threads)
    if len(names)>MAX_SELECTED_FEATURES:
        raise RuntimeError(f"Regression feature selector exceeded the hard {MAX_SELECTED_FEATURES}-feature limit")
    F.assert_no_wl(names)
    report.update(policy=CONTINUOUS_POLICY,max_features=MAX_SELECTED_FEATURES,
                  reviewed_rows=int(np.count_nonzero(reviewed[ix])) if reviewed is not None else 0,
                  rows=len(ix),
                  selected_feature_count=len(names),
                  supervision="continuous readiness; weighted RMSE and MAE",
                  hard_rows=int(hard[ix].sum()),fractional_rows=int(((target>0)&(target<1)).sum()))
    return names,report
