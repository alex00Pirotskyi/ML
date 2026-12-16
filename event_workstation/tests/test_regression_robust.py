"""Regression uses standard firmware features and immutable hard negatives."""
import numpy as np
import pandas as pd
import pytest

from event_workstation import student as S, regression_features as RF, temporal_targets as TT
from event_workstation import continuous_tap as CT
from event_workstation.binary_f1 import B
from event_workstation.engine import State, atomic_json
from event_workstation import tap_score_v2 as V
import tap_f1_features as F
import tap_f1_augment as AUG
import generate_lean8_features as G


def raw_frame(n=120):
    raw=pd.DataFrame(np.full((n,len(S.RAW)),100.,np.float32),columns=S.RAW)
    raw["Timestamp"]=np.arange(n)*4+1200
    for j,c in enumerate(G.PSD_NOW):
        raw[c]=(np.arange(n)//4)*(j+1)+100
    for j,c in enumerate(G.WL):
        raw[c]=(np.arange(n)//4)*(j+3)*500+10000
    return raw


def test_regression_features_match_standard_firmware_pipeline(monkeypatch):
    df=raw_frame()
    monkeypatch.setenv("TAP_F1_COMPUTE_FRAMES","1")
    cols=RF.base_columns(S.RAW)
    pool=RF.candidate_names(S.RAW)
    assert all(c in pool for c in F.LITE_COLUMNS)
    assert not any(c in pool for c in S.RAW_EMG)
    assert any(c.startswith("p_core->ratio(") for c in pool)
    assert any(c.startswith("p_core->diff(") for c in pool)
    F.assert_no_wl(pool)
    names=[*F.LITE_COLUMNS,*pool[:8],next(c for c in pool if c.startswith("p_core->ratio("))]
    for placement in (None,AUG.draw("sample.csv"),AUG.stress("sample.csv","placement")):
        base,standard_cols=B.base_fields(df,"DATA_TAP/TAP/sample.csv",True,placement=placement)
        actual=RF.base_fields(df,S.RAW,placement)
        assert cols==standard_cols
        np.testing.assert_array_equal(actual,base)
        expected=F.FeatureMaker(cols,names)(base)
        integers=np.setdiff1d(np.arange(len(names)),F.FeatureMaker(cols,names).float_columns)
        expected[:,integers]=np.round(expected[:,integers])
        np.testing.assert_array_equal(RF.transform(actual,cols,names),expected)


def test_rfe_sample_never_uses_holdout_and_keeps_hard_negative(tmp_path,monkeypatch):
    y=np.tile([0.,1.,.2,0.,1.,0.],3)
    folds=np.repeat([1,2,3],6)
    hard=np.tile([True,False,False,False,False,True],3)
    ix=RF.sample_indices(y,folds,hard,max_rows=100)
    assert set(folds[ix])=={1,2,3}
    assert np.any((y[ix]>0)&(y[ix]<1))
    assert set(y[ix])==set(y)
    assert hard[ix].any()
    with pytest.raises(RuntimeError,match="development folds"):
        RF.sample_indices(y,np.where(folds==3,4,folds),hard)
    def select(base,target,fold,cols,candidates,weights,**kwargs):
        assert set(fold)=={1,2,3}
        assert np.any((target>0)&(target<1))
        assert base.shape[1]==len(RF.base_columns(S.RAW))
        assert weights.shape==target.shape
        return [S.RAW_ACC[0],F.LITE_COLUMNS[0]],{"selected":[S.RAW_ACC[0],F.LITE_COLUMNS[0]]}
    monkeypatch.setattr(RF.RFE,"select_regression",select)
    base=np.zeros((len(y),len(RF.base_columns(S.RAW))),np.float32)
    names,report=RF.select_features(base,y,folds,hard,S.RAW,tmp_path,2)
    assert names==report["selected"]
    assert report["hard_rows"]>0


def test_evidence_alignment_retains_exact_human_anchor_and_avoids_unsupported_early_rows():
    n=160;t=1200.+np.arange(n)*4.4
    baseline=np.zeros(n,np.int8);score=np.full(n,.05)
    baseline[48:52]=1;score[48:52]=.99
    s={"ptr":np.zeros(n,np.int8)}
    p={"ex":np.zeros((n,3)),"exE":np.zeros((n,3,5))}
    reviews=[dict(lo=50,hi=50,decision=1,seq=1)]
    causal,w,_,_=TT.build(t,baseline,score,reviews,"TAP",s,p,robust=True)
    aligned,wa,_,c=TT.build(t,baseline,score,reviews,"TAP",s,p,wide=True,robust=True)
    assert np.all(causal[50:54]==1)
    assert w[50]>w[53]
    assert np.all(aligned[48:52]==1)
    assert aligned[50]==1 and wa[50]==3
    assert c["human_v2_usable"]==1
    # Low scores alone cannot authorize earlier positive supervision.
    baseline[:]=0;score[:]=.05
    aligned,_,_,_=TT.build(t,baseline,score,reviews,"TAP",s,p,wide=True,robust=True)
    assert not np.any(aligned[:50]==1)


def test_negative_hard_rows_retain_high_score_and_diverse_background():
    t=1200+np.arange(500)*4.4
    score=np.zeros(len(t));score[100]=.99;score[300]=.8
    mask=RF.hard_rows(t,score,limit=64)
    assert mask[100] and mask[300]
    assert 2<mask.sum()<=64
    assert not RF.hard_rows(t[:0],score[:0]).any()


def test_robust_assembly_uses_negative_oof_scores_and_preserves_fold_alignment(tmp_path,monkeypatch):
    st=State(tmp_path)
    sid=V.create_session(st,"Regression robust")["id"]
    run="20261215-123456-abcdef123456"
    folder=V.root(st)/"runs"/run
    (folder/"scores").mkdir(parents=True)
    rows=[];data={}
    for i,(kind,sub) in enumerate((("TAP","normal"),("SWIPE","swipe"),("FINGER","fist")),1):
        sha=str(i)*64;path=f"{kind}.csv"
        df=raw_frame(160)
        t=df.Timestamp.to_numpy(float)
        b=np.zeros(len(t),np.int8);score=np.full(len(t),.05)
        if kind in S.POS:b[50:54]=1;score[50:54]=.99
        else:score[60]=.99
        np.savez_compressed(folder/"scores"/(sha+".npz"),timestamp=t.astype(np.int64),baseline=b,score=score)
        with st.connect() as c:
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,path,i,kind,sub,"checked",len(t),""))
        rows.append(dict(sha=sha,path=path,fold=i,kind=kind,subtype=sub))
        data[path]=df
    atomic_json(folder/"manifest.json",dict(policy=V.POLICY,run=run,session_id=sid,recordings=rows))
    monkeypatch.setattr(S,"data_path",lambda path:tmp_path/path)
    monkeypatch.setattr(S,"read_df",lambda path,digest:(data[path.name],digest))
    monkeypatch.setattr(S.TS,"signals",lambda df:{"t":df.Timestamp.to_numpy(float),"ptr":np.zeros(len(df))})
    monkeypatch.setattr(S.TS,"prepare",lambda s:{"ex":np.zeros((len(s["t"]),3)),"exE":np.zeros((len(s["t"]),3,5))})
    meta={}
    X,y,w,info=S.assemble(st,False,{},run,meta)
    assert X.shape[1]==len(RF.base_columns(S.RAW))
    assert info["represented_files"]==info["eligible_files"]==3
    assert set(meta["folds"])=={1,2,3}
    assert np.all(y[meta["hard"]]==0)
    assert np.all(meta["folds"][meta["hard"]]==3)
    assert meta["hard"].sum()==info["hard_negative_rows"]>0
    assert np.min(w[meta["hard"]])>=6.


@pytest.mark.parametrize("family",["xgb","lgbm"])
def test_selected_feature_schema_exports_both_regression_families(tmp_path,family):
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    names=[S.RAW_ACC[0],S.RAW_ACC[1],F.LITE_COLUMNS[0]]
    rng=np.random.default_rng(42)
    X=rng.integers(0,1000,(200,3)).astype(np.float32)
    y=np.clip(X[:,0]/1000.,0,1)
    model=(XGBRegressor(n_estimators=4,max_depth=2,n_jobs=1,objective="reg:squarederror") if family=="xgb"
           else LGBMRegressor(n_estimators=4,max_depth=2,num_leaves=4,min_child_samples=4,n_jobs=1,verbosity=-1))
    model.fit(X,y)
    schema=tmp_path/"schema.json"
    atomic_json(schema,{"feature_names":names,"feature_map":{str(i):n for i,n in enumerate(names)}})
    row=dict(trial=0,bytes=1000,params={},target_shape="tight",core_weight=1.,
             passes_caps=False,nominal={"by_kind":{}},placement={"by_kind":{}})
    out=tmp_path/"candidate"
    detail=S._export_candidate(model,row,out,schema,dict(finger=1,fist=1,hand=1,other=1),names)
    assert detail["size_bytes"]<=S.BUDGET
    assert detail["status"]=="experimental_caps_failed"
    assert (out/"TAP_EVENT.h").is_file()
    from joblib import load
    saved=load(out/"model.joblib")
    assert saved["indices"]==list(range(len(names)))
    np.testing.assert_allclose(saved["model"].predict(X),model.predict(X))



def test_regression_selector_requests_and_enforces_hard_250_feature_cap(monkeypatch):
    import select_tap_f1_features as RFE

    captured = {}
    monkeypatch.setattr(RFE, "drop_twins", lambda X, sub: np.arange(X.shape[1]))

    def oversized_rfe(X, y, fold, names, threads, log, **kwargs):
        captured.update(kwargs)
        chosen_names = list(names[:251])
        chosen = dict(inputs=chosen_names, n=len(chosen_names), rmse=0.1, se=0.0)
        rounds = [dict(inputs=chosen_names, n=len(chosen_names), rmse=0.1, se=0.0)]
        return chosen, rounds, sorted(set(fold.tolist()))

    monkeypatch.setattr(RFE, "rfe", oversized_rfe)
    base_cols = [f"base_{i}" for i in range(260)]
    base = np.random.default_rng(5).normal(size=(60, 260)).astype(np.float32)
    target = np.linspace(0.0, 1.0, 60, dtype=np.float32)
    fold = np.repeat([1, 2, 3], 20)

    with pytest.raises(RuntimeError, match="250"):
        RFE.select_regression(base, target, fold, base_cols, base_cols,
                              np.ones(len(target)), threads=1, log=lambda *_: None)
    assert captured["max_keep"] == 250


def test_teacher_training_pool_uses_original_and_augmented_views(tmp_path, monkeypatch):
    target = np.array([0., 1., 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    sample_weight = np.ones(len(target), dtype=np.float32)
    monkeypatch.setattr(
        CT, "build",
        lambda *args, **kwargs: (target.copy(), sample_weight.copy(), [], {}),
    )

    feature = tmp_path / "teacher_features.npz"
    x = np.zeros((len(target), 2), dtype=np.float32)
    aug = np.ones((len(target), 2), dtype=np.float32)
    np.savez_compressed(feature, x=x, aug=aug)
    item = dict(
        row={"kind": "TAP", "subtype": "normal"},
        t=1200. + np.arange(len(target)) * 4.4,
        seed=np.zeros(len(target), dtype=np.float32),
        ids=np.zeros(len(target), dtype=np.int64),
        human=[],
        feature=feature,
    )

    X, y, weights = CT.training_pool([item], max_rows=100)
    assert len(X) == 10
    assert set(np.unique(X[:, 0])) == {0.0, 1.0}
    assert len(y) == len(weights) == 10
    assert np.count_nonzero(np.isclose(weights, 6.0)) == 1
    assert np.count_nonzero(np.isclose(weights, 4.2)) == 1
    assert np.count_nonzero(np.isclose(weights, 1.0)) == 4
    assert np.count_nonzero(np.isclose(weights, 0.7)) == 4


def test_legacy_continuous_score_runs_remain_viewable_but_are_not_current():
    assert CT.is_continuous_policy(CT.POLICY)
    assert CT.is_continuous_policy("v10-continuous-score-v1")
    assert not CT.is_continuous_policy("binary-score-v1")
