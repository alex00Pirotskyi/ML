"""The active TAP score pipeline fits floats end-to-end, not binary states."""
import numpy as np
import pandas as pd
import pytest

from event_workstation import continuous_tap as C, student as S, tap_score_v2 as V
from event_workstation.engine import State, atomic_json
import select_tap_f1_features as RFE


def sample():
    t=1200.+np.arange(200)*6.4
    seed=np.zeros(len(t),np.float32);ids=np.zeros(len(t),np.int64)
    for i,k in enumerate((50,100),1):
        ix=np.arange(k-4,k+5)
        ids[ix]=i;seed[ix]=np.exp(-.5*((ix-k)/2.)**2)
    return t,seed,ids


def review(k,decision,seq=1):
    return dict(lo=k,hi=k,decision=decision,seq=seq)


def test_v10_confidence_and_background_retained_without_binarization():
    t,seed,ids=sample()
    score=np.full(len(t),.1,np.float32)
    score[150:153]=.9
    y,w,trace,stats=C.build(t,seed,ids,[],"TAP",score)
    np.testing.assert_array_equal(y[ids>0],seed[ids>0])
    assert y[46]<1 and 0<y[49]<1 and y[50]==1
    assert y[45]==0 and w[45]>0
    assert y[151]==-1 and w[151]==0
    assert stats["unique_trainable_events"]==2
    assert stats["v10_retained_with_low_support"]==2
    assert stats["fractional_rows"]>0


def test_flat_profile_preserves_centers_and_fractional_shoulders():
    t,seed,ids=sample()
    y,w,_,stats=C.build(t,seed,ids,[],"SWIPE",flat=True)
    assert y[50]==y[100]==1
    assert np.count_nonzero(y[45:56]==1)>=3
    assert np.any((y[45:56]>0)&(y[45:56]<1))
    assert y[75]==0
    assert stats["unique_trainable_events"]==2


def test_human_annotations_correct_event_not_whole_recording():
    t,seed,ids=sample()
    score=seed.copy();score[150:153]=.9
    reviews=[review(50,0),review(151,1,2),review(175,0,3),review(180,-1,4)]
    y,w,trace,stats=C.build(t,seed,ids,reviews,"SWIPE",score,flat=False)
    assert np.all(y[46:55]==0)
    np.testing.assert_array_equal(y[ids==2],seed[ids==2])
    assert y[151]==1 and 0<y[150]<1
    assert y[175]==0 and w[175]==3
    assert y[180]==-1 and w[180]==0
    assert stats["human_yes"]==stats["human_v2_usable"]==1
    assert stats["unique_trainable_events"]==2
    assert stats["human_no"]==2


def test_negative_categories_stay_zero_even_if_score_is_one():
    t,seed,ids=sample()
    y,w,_,_=C.build(t,seed,ids,[],"FINGER",np.ones(len(t)))
    assert np.all(y==0)


def test_teacher_is_real_regressor_and_preserves_fractional_targets(tmp_path):
    t,seed,ids=sample()
    items=[]
    for i,kind in enumerate(("TAP","FINGER")):
        x=np.column_stack([seed,np.arange(len(t))]).astype(np.float32)
        path=tmp_path/f"{kind}.npz";np.savez(path,x=x,aug=x)
        items.append(dict(row=dict(kind=kind,subtype="finger" if i else "normal"),feature=path,
                          t=t,seed=seed,ids=ids,human=[]))
    X,y,w=C.training_pool(items)
    assert np.any((y>0)&(y<1)) and np.any(y==0)
    model,n=C.fit(items,1)
    assert model.get_params()["objective"]=="regression"
    assert n==len(y)
    pred=C.predict(model,X)
    assert pred.shape==y.shape and np.isfinite(pred).all()
    assert np.all((pred>=0)&(pred<=1))


def test_real_scalar_rfe_is_not_binary_and_error_shape_is_scalar():
    rng=np.random.default_rng(3)
    base=rng.random((180,3),dtype=np.float32)
    y=np.clip(base[:,0]*.8+.1,0,1)
    folds=np.repeat([1,2,3],60)
    names=list(S.RAW_ACC[:3])
    selected,report=RFE.select_regression(base,y,folds,names,names,np.ones(len(y)),threads=1,log=lambda *_:None)
    assert report["task"]=="scalar_regression"
    assert set(report["validation_folds"])=={1,2,3}
    assert set(selected)<=set(names)
    assert 0<=report["chosen_rmse"]<1


def test_score_upgrade_preserves_reviews_but_requires_regeneration(tmp_path):
    st=State(tmp_path)
    sid=V.create_session(st,"Continuous upgrade")["id"]
    run="20261215-123456-abcdef123456"
    rows=[dict(sha="a"*64,fold=1,kind="TAP",rows=100),
          dict(sha="b"*64,fold=2,kind="SWIPE",rows=100),
          dict(sha="c"*64,fold=3,kind="FINGER",rows=100)]
    data=dict(policy=V.POLICY,run=run,session_id=sid,review_revision=0,recordings=rows)
    folder=V.root(st)/"runs"/run;folder.mkdir(parents=True)
    atomic_json(folder/"manifest.json",data)
    atomic_json(V.root(st)/"latest.json",dict(run=run))
    V.save_review(st,sid,run,"a"*64,100,10,10,1,[10,10],"test-yes-0001")
    V.save_review(st,sid,run,"b"*64,100,20,20,1,[20,20],"test-yes-0002")
    data["review_revision"]=V.review_revision(st,sid)
    atomic_json(folder/"manifest.json",data)
    assert V.review_diagnostics(st,sid,require_continuous=True)["scores_stale"]
    with pytest.raises(RuntimeError,match="Regenerate continuous"):
        V.regression_training_gate(st,sid,require_continuous=True)
    data["score_target_policy"]=C.POLICY
    atomic_json(folder/"manifest.json",data)
    gate=V.regression_training_gate(st,sid,require_continuous=True)
    assert gate["tap_decisions"]==2
    assert not V.review_diagnostics(st,sid,require_continuous=True)["scores_stale"]
