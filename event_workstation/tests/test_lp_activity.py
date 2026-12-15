import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from event_workstation import lp_activity as A, lp_activity_web as WEB
from event_workstation import simple_web as W, engine as E


def teacher_frame():
    return pd.DataFrame({
        "lp_resting_ch1":[.8,.0,.1,.0],
        "lp_resting_ch2":[.1,.0,.8,.0],
        "lp_resting_ch3":[.0,.7,.0,.1],
        "lp_high_activity_ch1":[.2,.9,.0,.0],
        "lp_high_activity_ch2":[.0,.0,.2,.0],
        "lp_high_activity_ch3":[.9,.0,.0,.0],
        "lp_disconnection_ch1":[0.,0.,.95,.95],
        "lp_disconnection_ch2":[0.,0.,0.,.95],
        "lp_disconnection_ch3":[0.,0.,0.,.95],
        "lp_unknown_ch1":[0.,0.,0.,0.],
        "lp_unknown_ch2":[0.,0.,0.,0.],
        "lp_unknown_ch3":[0.,0.,0.,0.],
    })


def test_activity_targets_are_channel_specific_and_mask_off_unknown():
    y,w,confidence=A.activity_targets(teacher_frame())
    np.testing.assert_allclose(y[0],[.2,-1,1.],atol=1e-6)
    np.testing.assert_allclose(w[0],[1.,0.,.9],atol=1e-6)
    assert y[1,0]==1 and y[1,1]==-1
    assert y[2,0]==-1 and np.isclose(y[2,1],.2)
    assert np.all(w[3]==0) and np.all(y[3]==-1)
    assert np.all((y[y>=0]>=0)&(y[y>=0]<=1))
    assert np.all((confidence>=0)&(confidence<=1))


def test_sampling_is_time_based_and_bounded():
    t=np.arange(5000,dtype=np.float64)*4.4
    ix=A.sample_indices(t)
    assert len(ix)<=A.MAX_ROWS_PER_RECORDING
    assert np.all(np.diff(ix)>0)
    assert np.all(np.diff(t[ix])>=A.SAMPLE_BIN_MS*.8)
    np.testing.assert_array_equal(A.sample_indices([0,10,20,100,110]),[1,4])


def test_subject_folds_never_split_a_participant():
    rows=[dict(user=f"user-{u}",sha=f"{u}-{j}") for u in range(7) for j in range(u%3+1)]
    A.assign_subject_folds(rows)
    assert {r["fold"] for r in rows}==set(range(5))
    for user in {r["user"] for r in rows}:
        assert len({r["fold"] for r in rows if r["user"]==user})==1


def test_standard_feature_extraction_includes_relative_lean_lite():
    import tap_f1_features as F
    from train_regression import candidate_names
    rng=np.random.default_rng(23)
    data={"Timestamp":np.arange(320)*10}
    for c in (1,2,3):
        data[f"p_core->wl[CH{c}]"]=rng.uniform(100,3000,320)
        data[f"p_core->wl_head[CH{c}]"]=rng.uniform(50,800,320)
        data[f"p_core->wl_tail[CH{c}]"]=rng.uniform(50,800,320)
        for z in range(5):data[f"p_core->emg_psd[0][CH{c}][{z}]"]=rng.uniform(0,10000,320)
    df=pd.DataFrame(data)
    x,cols=A.features(df,"DATA_LONG_PRESS/CONNECTED/synthetic.csv.gz")
    assert x.shape[0]==len(df)
    assert x.dtype==np.float32 and np.isfinite(x).all()
    assert set(F.LITE_COLUMNS).issubset(cols)
    names=candidate_names(cols,include_lite=True)
    assert set(F.LITE_COLUMNS).issubset(names)
    assert any(n.startswith("p_core->diff(") for n in names)
    assert any(n.startswith("p_core->ratio(") for n in names)
    assert any("emg_psd" in n for n in names)
    assert any("wl[" in n for n in names)


def test_dataset_preserves_partial_targets_for_holdout_and_subject_folds(tmp_path):
    state=tmp_path/"lp_activity"
    run="20261215-090000-aaaaaaaaaaaa"
    folder=state/"labels"/run
    folder.mkdir(parents=True)
    cols=np.asarray(["p_core->wl[CH1]","p_core->cload_lite.rise10[CH1]"],dtype=str)
    records=[]
    for fold in range(5):
        sha=f"{fold+1:064x}"
        y=np.asarray([[.1,.2,.3],[.8,.2,-1.],[-1.,.5,.7],[.4,.5,.6]],np.float32)
        w=np.where(y>=0,.8,0).astype(np.float32)
        x=np.arange(8,dtype=np.float32).reshape(4,2)+fold
        np.savez_compressed(folder/(sha+".npz"),x=x,cols=cols,y=y,w=w,t=np.arange(4)*100)
        records.append(dict(sha=sha,path=f"user{fold}/rec.csv.gz",kind="SOFT_LONG_PRESS",
                            user=f"user{fold}",fold=fold,rows=4,samples=4))
    manifest=dict(version=A.LABEL_VERSION,pipeline=A.PIPELINE,run=run,recordings=records)
    X,Y,W,FOLD,REC,names=A.dataset(state,manifest)
    assert X.shape==(20,2) and Y.shape==(20,3) and W.shape==(20,3)
    assert set(FOLD)==set(range(5))
    assert np.any((Y<0)&(FOLD[:,None]==0))
    assert np.any((Y<0)&(FOLD[:,None]!=0))
    assert set(names)==set(cols.tolist())


def test_lp_activity_routes_and_auth(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    started=[]
    monkeypatch.setattr(WEB.LPActivityJobs,"start",
        lambda self,action,trials=None:started.append((action,trials)) or {"started":action})
    with TestClient(W.create_app(st,"secret")) as c:
        assert "MUSCLE ACTIVITY" in c.get("/muscle-activity").text
        assert c.get("/api/muscle-activity/status").status_code==401
        auth={"Authorization":"Bearer secret"}
        assert c.get("/api/muscle-activity/status",headers=auth).status_code==200
        assert c.post("/api/muscle-activity/label",headers=auth).status_code==200
        assert c.post("/api/muscle-activity/train",headers=auth,json={"trials":23}).status_code==200
        assert started==[("label",None),("train",23)]
        for value in (0,-1,100001,True,2.5):
            assert c.post("/api/muscle-activity/train",headers=auth,json={"trials":value}).status_code==422
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        assert "const OPEN_ACCESS = true;" in c.get("/muscle-activity").text
        assert c.get("/api/muscle-activity/status").status_code==200
