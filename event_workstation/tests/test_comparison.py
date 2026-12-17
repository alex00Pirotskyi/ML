import numpy as np
import pandas as pd
import pytest
from joblib import dump
from sklearn.tree import DecisionTreeClassifier
from fastapi.testclient import TestClient
from event_workstation import comparison as C, engine as E, selflearn as M, simple_web as W


def test_threshold_curves_count_once_and_split_at_recording_gaps():
    t=np.array([0,4.4,8.8,13.2,17.6,22.,31.,35.4,39.8,44.2,48.6])
    p=np.array([.85,.9,.99,.84,.9,.9,.95,.9,np.nan,.95,.1])
    np.testing.assert_array_equal(C.run_lengths(t,p),[3,2,2,1])
    assert np.count_nonzero(C.run_lengths(t,p)>=2)==3
    assert np.count_nonzero(C.run_lengths(t,p)>=3)==1
    assert not len(C.run_lengths(t,np.zeros(len(t))))
    np.testing.assert_array_equal(C.run_lengths([0,0,4.4],[.9,.9,.9]),[1,2])
    np.testing.assert_array_equal(C.run_lengths([0,4.4],np.full(2,.85,np.float32)),[2])
    with pytest.raises(ValueError):C.run_lengths(t,p[:-1])


def test_trainer_mask_matches_original_builder():
    y=np.zeros(60,np.int8);y[2:7]=1;y[10]=-1
    finite=np.ones(len(y),bool);finite[4]=False
    actual=C.trainer_rows(y,"TAP",finite)
    expected=(C.BF.B.thin_tap_rows(y,"TAP",.5)>=0)&finite
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(C.trainer_rows(y,"FINGER",finite),(y>=0)&finite)
    assert not C.trainer_rows(np.zeros(30,np.int8),"SWIPE").any()


def fixture(tmp_path,monkeypatch):
    st=E.State(tmp_path/"state")
    run="20261213-082848-1797146928548208185"
    folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    rows=[];truth=[];pred=[]
    name="p_core->acc_psd[0][X][1]"
    for kind in ("TAP","FINGER"):
        t=np.arange(60,dtype=np.int64)*4
        y=np.zeros(60,np.int8)
        if kind=="TAP":y[12:17]=1;y[30:35]=1
        p0=y*.9
        p1=p0.copy()
        p1[40:45]=.95
        src=tmp_path/"DATA_TAP"/kind/(kind+".csv");src.parent.mkdir(parents=True)
        cls=1 if kind=="TAP" else 3
        df=pd.DataFrame({"Timestamp":t,"class_id":cls,"PointerState":y,name:y*100})
        df.to_csv(src,index=False)
        sha=E.digest(src.read_bytes())
        row=dict(sha=sha,path=str(src.relative_to(tmp_path)),kind=kind,
                 subtype="normal" if kind=="TAP" else "finger",fold=4,rows=len(y),validation_original=True)
        rows.append(row)
        np.savez(folder/"labels"/(sha+".npz"),original=y,ml_prob_initial=p0,
                 ml_prob=p1,t=t.astype(float),timestamp=t)
        keep=C.trainer_rows(y,kind)
        truth.extend(y[keep]);pred.extend(y[keep])
    # A reserved/development prediction must never be opened by comparison.
    rows.append(dict(sha="a"*64,path="DATA_TAP/TAP/dev.csv",kind="TAP",fold=1,rows=60))
    E.atomic_json(folder/"manifest.json",rows)
    E.atomic_json(st.path/"selflearn"/"latest.json",dict(run=run,policy=M.POLICY))
    monkeypatch.setattr(E,"data_path",lambda rel:tmp_path/rel)
    return st,run,folder,name,np.asarray(truth),np.asarray(pred)


def test_saved_reference_comparison_and_final_native_metrics(tmp_path,monkeypatch):
    st,run,folder,name,truth,pred=fixture(tmp_path,monkeypatch)
    r=C.build(st,run)
    assert r["recordings"]==2 and r["final_run"] is None
    assert r["models"]["original"]["trainer"]["n"]==90
    assert r["models"]["original"]["full"]["n"]==120
    assert r["models"]["cleaned"]["groups"]["finger"]["length_histogram"]=={"5":1}
    assert r["models"]["cleaned"]["groups"]["normal"]["curves"]==3
    assert r["models"]["original"]["groups"]["normal"]["reference_curves"]==2
    assert (folder/f"comparison-v{C.VERSION}.json").is_file()
    assert r["models"]["cleaned"]["extra_samples"]==dict(
        overhang=0,detached_near=5,detached_far=0,locked_negative=5)
    assert C.build(st,run)==r

    stamp="20261213-110000-1"
    out=st.path/"students"/stamp;out.mkdir(parents=True)
    model=DecisionTreeClassifier(random_state=42).fit([[0],[100]],[0,1])
    dump(dict(model=model,indices=[0],preprocessor=None),out/"model.joblib")
    E.atomic_json(out/"feature_schema.json",{"feature_names":[name]})
    native=C.BF.T.get_debug_metrics_at_threshold(truth,pred,np.ones(len(truth),int),.85)
    E.atomic_json(out/"report.json",dict(pipeline=M.POLICY,selflearn_run=run,wl_free=True,
        winner=dict(cv_f1=.91,f1=1.,model="test",bytes=100,
                    training_info=dict(test_metrics_by_threshold=[native],train_metrics_by_threshold=[native],
                                       roadmap_cv_validation_folds=[1,2,3],roadmap_test_fold=4))))
    E.atomic_json(out/"training_status.json",{"stage":"complete"})
    result=C.build(st,run,stamp)
    assert result["final_run"]==stamp
    assert result["native_holdout_matches"] is True
    assert result["optuna"]["cv_f1"]==.91
    assert result["models"]["optimized"]["full"]["f1"]==1.
    assert result["models"]["optimized"]["groups"]["finger"]["curves"]==0
    assert C.build(st,run,stamp)==result
    st.set("latest_student",stamp)
    with TestClient(W.create_app(st,"secret")) as client:
        assert client.get("/api/comparison/"+run).status_code==401
        response=client.get("/api/comparison/"+run,headers={"Authorization":"Bearer secret"})
        assert response.status_code==200,response.text
        assert response.json()==result
        assert client.get("/api/comparison/invalid",headers={"Authorization":"Bearer secret"}).status_code==409


def test_common_scored_rows_and_contact_buckets(tmp_path,monkeypatch):
    st,run,folder,name,truth,pred=fixture(tmp_path,monkeypatch)
    for path in (folder/"labels").glob("*.npz"):
        with np.load(path,allow_pickle=False) as z:
            data=dict(z)
        if not data["original"].any():continue
        # Only the baseline lacks this score. Neither model may count it.
        data["ml_prob_initial"][40]=np.nan
        data["ml_prob"][17:19]=.9
        data["ml_prob"][55]=.99
        np.savez(path,**data)
    # Older cache entries have no sample breakdown.
    E.atomic_json(folder/"comparison-v1.json",dict(version=1,run=run))
    r=C.build(st,run)
    for scores in r["models"].values():
        assert scores["full"]["n"]==119 and scores["trainer"]["n"]==89
        assert sum(scores["extra_samples"].values())==scores["full"]["fp"]
    assert r["models"]["cleaned"]["extra_samples"]==dict(
        overhang=2,detached_near=4,detached_far=1,locked_negative=5)
