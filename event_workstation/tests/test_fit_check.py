import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from event_workstation import fit_check as F, simple_web as W, engine as E


def source_df(n=300, seed=1):
    rng=np.random.default_rng(seed)
    data={"Timestamp":np.arange(n)*10}
    for c in (1,2,3):
        data["p_core->wl[CH%d]"%c]=rng.uniform(100,3000,n)
        data["p_core->wl_head[CH%d]"%c]=rng.uniform(50,800,n)
        data["p_core->wl_tail[CH%d]"%c]=rng.uniform(50,800,n)
        for z in range(5):
            data["p_core->emg_psd[0][CH%d][%d]"%(c,z)]=rng.uniform(0,10000,n)
    return pd.DataFrame(data)


def test_per_channel_regression_targets():
    state=np.array([[0,2,-1],[1,0,2],[2,0,0]])
    score=np.array([[.03,.91,.5],[.02,.1,.8],[.1,.05,.15]])
    wl=np.array([[3,4,3],[3,3,4],[2.0,3,3]])
    y,w=F.regression_targets(state,score,wl,"LOOSE")
    np.testing.assert_allclose(y[0],[.97,.09,-1],atol=1e-6)
    assert y[1,0]==-1 and w[1,0]==0 and y[2,0]==0
    yc,_=F.regression_targets(state,score,wl,"CONNECTED")
    yt,_=F.regression_targets(state,score,wl,"TABLE")
    assert yc[0,1]==-1 and yt[0,0]==-1


def test_features_match_standard_extraction():
    import tap_f1_features as S
    from train_regression import candidate_names
    df=source_df()
    x,cols=F.features(df)
    assert x.shape==(300,len(cols)) and x.dtype==np.float32
    assert "p_core->wl[CH1]" in cols
    names=candidate_names(cols)
    assert "p_core->wl[CH1]" in names
    assert "p_core->ratio(p_core->wl_head[CH1], p_core->wl_tail[CH1])" in names
    assert any("emg_psd" in n and "diff(" in n for n in names)
    z=S.FeatureMaker(cols,names[:10])(x)
    assert z.shape==(300,10)
    bad=df.copy();bad.iloc[0,1]=np.nan
    with pytest.raises(ValueError):F.features(bad)


def test_recording_fold_assignment():
    rows=[dict(kind=k,sha=str(i).zfill(64)) for k in F.KINDS for i in range(17)]
    F.assign_folds(rows)
    assert all({r["fold"] for r in rows if r["kind"]==k}==set(range(5)) for k in F.KINDS)
    expected={(r["kind"],r["sha"]):r["fold"] for r in rows}
    F.assign_folds(list(reversed(rows)))
    assert expected=={(r["kind"],r["sha"]):r["fold"] for r in rows}


def test_auto_label_dedup_and_training(tmp_path,monkeypatch):
    data=tmp_path/"data";state=tmp_path/"state"
    class FakeTeacher:
        LW_DEAD=2.2
        @staticmethod
        def channel_features(df):
            x=df[[f"p_core->wl[CH{c}]" for c in (1,2,3)]].to_numpy();t=df.Timestamp.to_numpy(float)
            return {"lw":np.log10(x+1)},t,t
        @staticmethod
        def channel_labels(f,cm,name):
            lw=f["lw"]
            off=lw<2.65
            # The synthetic test uses mixed contact for every recording.
            return np.where(off,2,0),np.where(off,.92,.05),1
    monkeypatch.setattr(F,"teacher_for_fit",lambda:(FakeTeacher(),None))
    for i in range(12):
        folder=data/"LOOSE";folder.mkdir(parents=True,exist_ok=True)
        df=source_df(600,seed=i)
        df.to_csv(folder/("%02d.csv"%i),index=False)
    (data/"LOOSE"/"duplicate.csv").write_bytes((data/"LOOSE"/"00.csv").read_bytes())
    labels=F.auto_label(state,data)
    assert labels["source_files"]==13 and len(labels["recordings"])==12 and len(labels["duplicates"])==1
    x,y,w,fold,rec,cols=F.dataset(state,labels)
    for r in set(rec):
        assert len(set(fold[rec==r]))==1
    assert y.shape[1]==3 and (y>=0).all() and (y<=1).all() and (w>0).all()
    result=F.train(state,trials=3)
    assert 0<result["model_bytes"]<=F.MAX_BYTES
    assert result["heldout_recordings"]>0 and result["development_recordings"]>0
    assert result["c_parity"]["status"] in ("passed","not_run")
    header=(state/"models"/result["run"]/"FIT_3CH.h").read_text()
    assert "FIT_3CH_FORCE_INLINE void fit_3ch_predict_probabilities(" in header
    assert "FIT_3CH_STATIC_MODEL_BYTES" in header
    assert result["export"]["total_static_data_bytes"]==result["model_bytes"]
    assert result["n_candidates"]>12
    for name in ("model.pkl","model_info.json","feature_schema.json","rfe_report.json"):
        assert (state/"models"/result["run"]/name).is_file()


def test_fit_routes_and_auth(tmp_path,monkeypatch):
    from event_workstation.fit_web import FitJobs
    st=E.State(tmp_path)
    started=[]
    monkeypatch.setattr(FitJobs,"start",lambda self,action:started.append(action) or {"started":action})
    with TestClient(W.create_app(st,"secret")) as c:
        assert 'href="/fit-check"' in c.get("/").text
        assert "FIT CHECK training" in c.get("/fit-check").text
        assert c.get("/api/fit-check/status").status_code==401
        auth={"Authorization":"Bearer secret"}
        assert c.get("/api/fit-check/status",headers=auth).json()["labels"] is None
        assert c.post("/api/fit-check/label",headers=auth).status_code==200
        assert started==["label"]
        assert c.get("/api/fit-check/models/20260101-000000-aaaaaaaaaaaa/FIT_3CH.h",headers=auth).status_code==404
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        assert "const OPEN_ACCESS = true;" in c.get("/fit-check").text
        assert c.get("/api/fit-check/status").status_code==200


def test_download_rejects_legacy_and_stale_headers(tmp_path):
    st=E.State(tmp_path)
    root=st.path/"fit_check"
    run="20261208-120000-aaaaaaaaaaaa"
    label_run="20261208-115000-bbbbbbbbbbbb"
    path=root/"models"/run
    path.mkdir(parents=True)
    legacy=dict(run=run,label_run=label_run,model_bytes=1581)
    F.atomic_json(root/"latest_labels.json",dict(run=label_run,version=F.LABEL_VERSION,recordings=[]))
    F.atomic_json(root/"latest_model.json",legacy)
    F.atomic_json(path/"report.json",legacy)
    header=path/"FIT_3CH.h"
    header.write_text("/* Auto-generated FIT CHECK silver-label regression. Include after t_core. */")
    old_url=f"/api/fit-check/models/{run}/FIT_3CH.h"
    new_url=f"/api/fit-check/export-plus/{run}/FIT_3CH.h"
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        status=c.get("/api/fit-check/status").json()
        assert status["pipeline"]=="export_plus-v2" and status["model"] is None
        assert status["notice"]
        assert c.get(old_url).status_code==404
        assert c.get(new_url).status_code==404

        valid=dict(run=run,label_run=label_run,label_version=F.LABEL_VERSION,model_bytes=2048,
                   export=dict(task="MULTI_OUTPUT_REGRESSOR",output_count=3,total_static_data_bytes=2048))
        F.atomic_json(root/"latest_model.json",valid)
        F.atomic_json(path/"report.json",valid)
        for name in ("model.pkl","model_info.json","feature_schema.json","rfe_report.json"):
            (path/name).write_text("test")
        # Valid metadata alone must not allow a legacy header to be served.
        assert c.get(new_url).status_code==404
        header.write_text("\n".join([
            "/* Task: MULTI_OUTPUT_REGRESSOR */",
            "#define FIT_3CH_STATIC_MODEL_BYTES 2048u",
            "#define FIT_3CH_NUM_OUTPUTS 3u",
            "int fit_3ch_predict_probabilities_array(",
            "FIT_3CH_FORCE_INLINE void fit_3ch_predict_probabilities(",
        ]))
        response=c.get(new_url)
        assert response.status_code==200
        assert response.headers["x-fit-check-pipeline"]=="export_plus-v2"
        assert c.get("/api/fit-check/status").json()["model"]["run"]==run
        # The preceding label run is no longer downloadable after re-labeling.
        F.atomic_json(root/"latest_labels.json",dict(run="new",version=F.LABEL_VERSION,recordings=[]))
        assert c.get(old_url).status_code==404
        assert c.get(new_url).status_code==404
