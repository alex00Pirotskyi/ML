import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from event_workstation import binary_f1 as BF
from event_workstation import engine as E, simple_web as W
from event_workstation import tap_score_v2 as V, tap_score_v2_web as WEB


def make_manifest(st, session_id, run="20261215-100000-aaaaaaaaaaaa"):
    folder=V.root(st)/"runs"/run
    (folder/"scores").mkdir(parents=True)
    rows=[]
    specs=((1,"TAP","TAP"),(2,"SWIPE","SWIPE"),(3,"FINGER","FINGER"),(4,"TAP","TAP"))
    for i,(fold,kind,source_kind) in enumerate(specs,1):
        sha=f"{i:064x}"
        row=dict(sha=sha,path=f"DATA_TAP/{source_kind}/rec{i}.csv",
                 fold=fold,kind=kind,source_kind=source_kind,subtype=kind.lower(),
                 quality="checked",rows=32 if fold in E.DEV else None,
                 score_available=fold in E.DEV,validation_original=fold==E.VALID)
        if fold in E.DEV:
            row["rows"]=32
            baseline=np.ones(32,np.int8) if kind in E.POS else np.zeros(32,np.int8)
            score=np.full(32,.6,np.float32)
            np.savez_compressed(folder/"scores"/(sha+".npz"),
                t=np.arange(32,dtype=np.float32)*4.4,
                timestamp=np.arange(32,dtype=np.int64)+1000,
                baseline=baseline,score=score,
                acc=np.zeros((3,32),np.float32),emg=np.zeros((3,32),np.float32))
        rows.append(row)
    data=dict(policy=V.POLICY,run=run,session_id=session_id,review_revision=0,
        recordings=rows,development_recordings=3,validation_recordings=1,score_recordings=3)
    E.atomic_json(folder/"manifest.json",data)
    E.atomic_json(V.root(st)/"latest.json",dict(policy=V.POLICY,run=run,session_id=session_id))
    return run,rows


def refresh_review_revision(st,sid,run):
    data=V.manifest(st,run)
    data["review_revision"]=V.review_revision(st,sid)
    E.atomic_json(V.root(st)/"runs"/run/"manifest.json",data)
    latest=V._latest(st)
    latest["review_revision"]=data["review_revision"]
    E.atomic_json(V.root(st)/"latest.json",latest)


def test_swipe_is_mixed_and_exact_human_intervals_only_override_selected_rows(tmp_path):
    st=E.State(tmp_path)
    sid=V.create_session(st,"Swipe review")["id"]
    run,rows=make_manifest(st,sid)
    assert "SWIPE" in E.POS and "SWIPE" not in E.NEG
    swipe=rows[1]

    # Confirm a real tap inside a SWIPE recording.
    V.save_review(st,sid,run,swipe["sha"],32,8,11,1,[8,11],"swipe-tap-0001")
    # Explicitly mark a different motion-only/no-contact interval negative.
    V.save_review(st,sid,run,swipe["sha"],32,20,24,0,None,"swipe-motion-01","MOTION_ONLY")
    # Also confirm one normal TAP and one ordinary negative interval.
    V.save_review(st,sid,run,rows[0]["sha"],32,4,6,1,[4,6],"normal-tap-001")
    V.save_review(st,sid,run,rows[0]["sha"],32,15,17,0,None,"normal-neg-001","OTHER")
    refresh_review_revision(st,sid,run)

    baseline=np.ones(32,np.int8)
    state,human,reviews=V.apply_reviews(st,sid,swipe["sha"],baseline)
    assert np.all(state[8:12]==1)
    assert np.all(state[20:25]==0)
    assert np.all(state[:8]==1) and np.all(state[12:20]==1) and np.all(state[25:]==1)
    assert human.sum()==9
    assert reviews[0]["reason"]=="TAP"
    assert reviews[1]["reason"]=="MOTION_ONLY"

    gate=V.training_gate(st,sid)
    assert gate["swipe_tap_decisions"]==1
    assert gate["swipe_motion_only_negatives"]==1
    assert gate["tap_decisions"]==2 and gate["not_tap_decisions"]==2

    # A later contradictory decision cannot silently overlap an existing one.
    with pytest.raises(ValueError,match="overlaps"):
        V.save_review(st,sid,run,swipe["sha"],32,9,10,0,None,"overlap-0001","MOTION_ONLY")

    # The same recording in another session has no inherited human labels.
    other=V.create_session(st,"Independent session")["id"]
    untouched,mask,_=V.apply_reviews(st,other,swipe["sha"],baseline)
    assert not mask.any() and np.all(untouched==1)


def test_score_generation_is_cross_fitted_and_never_opens_fold4(tmp_path,monkeypatch):
    st=E.State(tmp_path);st.set("scan_complete",True)
    sid=V.create_session(st,"Cross fit")["id"]
    rows=[]
    for fold,kind,source in ((1,"TAP","TAP"),(2,"SWIPE","SWIPE"),(3,"FINGER","FINGER"),(4,"TAP","TAP")):
        rows.append(dict(sha=f"{fold:064x}",path=f"DATA_TAP/{source}/rec{fold}.csv",
            fold=fold,kind=kind,source_kind=source,subtype=kind.lower(),quality="checked"))
    source=tmp_path/"recording.csv"
    df=pd.DataFrame({"Timestamp":np.arange(32,dtype=np.int64)*4,
        "p_core->emg_psd[0][CH1][0]":np.arange(32,dtype=np.float32)})
    df.to_csv(source,index=False)
    opened=[];prepared=[];trained=[]

    monkeypatch.setattr(V.M,"_records",lambda _st:rows)
    monkeypatch.setattr(V.E,"data_path",lambda rel:source)
    def read_df(path,sha):
        opened.append(sha)
        return df.copy(),sha
    monkeypatch.setattr(V.E,"read_df",read_df)
    monkeypatch.setattr(V.BF.B.F,"legacy_model_inputs",lambda:["p_core->emg_psd[0][CH1][0]"])
    monkeypatch.setattr(V.BF.B.F,"LITE_COLUMNS",[])
    monkeypatch.setattr(V.BF.B.F,"is_wl_derived",lambda name:False)
    monkeypatch.setattr(V.BF.B.F,"assert_no_wl",lambda names:None)

    def prepare(df,path,row,names,raw,cache):
        prepared.append(row["fold"])
        feature=tmp_path/(row["sha"]+".npz")
        x=np.arange(32,dtype=np.float32).reshape(-1,1)
        y=np.tile(np.array([0,.3,.8,1],np.float32),8)
        ids=np.where(y>0,np.arange(32)//4+1,0)
        np.savez(feature,t=np.arange(32,dtype=np.float64)*4,x=x,aug=x,context=x)
        return dict(row=row,feature=feature,seed=y,ids=ids,evidence=np.zeros(32),t=np.arange(32,dtype=np.float64)*4,
                    ts=np.arange(32,dtype=np.int64)*4)
    monkeypatch.setattr(V.CT,"prepare",prepare)

    def fit(items,threads,*,contextual=False):
        trained.append((contextual,sorted({it["row"]["fold"] for it in items})))
        assert any(np.any((it["seed"]>0)&(it["seed"]<1)) for it in items)
        return {"objective":"regression"},100
    monkeypatch.setattr(V.CT,"fit",fit)
    monkeypatch.setattr(V.CT,"predict",lambda model,x:np.full(len(x),.73,np.float32))
    monkeypatch.setattr(V,"_extract_signals",lambda frame:(
        np.zeros((3,32),np.float32),np.zeros((3,32),np.float32),
        np.arange(32,dtype=np.float64)*4,np.arange(32,dtype=np.int64)*4))

    report=V.generate(st,sid)
    assert prepared==[1,2,3]
    assert set(opened)=={r["sha"] for r in rows if r["fold"] in E.DEV}
    assert trained==[(ctx, folds) for folds in ([2,3],[1,3],[1,2]) for ctx in (False,True)]
    assert report["score_recordings"]==3 and report["validation_recordings"]==1
    assert report["score_target_policy"]==V.CT.POLICY
    assert all(r["objective"]=="regression" for r in report["score_models"])
    with np.load(V.root(st)/"runs"/report["run"]/"scores"/(rows[0]["sha"]+".npz")) as z:
        assert z["baseline"].dtype==np.float32
        assert np.any((z["baseline"]>0)&(z["baseline"]<1))
        assert "tap_id" in z.files
        assert "context" in z.files and "evidence" in z.files
    assert all(r["fold"]!=4 for r in report["score_models"])
    holdout=next(r for r in report["recordings"] if r["fold"]==4)
    assert "rows" not in holdout
    assert not (V.root(st)/"runs"/report["run"]/"scores"/(holdout["sha"]+".npz")).exists()
    assert V.manifest(st)["run"]==report["run"]


def test_training_gate_does_not_require_a_motion_only_interval_inside_swipe(tmp_path):
    st=E.State(tmp_path)
    sid=V.create_session(st,"Swipe taps only")["id"]
    run,rows=make_manifest(st,sid)
    swipe=rows[1]
    V.save_review(st,sid,run,swipe["sha"],32,8,11,1,[8,11],"swipe-contact-tap")
    V.save_review(st,sid,run,rows[0]["sha"],32,18,20,0,None,"ordinary-not-tap","OTHER")
    refresh_review_revision(st,sid,run)
    gate=V.training_gate(st,sid)
    assert gate["swipe_tap_decisions"]==1
    assert gate["swipe_motion_only_negatives"]==0
    assert gate["not_tap_decisions"]==1


def test_copy_labels_keeps_swipe_taps_and_motion_only_negatives_and_fold4_v10(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    sid=V.create_session(st,"Training snapshot")["id"]
    run="20261215-100000-bbbbbbbbbbbb"
    folder=V.root(st)/"runs"/run
    (folder/"scores").mkdir(parents=True)
    specs=((1,"TAP","TAP"),(2,"SWIPE","SWIPE"),(3,"FINGER","FINGER"),(4,"TAP","TAP"))
    rows=[];sources={};records=[]
    for i,(fold,kind,source_kind) in enumerate(specs,1):
        rel=f"DATA_TAP/{source_kind}/rec{i}.csv"
        src=tmp_path/(f"source-{i}.csv")
        frame=pd.DataFrame({"Timestamp":np.arange(32,dtype=np.int64)*4,
                            "class_id":1,"PointerState":0,
                            "recording_fixture_id":np.full(32,i,dtype=np.int16)})
        frame.to_csv(src,index=False)
        sha=hashlib.sha256(src.read_bytes()).hexdigest()
        sources[rel]=src
        row=dict(sha=sha,path=rel,fold=fold,kind=kind,source_kind=source_kind,
                 subtype=kind.lower(),quality="checked")
        if fold in E.DEV:
            row["rows"]=32
            baseline=np.ones(32,np.int8) if kind in E.POS else np.zeros(32,np.int8)
            np.savez_compressed(folder/"scores"/(sha+".npz"),baseline=baseline)
        rows.append(row)
        records.append((SimpleNamespace(category=source_kind,rel=rel),row))
    data=dict(policy=V.POLICY,run=run,session_id=sid,review_revision=0,
              recordings=rows,development_recordings=3,validation_recordings=1,
              score_recordings=3)
    E.atomic_json(folder/"manifest.json",data)
    E.atomic_json(V.root(st)/"latest.json",dict(policy=V.POLICY,run=run,session_id=sid))
    swipe=rows[1]
    V.save_review(st,sid,run,swipe["sha"],32,8,11,1,[8,11],"copy-swipe-tap")
    V.save_review(st,sid,run,swipe["sha"],32,20,24,0,None,"copy-swipe-motion","MOTION_ONLY")
    refresh_review_revision(st,sid,run)
    saved_reviews=V._all_reviews(st,sid)
    assert [(r["decision"],r["reason"]) for r in saved_reviews]==[(1,"TAP"),(0,"MOTION_ONLY")]
    assert next(r for r in rows if r["kind"]=="SWIPE")["sha"]==saved_reviews[0]["sha"]

    monkeypatch.setattr(V.E,"data_path",lambda rel:sources[rel])
    monkeypatch.setattr(V.E,"raw",lambda path:path.read_bytes())
    monkeypatch.setattr(V.E,"read_df",lambda path,sha:(pd.read_csv(path),sha))
    monkeypatch.setattr(V.BF.B,"_rel",lambda rec:rec.rel)
    def labels(df,kind,name,preset,src):
        assert preset=="v10" and kind=="TAP"
        return np.zeros(len(df),np.int8),{"status":"v10-validation"}
    monkeypatch.setattr(V.BF.B,"labels",labels)

    label_dir=tmp_path/"labels"
    snapshot,summaries=V.copy_labels(st,records,label_dir,sid)
    path=label_dir/"SWIPE"/"rec2.csv.npy"
    y=np.load(path)
    assert np.all(y[8:12]==1) and np.all(y[20:25]==0)
    assert np.all(y[:8]==1) and np.all(y[12:20]==1) and np.all(y[25:]==1)
    assert np.load(path.with_suffix(".zone.npy")).sum()==9
    assert summaries[-1]["validation_original"] is True
    assert np.all(np.load(label_dir/"TAP"/"rec4.csv.npy")==0)
    assert snapshot["swipe_tap_decisions"]==1
    assert snapshot["swipe_motion_only_negatives"]==1


def test_review_api_auth_and_training_gate(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    started=[]
    monkeypatch.setattr(W.Jobs,"start",
        lambda self,action,settings=None:started.append((action,settings)) or {"started":action})
    monkeypatch.setattr(W.Jobs,"status",lambda self:{"status":"idle"})
    with TestClient(W.create_app(st,"secret")) as c:
        assert "Only TAP and SWIPE recordings enter review" in c.get("/tap-score-v2").text
        assert c.get("/api/tap-score-v2/status").status_code==401
        auth={"Authorization":"Bearer secret"}
        assert c.get("/api/tap-score-v2/status",headers=auth).status_code==200
        created=c.post("/api/tap-score-v2/sessions",headers=auth,json={"name":"API review"})
        assert created.status_code==200,created.text
        sid=created.json()["id"]
        started_score=c.post("/api/tap-score-v2/generate",headers=auth,json={"session_id":sid})
        assert started_score.status_code==200,started_score.text
        assert started==[("tap_score_v2",{"session_id":sid})]
        # No final training is allowed before the SWIPE TAP and motion-only
        # negative have both been explicitly reviewed.
        train=c.post("/api/tap-score-v2/train",headers=auth,json={"session_id":sid,"trials_per_family":50})
        assert train.status_code==409
        for value in (0,-1,100001,True,2.5):
            bad=c.post("/api/tap-score-v2/train",headers=auth,json={"session_id":sid,"trials_per_family":value})
            assert bad.status_code==422
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        assert "const OPEN_ACCESS = true;" in c.get("/tap-score-v2").text
        assert c.get("/api/tap-score-v2/status").status_code==200


def test_taponmotion_uses_strict_swipe_training_weights(tmp_path,monkeypatch):
    import build_tap_f1_dataset as B
    import tap_f1_features as F
    src=tmp_path/"DATA_TAP"/"TAP"/"user_TapOnMotion.csv"
    src.parent.mkdir(parents=True)
    pd.DataFrame({"Timestamp":np.arange(8),"class_id":1,"PointerState":0}).to_csv(src,index=False)
    labels=tmp_path/"labels.npy";np.save(labels,np.array([0,1]*4,np.int8))
    seen=[]
    monkeypatch.setattr(B,"_source",lambda rel:src)
    monkeypatch.setattr(B,"MIN_ROWS",1)
    monkeypatch.setattr(B,"thin_tap_rows",lambda y,folder,share:seen.append(("thin",folder)) or y.copy())
    monkeypatch.setattr(B,"row_weights",lambda y,t,folder,name,*wts:seen.append(("weight",folder)) or np.ones(len(y)))
    monkeypatch.setattr(B,"base_fields",lambda df,rel,lite,aug=False,placement=None:(np.zeros((len(df),1),np.float32),["feature"]))
    class Maker:
        float_columns={0}
        def __init__(self,cols,names):pass
        def __call__(self,x):return x
    monkeypatch.setattr(F,"FeatureMaker",Maker)
    out=tmp_path/"out.csv"
    result=B.write_one(("DATA_TAP/TAP/user_TapOnMotion.csv",str(labels),str(out),["feature"],.5,False,(1,1,"all",1,1)))
    assert result["status"]=="written",result
    assert seen==[("thin","SWIPE"),("weight","SWIPE")]


def test_locked_negative_categories_cannot_be_reviewed_as_taps(tmp_path):
    st=E.State(tmp_path)
    sid=V.create_session(st,"Locked negatives")[ "id" ]
    run,rows=make_manifest(st,sid)
    # The API/storage layer accepts only development TAP and SWIPE sources.
    finger=dict(rows[2],kind="FINGER")
    data=V.manifest(st,run)
    data["recordings"][2]["kind"]="FINGER"
    E.atomic_json(V.root(st)/"runs"/run/"manifest.json",data)
    with pytest.raises(ValueError,match="Only development TAP/SWIPE"):
        V.save_review(st,sid,run,finger["sha"],32,2,5,1,[2,5],"locked-negative-tap")


def test_rfe_sampling_keeps_human_reviewed_rows_and_human_taps(tmp_path,monkeypatch):
    import build_tap_f1_dataset as B
    import tap_f1_features as F

    src=tmp_path/"DATA_TAP"/"SWIPE"/"reviewed_swipe.csv"
    src.parent.mkdir(parents=True)
    frame=pd.DataFrame({
        "Timestamp":np.arange(16,dtype=np.int64)*4,
        "class_id":np.zeros(16,dtype=np.int8),
    })
    frame.to_csv(src,index=False)
    labels=np.array([1,0]*8,dtype=np.int8)
    labels[3]=1  # human-confirmed contact despite class_id=0
    label_path=tmp_path/"labels.npy"
    np.save(label_path,labels)
    zone=np.zeros(16,dtype=bool)
    zone[3]=True
    zone_path=tmp_path/"labels.zone.npy"
    np.save(zone_path,zone)

    monkeypatch.setattr(B,"_source",lambda rel:src)
    monkeypatch.setattr(B,"base_fields",lambda df,rel,lite,aug=False,placement=None:
                        (np.arange(len(df),dtype=np.float32).reshape(-1,1),["feature"]))
    monkeypatch.setattr(F,"is_wl",lambda name:False)

    x,y,fold,names=B.sample_one((
        "DATA_TAP/SWIPE/reviewed_swipe.csv",str(label_path),2,2,.5,False,0,False,str(zone_path)
    ))
    assert 3.0 in x[:,0]  # row 3 survives ordinary even-row thinning / RFE stride
    assert y[np.flatnonzero(x[:,0]==3.0)[0]]==1  # class_id=0 cannot erase human-confirmed TAP
    assert set(np.unique(y))=={0,1}
    assert np.all(fold==2)
