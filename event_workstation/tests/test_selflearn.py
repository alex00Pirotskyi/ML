import numpy as np
from event_workstation import selflearn as M

def test_disagreement_and_locked_negatives():
    y=np.array([0,0,0,1,1,1],np.int8)
    p=np.array([0,.5,.51,0,.05,.06])
    assert M.disagreement(y,p).tolist()==[False,False,True,True,True,False]
    assert not M.disagreement(y,p,locked=True).any()

def test_resolve_recover_remove_and_leave_ambiguous():
    y=np.zeros(40,np.int8);y[12:17]=1;y[22:26]=1
    a=np.zeros(40);b=np.zeros(40)
    a[2:7]=b[2:7]=.97
    a[22:26]=b[22:26]=.01
    a[12:17]=b[12:17]=.95;a[12]=b[12]=.01
    a[32:35]=.8;b[32:35]=.98
    ever=M.disagreement(y,a)|M.disagreement(y,b)
    final,certainty=M.resolve(y,a,b,ever)
    assert np.all(final[2:7]==1) and np.all(final[22:26]==0)
    assert final[12]==-1 and np.all(final[13:17]==1)
    assert np.all(final[32:35]==-1) and certainty[32]==0
    assert np.allclose(certainty[2:7],.97)
    locked,cert=M.resolve(y,a,b,ever,locked=True)
    assert not locked.any() and np.all(cert==1)

def test_broad_activation_not_promoted():
    y=np.zeros(20,np.int8);p=np.full(20,.98)
    state,cert=M.resolve(y,p,p,M.disagreement(y,p))
    assert np.all(state==-1) and not cert.any()

def test_clean_pair_does_not_train_on_peer_predictions(monkeypatch):
    a=dict(y=np.array([0,1,0]),nominal=np.zeros((3,2)),locked=np.array([False,False,True]))
    b=dict(y=np.array([0,1,0]),nominal=np.ones((3,2)),locked=np.array([False,False,True]))
    masks=[np.ones(3,bool),np.ones(3,bool)]
    called=[]
    def fit(p,m):
        called.append(p[0]);return p[0],100
    monkeypatch.setattr(M,"fit",fit)
    monkeypatch.setattr(M,"predict",lambda model,x:np.array([.99,.01,.99]))
    out=M.clean_pair([a,b],masks)
    assert called[0] is a and called[1] is b
    assert out[0].tolist()==out[1].tolist()==[False,False,True]
    assert a["y"].tolist()==[0,1,0] and b["y"].tolist()==[0,1,0]


def test_prepare_reuses_relative_cache_and_preserves_timestamp(tmp_path,monkeypatch):
    import pandas as pd
    from event_workstation import engine as E
    st=E.State(tmp_path)
    sha="a"*64
    row=dict(sha=sha,path="DATA_TAP/TAP/example.csv",fold=1,kind="TAP",subtype="soft")
    ts=np.array([123456,123460,123465],np.int64)
    df=pd.DataFrame({"Timestamp":ts})
    monkeypatch.setattr(M.E,"data_path",lambda path:tmp_path/"example.csv")
    monkeypatch.setattr(M.E,"read_df",lambda path,sha:(df,sha))
    monkeypatch.setattr(M.BF.B,"labels",lambda *a:(np.array([0,1,0],np.int8),{}))
    monkeypatch.setattr(M.BF,"feature_matrix",lambda *a:np.zeros((3,2),np.float32))
    monkeypatch.setattr(M.BF.B.AUG,"draw",lambda *a:None)
    cache=tmp_path/"cache";cache.mkdir()
    a=M.prepare(st,row,["a","b"],cache)
    assert np.array_equal(a["t"],[0,4,9]) and np.array_equal(a["ts"],ts)
    monkeypatch.setattr(M.BF,"feature_matrix",lambda *a:(_ for _ in ()).throw(AssertionError("cache not reused")))
    b=M.prepare(st,row,["a","b"],cache)
    assert a["feature"]==b["feature"]
    folder=tmp_path/"export";folder.mkdir();(folder/"labels").mkdir()
    M.save_labels(folder,b,b["y"],np.ones(3),np.ones(3),np.ones(3),np.zeros(3,bool))
    with np.load(folder/"labels"/(sha+".npz")) as z:
        assert np.array_equal(z["timestamp"],ts)
        assert np.array_equal(z["t"],[0,4,9])

def test_complete_nested_selflearn_and_untouched_validation(tmp_path,monkeypatch):
    from event_workstation import engine as E
    st=E.State(tmp_path)
    rows=[]
    for fold in (1,2,3,4):
        for kind in ("TAP","FINGER"):
            sha=f"{fold*10+(kind=='TAP'):064x}"
            rows.append(dict(sha=sha,path=f"DATA_TAP/{kind}/{sha}.csv",fold=fold,kind=kind,subtype="soft" if kind=="TAP" else "finger"))
    seen=[]
    def prepare(st,row,names,cache):
        seen.append(row["fold"])
        t=np.arange(600)*4.4
        y=np.zeros(600,np.int8)
        if row["kind"]=="TAP":
            for k in range(100,550,30):y[k:k+6]=1
        rng=np.random.default_rng(int(row["sha"],16))
        x=np.column_stack((y*10+rng.normal(0,.1,len(y)),rng.normal(0,1,len(y)))).astype(np.float32)
        path=cache/(row["sha"]+".npz")
        np.savez(path,t=t,x=x,aug=x)
        return dict(row=row,feature=path,y=y,t=t,ts=t.astype(np.int64)+123456)
    monkeypatch.setattr(M,"_records",lambda st:rows)
    monkeypatch.setattr(M,"prepare",prepare)
    monkeypatch.setattr(M.BF.B.F,"legacy_model_inputs",lambda:["x","y"])
    monkeypatch.setattr(M.R,"snapshot",lambda st:(1,0,0,0,[],{}))
    monkeypatch.setattr(M.S,"threads",lambda:1)
    report=M.run(st,rounds=2)
    assert seen[:6]==[1,1,2,2,3,3] and seen[6:]==[4,4]
    assert report["files"]==8 and len(report["folds"])==6
    assert report["totals"]["rows"]==3600
    assert report["validation"]["selflearn"]["rows"]["n"]==1200
    assert M.status(st)["progress"]["stage"]=="complete"
    from pathlib import Path
    for row in rows:
        with np.load(Path(report["folder"])/"labels"/(row["sha"]+".npz")) as z:
            if row["fold"]==4:assert np.array_equal(z["state"],z["original"])
            if row["kind"]=="FINGER":assert np.all(z["state"]==0)
