import csv
import gzip
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from event_workstation import v11 as V, engine as E, simple_web as W
import tap_f1_augment as AUG


def test_recording_policy_and_physical_copy(tmp_path):
    assert V.group("TAP","Alex_TaponMotion.csv.gz")==("SWIPE","strict")
    assert V.group("TAP","Alex_Slow_Pinch.csv.gz")==("TAP","strict")
    assert V.group("ARM","Alex_TaponArm.csv.gz")==("ARM","negative")
    assert V.group("TAP","Alex_SoftTap.csv.gz")==("TAP","sensitive")
    assert V.group("FINGER","Alex_Fist.csv.gz")==("FINGER","negative")
    assert V.group("OBJECT","Alex_Mouse.csv.gz")==("OBJECT","negative")
    src=b"Timestamp,PointerState,p_core->wl[CH1],p_core->wl_head[CH1],p_core->wl_tail[CH1],p_core->cload_lite.xm[CH1],p_core->rms[CH1]\n12,1,345,234,123,4,0067\n13,0,22,11,5,8,1.25\n"
    p=tmp_path/"copy.csv.gz"
    n,cols=V.duplicate(src,p)
    assert n==2 and cols==["Timestamp","PointerState","p_core->rms[CH1]"]
    with gzip.open(p,"rt") as f:rows=list(csv.reader(f))
    assert rows==[cols,["12","1","0067"],["13","0","1.25"]]
    with pytest.raises(ValueError):V.assert_names(["p_core->ratio(p_core->wl[CH1], p_core->wl[CH2])"])
    with pytest.raises(ValueError):V.assert_names(["p_core->cload_lite.rise10[CH2]"])


def test_standard_augmentation_without_wl_matches_original_psd():
    cols=[f"{s}[CH{c}][{z}]" for s in AUG.SLOTS for c in (1,2,3) for z in range(5)]
    wl=[f"p_core->{k}[CH{c}]" for c in (1,2,3) for k in AUG.WL_KINDS]
    x=np.random.default_rng(4).integers(10,10000,(25,len(cols)+len(wl))).astype(np.float32)
    d=AUG.draw("tap")
    a=AUG.apply(x,cols+wl,d);b=AUG.apply(x[:,:len(cols)],cols,d)
    np.testing.assert_array_equal(a[:,:len(cols)],b)
    with pytest.raises(KeyError):AUG.apply(x[:,:len(cols)+1],cols+wl[:1],d)


def test_one_score_policy_and_bounded_correction():
    p=np.array([.1,.6,.81,.99,.3],np.float32)
    support=np.array([True,True,True,False,True])
    np.testing.assert_array_equal(V.score_policy(p,support,"negative"),np.zeros(5))
    np.testing.assert_array_equal(V.score_policy(p,support,"sensitive")>.5,[0,1,1,1,0])
    np.testing.assert_array_equal(V.score_policy(p,support,"strict")>.5,[0,0,1,0,0])
    score=np.zeros(21,np.float32);acc=np.zeros(21);acc[9:14]=[1,3,5,3,1]
    a,b=V.proposal(score,acc,0,20,11)
    assert 0<a<=11<=b<20
    h=np.full(21,-2,np.int8);h[a:b+1]=1
    s,y=V.effective(score,h)
    assert (s>.5).sum()==b-a+1
    assert y[0]==0 and y[-1]==0


def test_nested_score_stack(tmp_path,monkeypatch):
    monkeypatch.setattr(V.S,"threads",lambda:1)
    rng=np.random.default_rng(42)
    parts=[]
    for f in (1,2):
        x=rng.normal(size=(200,4)).astype(np.float32)
        y=(x[:,0]+x[:,1]>.2).astype(np.int8)
        parts.append(dict(x=x,nom=x,y=y,w=np.ones(len(y),np.float32),
                          locked=np.zeros(len(y),bool),reviewed=np.zeros(len(y),bool),
                          context=x[:,:2],rec=np.arange(len(y))//20+f*100))
    a,b,m,cal,info=V.stack(parts)
    x=parts[0]["nom"];ctx=parts[0]["context"]
    p=V.calibrated(V.predict(m,np.column_stack([V.predict(a,x),V.predict(b,x),ctx])),cal)
    assert p.shape==(200,) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    assert info["status"]=="insufficient_review_evidence"


def test_red_green_review_persistence_and_undo(tmp_path):
    st=E.State(tmp_path);V.init(st)
    run="20261210-070000-aaaaaaaaaaaa";sha="b"*64
    folder=V.root(st)/"runs"/run/"labels";folder.mkdir(parents=True)
    score=np.zeros(21,np.float32);acc=np.zeros(21,np.float32);acc[9:14]=[1,3,5,3,1]
    row=dict(sha=sha,path="DATA_TAP/TAP/a.csv.gz",group="TAP",kind="TAP",policy="sensitive",
             subtype="normal",fold=1,rows=21,positive=0,reviewed=0)
    np.savez(folder/(sha+".npz"),automatic_score=score,tap_score=score,human=np.full(21,-2,np.int8),
             v10=np.zeros(21,np.int8),acc=acc,emg=np.zeros((21,3)),t=np.arange(21)*4.4,timestamp=np.arange(21))
    V.E.atomic_json(V.root(st)/"latest.json",dict(policy=V.POLICY,run=run,records=[row],review_revision=0))
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        assert "TAP V11" in c.get("/v11").text
        assert c.get("/api/v11/status").json()["run"]==run
        p=c.get(f"/api/v11/plot/{sha}",params={"run":run}).json()
        assert p["areas"][0]["label"]==0
        body=dict(run=run,sha=sha,revision=p["revision"],lo=0,hi=20,correct=False,point=11,request="review0001")
        r=c.post("/api/v11/review",json=body)
        assert r.status_code==200,r.text
        q=c.get(f"/api/v11/plot/{sha}",params={"run":run}).json()
        assert 0<sum(v>.5 for v in q["tap_score"])<21
        assert q["tap_score"][0]==0 and q["tap_score"][-1]==0
        assert c.post("/api/v11/review",json=dict(body,request="review0002")).status_code==409
        assert c.post("/api/v11/undo",json=dict(run=run,sha=sha)).status_code==200
        q2=c.get(f"/api/v11/plot/{sha}",params={"run":run}).json()
        assert q2["revision"]!=q["revision"] and max(q2["tap_score"])==0
    with TestClient(W.create_app(st,"secret")) as c:
        assert c.get("/api/v11/status").status_code==401
