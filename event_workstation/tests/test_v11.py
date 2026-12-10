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


def _session_fixture(tmp_path):
    st=E.State(tmp_path);V.init(st)
    run="20261210-120000-aaaaaaaaaaaa";sha="c"*64
    folder=V.root(st)/"runs"/run/"labels";folder.mkdir(parents=True)
    score=np.array([.45]*4+[.8]*4+[.45]*4,dtype=np.float32)
    row=dict(sha=sha,path="DATA_TAP/TAP/session.csv.gz",group="TAP",kind="TAP",
             policy="sensitive",subtype="normal",fold=1,rows=len(score),positive=4,reviewed=0)
    np.savez(folder/(sha+".npz"),automatic_score=score,tap_score=score,
             human=np.full(len(score),-2,np.int8),v10=np.zeros(len(score),np.int8),
             acc=np.zeros(len(score),np.float32),emg=np.zeros((len(score),3),np.float32),
             t=np.arange(len(score),dtype=np.float32)*4.4,
             timestamp=np.arange(len(score),dtype=np.int64))
    manifest=dict(policy=V.POLICY,run=run,records=[row],review_revision=0)
    E.atomic_json(V.root(st)/"runs"/run/"manifest.json",manifest)
    E.atomic_json(V.root(st)/"latest.json",manifest)
    return st,run,sha,score


def test_session_score_adjustments_region_window_resume_and_undo(tmp_path):
    st,run,sha,base=_session_fixture(tmp_path)
    first=V.create_session(st,"Experiment region")
    assert first["run"]==run and first["adjustments"]==0
    view=V.view(st,run,sha,session_id=first["id"])
    red=next(a for a in view["areas"] if a["lo"]==0)
    V.apply_adjustment(st,first["id"],sha,view["revision"],"region",.05,
                       red["lo"],red["hi"],"regionup01")
    view=V.view(st,run,sha,session_id=first["id"])
    np.testing.assert_allclose(view["tap_score"][:4],.50)
    assert view["areas"][0]["adjusted"] is True
    # Repeated increments accumulate and cross the single 0.5 threshold.
    red=next(a for a in view["areas"] if a["lo"]==0)
    V.apply_adjustment(st,first["id"],sha,view["revision"],"region",.05,
                       red["lo"],red["hi"],"regionup02")
    view=V.view(st,run,sha,session_id=first["id"])
    np.testing.assert_allclose(view["tap_score"][:4],.55)
    assert next(a for a in view["areas"] if a["lo"]==0)["label"]==1
    # Visible-window adjustment applies to every row in that zoom window,
    # including multiple red/green regions, but leaves rows outside untouched.
    rev=view["revision"]
    V.apply_adjustment(st,first["id"],sha,rev,"window",-.05,0,7,"windowdn01")
    view=V.view(st,run,sha,session_id=first["id"])
    np.testing.assert_allclose(view["tap_score"][:4],.50)
    np.testing.assert_allclose(view["tap_score"][4:8],.75)
    np.testing.assert_allclose(view["tap_score"][8:],base[8:])
    assert np.asarray(view["adjusted"][:8]).all() and not np.asarray(view["adjusted"][8:]).any()
    # A new session starts from the frozen automatic scores, not another
    # session's adjustments. Resuming the first restores every operation.
    second=V.create_session(st,"Experiment window")
    clean=V.view(st,run,sha,session_id=second["id"])
    np.testing.assert_array_equal(clean["tap_score"],base)
    resumed=V.view(st,run,sha,session_id=first["id"])
    np.testing.assert_allclose(resumed["tap_score"],view["tap_score"])
    assert V.session_info(st,first["id"])["adjustments"]==3
    V.undo_adjustment(st,first["id"],sha)
    undone=V.view(st,run,sha,session_id=first["id"])
    np.testing.assert_allclose(undone["tap_score"][:4],.55)
    np.testing.assert_allclose(undone["tap_score"][4:8],base[4:8])
    np.testing.assert_array_equal(V.view(st,run,sha,session_id=second["id"])["tap_score"],base)
    assert len(V.list_sessions(st))==2


def test_v11_session_api_and_scope_switch(tmp_path):
    st,run,sha,base=_session_fixture(tmp_path)
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        assert "Selected red/green region" in c.get("/v11").text
        created=c.post("/api/v11/sessions",json={"name":"API experiment"})
        assert created.status_code==200,created.text
        sid=created.json()["id"]
        status=c.get("/api/v11/status",params={"session_id":sid}).json()
        assert status["session"]["id"]==sid and status["run"]==run
        p=c.get("/api/v11/plot/"+sha,params={"session_id":sid}).json()
        red=next(a for a in p["areas"] if a["lo"]==0)
        body=dict(session_id=sid,sha=sha,revision=p["revision"],scope="region",
                  delta=.05,lo=red["lo"],hi=red["hi"],request="api-region-01")
        r=c.post("/api/v11/adjust",json=body)
        assert r.status_code==200,r.text
        p=c.get("/api/v11/plot/"+sha,params={"session_id":sid}).json()
        np.testing.assert_allclose(p["tap_score"][:4],.50)
        r=c.post("/api/v11/adjust",json=dict(body,revision=p["revision"],scope="window",
                    lo=0,hi=7,delta=-.05,request="api-window-01"))
        assert r.status_code==200,r.text
        p=c.get("/api/v11/plot/"+sha,params={"session_id":sid}).json()
        np.testing.assert_allclose(p["tap_score"][:4],.45)
        np.testing.assert_allclose(p["tap_score"][4:8],.75)
        assert c.post("/api/v11/undo",json={"session_id":sid,"sha":sha}).status_code==200
        sessions=c.get("/api/v11/status").json()["sessions"]
        assert any(x["id"]==sid and x["adjustments"]==1 for x in sessions)
