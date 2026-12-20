import numpy as np
from fastapi.testclient import TestClient
from event_workstation.engine import State,wilson_lower,TS,tight_bounds
from event_workstation.student import one_to_one,robust_peak,replay
from event_workstation.web import create_app

def test_auth_and_empty(tmp_path):
    st=State(tmp_path)
    with TestClient(create_app(st,"x"*32,False)) as c:
        assert c.get("/").status_code==200
        assert c.get("/api/status").status_code==401
        h={"Authorization":"Bearer "+"x"*32}
        assert c.get("/api/status",headers=h).json()["stats"]["total"]==0
        assert c.post("/api/train",headers=h,json={"confirm":True}).status_code==409

def test_matching_and_observed_peaks():
    assert len(one_to_one([100,160],[140]))==1
    t=np.arange(0,100,1000/225)
    p=np.zeros_like(t);p[6:10]=.95
    assert robust_peak(t,p,33)
    p[8]=.84
    # Firmware averages four Q20 values; one lower sample can still pass.
    assert robust_peak(t,p,33)
    p[6:10]=.80
    assert not robust_peak(t,p,33)
    assert wilson_lower(75,75)>.95
    assert wilson_lower(0,75)<.01

def test_tight_bounds_never_force_wide():
    t=np.arange(0,100,5.)
    a=np.zeros((len(t),3));a[8,0]=3.
    lo,hi=tight_bounds(t,{"ex":a},8,0)
    assert lo==hi==40

def test_firmware_replay():
    t=np.arange(0,2200,1000/225)
    p=np.zeros_like(t);p[(t>1500)&(t<1540)]=.98
    assert len(replay(t,p))==1


def test_regression_export_c(tmp_path):
    import ctypes, json, subprocess
    from xgboost import XGBRegressor
    from export_plus import export_to_c_header,estimate_compact_tree_payload
    X=np.arange(0,100,dtype=np.float32).reshape(-1,1)
    y=np.where((X[:,0]>=30)&(X[:,0]<=60),1.,0.).astype(np.float32)
    model=XGBRegressor(objective="reg:squarederror",n_estimators=16,max_depth=2,n_jobs=1,random_state=1)
    model.fit(X,y)
    schema=tmp_path/"schema.json"
    schema.write_text(json.dumps({"feature_map":{"0":"p_core->acc_psd[0][X][1]"}}))
    container={"model":model,"indices":[0],"preprocessing":"none"}
    report=export_to_c_header(container,{"group_name":"tap_event","selected_indices":[0],
        "preprocessing":"none","decision_threshold":.85},tmp_path/"TAP_EVENT.h",schema,validate=True)
    assert report["total_static_data_bytes"]<=14*1024
    assert report["total_static_data_bytes"]==estimate_compact_tree_payload(model)["total_static_data_bytes"]
    (tmp_path/"core_type_def.h").write_text("#include <stdint.h>\n#define X 0\ntypedef struct {uint16_t acc_psd[1][3][6];} t_core;\n")
    (tmp_path/"shim.c").write_text('#include "TAP_EVENT.h"\nfloat run(unsigned v){t_core s={0};s.acc_psd[0][0][1]=v;return tap_event_predict_value(&s);}\nunsigned q20(unsigned v){t_core s={0};s.acc_psd[0][0][1]=v;return tap_event_probability_q20(&s);}\n')
    subprocess.run(["cc","-shared","-fPIC","-O2","-o",str(tmp_path/"shim.so"),str(tmp_path/"shim.c"),"-lm"],check=True)
    lib=ctypes.CDLL(str(tmp_path/"shim.so"))
    lib.run.argtypes=[ctypes.c_uint];lib.run.restype=ctypes.c_float
    lib.q20.argtypes=[ctypes.c_uint];lib.q20.restype=ctypes.c_uint
    p=model.predict(X)
    assert np.max(np.abs(np.array([lib.run(i) for i in range(100)])-p))<1e-5
    assert np.array_equal(np.array([lib.q20(i) for i in range(100)]),np.floor(np.clip(p,0,1)*20+.5).astype(int))


def test_explicit_open_access(tmp_path):
    st=State(tmp_path)
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        assert "const OPEN_ACCESS = true;" in c.get("/").text
        assert c.get("/api/status").status_code==200
    with TestClient(create_app(st,"x"*32,False)) as c:
        assert "const OPEN_ACCESS = false;" in c.get("/").text
        assert c.get("/api/status").status_code==401


def test_fixed_negative_policy(tmp_path):
    import pytest
    from event_workstation.engine import apply_truth_policy,decision,next_event,answer,stats,SELECT
    st=State(tmp_path)
    a,b,c="a"*64,"b"*64,"c"*64
    with st.connect() as db:
        for sha,kind in ((a,"TAP"),(b,"FINGER"),(c,"SWIPE")):
            db.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,kind+".csv",1,kind,kind.lower(),"checked",2000,""))
            db.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score,auto) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sha,sha,1500,"other","jolt","off",1,0,1,b"f",1490,1520,.99,1))
        db.execute("INSERT INTO review(event_id,decision,evidence,at,created,request) VALUES(?,?,?,?,?,?)",(b,1,0,None,1,"old-neg"))
        db.execute("INSERT INTO review(event_id,decision,evidence,at,created,request) VALUES(?,?,?,?,?,?)",(c,1,0,None,1,"old-pos"))
        db.execute("UPDATE rec SET quality='conflict' WHERE sha=?",(b,))
    assert apply_truth_policy(st)
    assert not apply_truth_policy(st)
    assert stats(st)["total"]==2
    assert stats(st)["locked_negative_events"]==1
    assert stats(st)["reviewed"]==1
    with st.connect() as db:
        rows={r["id"]:r for r in db.execute(SELECT)}
        assert decision(rows[b])==0
        assert rows[b]["human"] is None and rows[b]["audit"]==0
        assert decision(rows[a])==-1 and rows[a]["auto"]==-1
        assert decision(rows[c])==1
        assert db.execute("SELECT COUNT(*) FROM review").fetchone()[0]==2
    for mode in ("smart","unknown","hard","audit"):
        row=next_event(st,mode)
        assert row is None or row["kind"] in ("TAP","SWIPE")
    with pytest.raises(ValueError,match="immutable"):
        answer(st,b,1,False,None,"new-neg")


def test_recording_annotations_and_holdout(tmp_path):
    from event_workstation.engine import event_annotation,recording_annotations,inspect_event,overview_series
    st=State(tmp_path)
    with st.connect() as c:
        for sha,fold,kind in (("a"*64,1,"TAP"),("b"*64,4,"TAP"),("c"*64,0,"SWIPE"),("d"*64,1,"FINGER")):
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,kind+".csv",fold,kind,"normal","checked",2000,""))
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score,auto) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (sha,sha,1500,"contact","jolt","",1,1,0,b"f",1490,1520,.95,-1))
        c.execute("INSERT INTO review(event_id,decision,evidence,at,created,request) VALUES(?,?,?,?,?,?)",
                  ("a"*64,0,1,1515,1,"test-annotation"))
    a=recording_annotations(st,"a"*64,1500)
    assert len(a)==1 and a[0]["label"]==0 and a[0]["source"]=="human" and a[0]["t"]==15
    assert a[0]["reviewed"] and a[0]["bounds"] is None
    assert inspect_event(st,"a"*64) is not None
    for key in ("b","c","d"):
        assert inspect_event(st,key*64) is None
        assert recording_annotations(st,key*64)==[]
    t=np.arange(5000.)
    acc=np.zeros_like(t);acc[321]=7
    emg=np.zeros_like(t);emg[666]=9
    o=overview_series(t,acc,emg)
    assert max(o["acc"])==7 and max(o["emg"])==9 and len(o["t"])<=1600


def test_session_survives_restart_and_committed_review(tmp_path):
    from event_workstation.engine import answer
    st=State(tmp_path)
    ident="a"*64
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
        c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                  (ident,ident,1500,"contact","jolt","",1,-1,1,b"f",1490,1520))
    view=dict(event_id=ident,mode="audit",zoom=1000,interval=25,show_labels=True,
              revealed=False,seen=False,shift=12.5,inspection=False)
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        assert c.get("/api/session").json()["session"] is None
        saved=c.post("/api/session",json=view).json()["session"]
        assert saved["seen"] is True and saved["event_id"]==ident
        assert saved["saved_at"]>0
        assert c.post("/api/session",json=dict(view,zoom=123)).status_code==422
    # New State and app instance: data comes from disk, not process memory.
    st=State(tmp_path)
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        restored=c.get("/api/session").json()["session"]
        assert restored==saved
        assert c.post("/api/review",json=dict(event_id=ident,decision=1,evidence=True,
            shift=12.5,request="persisted-answer")).status_code==200
        assert c.get("/api/status").json()["stats"]["reviewed"]==1
        # Simulate shutdown after review commit, before the UI can clear its cursor.
        assert c.get("/api/session").json()["session"]["event_id"] is None
        assert c.post("/api/session",json=view).json()["session"]["event_id"] is None
        assert c.post("/api/session",json=dict(view,inspection=True)).json()["session"]["event_id"]==ident
    with TestClient(create_app(State(tmp_path),"",False,no_auth=True)) as c:
        assert c.get("/api/status").json()["stats"]["reviewed"]==1
        assert c.get("/api/session").json()["session"]["inspection"] is True


def test_learning_rounds_same_blind_cohort_and_preanswer(tmp_path):
    from event_workstation.engine import learning_baseline,learning_history,learning_snapshot,answer,undo
    st=State(tmp_path)
    a,b,c,d=("a"*64,"b"*64,"c"*64,"d"*64)
    with st.connect() as db:
        for ident,score,audit in ((a,.2,1),(b,.8,1),(c,.2,1),(d,.7,0)):
            db.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            db.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident,ident,1500,"contact","jolt","",1,-1,audit,b"f",1490,1520,score))
    st.set("round",1)
    learning_baseline(st)
    answer(st,a,1,False,None,"a")
    answer(st,b,0,False,None,"b")
    answer(st,c,1,True,None,"c")
    answer(st,d,0,False,None,"d")
    with st.connect() as db:
        db.execute("UPDATE event SET score=.9 WHERE id=?",(a,))
        db.execute("UPDATE event SET score=.1 WHERE id=?",(b,))
        learning_snapshot(db,2)
    h=learning_history(st)
    assert h["cohort"]=={"n":2,"tap":1,"not_tap":1}
    assert h["rounds"][0]["audit"]["balanced"]==0
    assert h["rounds"][1]["audit"]["balanced"]==1
    assert h["rounds"][1]["audit"]["brier"]<h["rounds"][0]["audit"]["brier"]
    assert h["reviewed_predictions"][0]["n"]==4
    assert h["reviewed_predictions"][0]["correct"]==0
    assert h["reviewed_predictions"][0]["blind"]==2
    with TestClient(create_app(State(tmp_path),"",False,no_auth=True)) as client:
        assert client.get("/api/learning").json()["cohort"]["n"]==2
    assert undo(st)==d
    assert learning_history(st)["reviewed_predictions"][0]["n"]==3
    assert undo(st)==c
    assert undo(st)==b
    assert learning_history(st)["rounds"][-1]["audit"]["balanced"] is None


def test_discovery_queue_and_honest_confirmation(tmp_path):
    from event_workstation.engine import next_event,answer,learning_baseline,learning_history
    st=State(tmp_path)
    ids=["a"*64,"b"*64,"c"*64,"d"*64,"e"*64]
    with st.connect() as db:
        for ident,score,audit,seed in zip(ids,[.92,.05,.99,.8,.4],[0,0,0,1,0],[-1,-1,1,-1,-1]):
            db.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            db.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident,ident,1500,"contact","jolt","",1,seed,audit,b"f",1490,1520,score))
    st.set("round",1)
    learning_baseline(st)
    row,reason=next_event(st,"smart",with_reason=True)
    assert row["id"]==ids[0] and reason=="discovery"
    answer(st,row["id"],-1,True,None,"discover",reason)
    h=learning_history(st)
    assert h["recent_discovery"]=={"n":1,"tap":0,"not_tap":0,"unsure":1}
    assert h["discovery"][0]["n"]==1 and h["discovery"][0]["tap"]==0
    row,reason=next_event(st,"smart",with_reason=True)
    assert reason=="challenge"
    row,reason=next_event(st,"audit",with_reason=True)
    assert row["id"]==ids[3] and reason=="audit"
    with st.connect() as db:
        assert tuple(db.execute("SELECT seed,auto FROM event WHERE id=?",(ids[1],)).fetchone())==(-1,-1)


def test_bidirectional_committee_gates_and_temporal_guard():
    from event_workstation.active import temporal_candidates,gate_classes,compact_view,cluster_view
    from event_workstation.engine import wilson_lower
    def row(i,role,sha,at,audit=False,human=None):
        return dict(id=f"{i:08x}0"+"a"*55,kind="TAP",sha=sha,at=at,human_at=None,
                    role=role,beat="",anchor=1,seed=-1,auto=-1,audit=int(audit),human=human,evidence=0)
    rows=[row(1,"release","r",300),row(2,"weak","r",360),
          row(3,"release","s",300),row(4,"contact","t",300)]
    a=np.array([.01,.01,.01,.99]);b=a.copy()
    assert temporal_candidates(rows,a,b).tolist()==[-1,-1,0,1]
    x=np.zeros((2,17*39),np.float32)
    assert compact_view(x).shape==(2,390)
    assert cluster_view(x).shape==(2,57)
    audits=[row(i+100,"release",str(i),300,True,0) for i in range(75)]
    candidate=row(500,"release","new",300)
    allrows=audits+[candidate]
    y=np.array([0]*75+[-1])
    cls=np.zeros(76,np.int8);audit=np.array([True]*75+[False])
    auto,gate=gate_classes(allrows,cls,audit,y,wilson_lower,{r["id"] for r in audits})
    assert gate["0"]["enabled"] and auto[-1]==0 and np.all(auto[:-1]==-1)
    auto,gate=gate_classes(allrows,cls,audit,y,wilson_lower,set())
    assert not gate["0"]["enabled"] and auto[-1]==-1


def test_pattern_cache_and_committee_queue(tmp_path):
    from event_workstation.active import patterns
    from event_workstation.engine import next_event,answer
    st=State(tmp_path)
    ids=[f"{i:064x}" for i in range(1,13)]
    rng=np.random.default_rng(11)
    features=rng.normal(size=(12,17*39)).astype(np.float32)
    rows=[dict(id=i,kind="TAP") for i in ids]
    a,da=patterns(st,rows,features)
    b,db=patterns(st,rows,features)
    assert np.array_equal(a,b) and np.allclose(da,db)
    with st.connect() as c:
        for i,ident in enumerate(ids):
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident,ident,1500,"contact","jolt","",1,-1,0,features[i].tobytes(),1490,1520,.7))
            c.execute("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",(ident,1,int(a[i]),float(da[i]),.7,.6,-1))
    row,reason=next_event(st,"smart",with_reason=True)
    assert row is not None and reason=="representative"
    answer(st,row["id"],1,True,None,"rep",reason)
    with st.connect() as c:
        assert c.execute("SELECT kind FROM review_selection").fetchone()[0]=="representative"


def test_named_session_migration_shared_labels_and_scoped_undo(tmp_path):
    from event_workstation.engine import answer
    st=State(tmp_path)
    ids=["a"*64,"b"*64,"c"*64,"d"*64]
    with st.connect() as db:
        for ident in ids:
            db.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            db.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident,ident,1500,"contact","jolt","",1,-1,0,b"f",1490,1520,.7))
    answer(st,ids[0],1,False,None,"legacy")
    st.set("review_session",dict(event_id=ids[1],mode="hard",zoom=1000,interval=25,shift=12,seen=True))
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        imported=c.get("/api/sessions").json()["sessions"]
        assert len(imported)==1 and imported[0]["name"]=="Recovered session"
        recovered=imported[0]["id"]
        assert imported[0]["reviewed"]==1 and imported[0]["tap"]==1
        old=c.get("/api/sessions/"+recovered).json()["checkpoint"]
        assert old["event_id"]==ids[1] and old["zoom"]==1000
        new=c.post("/api/sessions",json={"name":"Second review"}).json()
        sid=new["session"]["id"]
        assert new["session"]["reviewed"]==0 and new["checkpoint"]["interval"]==10
        assert c.post("/api/sessions",json={"name":" second REVIEW "}).status_code==409
        assert c.post("/api/sessions",json={"name":" "}).status_code==409
        assert c.post("/api/review",json=dict(event_id=ids[1],decision=0,request="missing-session")).status_code==409
        assert c.post("/api/review",json=dict(event_id=ids[1],decision=0,request="named",session_id=sid)).status_code==200
        assert c.post("/api/review",json=dict(event_id=ids[1],decision=0,request="named",session_id=sid)).status_code==200
        assert c.post("/api/review",json=dict(event_id=ids[1],decision=0,request="named",session_id=recovered)).status_code==409
        assert c.get("/api/status?session_id="+sid).json()["session"]["not_tap"]==1
        assert c.get("/api/status").json()["stats"]["reviewed"]==2
        # The old cursor points to a completed shared event and is skipped.
        assert c.get("/api/sessions/"+recovered).json()["checkpoint"]["event_id"] is None
        saved=c.post("/api/sessions/"+sid+"/checkpoint",json=dict(event_id=ids[2],zoom=250,interval=50,shift=-10,show_labels=True)).json()["session"]
        assert saved["seen"]
        assert c.post("/api/sessions/"+recovered+"/checkpoint",json=dict(event_id=ids[3],zoom=3000,interval=25)).status_code==200
        # Undo from the first session does not undo the later answer in the second.
        assert c.post("/api/undo?session_id="+recovered,json={}).json()["undone"]==ids[0]
        assert c.post("/api/undo",json={}).status_code==409
        assert c.get("/api/status?session_id="+sid).json()["session"]["reviewed"]==1
    with TestClient(create_app(State(tmp_path),"",False,no_auth=True)) as c:
        assert len(c.get("/api/sessions").json()["sessions"])==2
        a=c.get("/api/sessions/"+recovered).json()
        b=c.get("/api/sessions/"+sid).json()
        assert a["session"]["reviewed"]==0 and a["checkpoint"]["event_id"]==ids[3]
        assert b["session"]["reviewed"]==1 and b["checkpoint"]["event_id"]==ids[2]
        assert b["checkpoint"]["zoom"]==250 and b["checkpoint"]["interval"]==50
        assert b["checkpoint"]["shift"]==-10 and b["checkpoint"]["seen"] is True
        assert c.post("/api/review",json=dict(event_id=ids[2],decision=1,request="cross-exposed",session_id=recovered,evidence=False)).status_code==200
    with st.connect() as db:
        assert db.execute("SELECT evidence FROM review WHERE request='cross-exposed'").fetchone()[0]==1
        assert db.execute("SELECT evidence FROM review WHERE request='named'").fetchone()[0]==1


def test_gold_priority_and_file_plan(tmp_path):
    from event_workstation import gold
    from event_workstation import sessions
    st=State(tmp_path)
    sid=sessions.create(st,"Gold",{})
    sid2=sessions.create(st,"Other",{})
    # Use reviewed/exposed file identities so hash reservation does not
    # constrain the synthetic queue fixture.
    sha="1"*64;other="2"*64;hold="3"*64
    ids=[f"{i:064x}" for i in range(1,7)]
    with st.connect() as c:
        for f,fold in ((sha,1),(other,2),(hold,4)):
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(f,f+".csv",fold,"TAP","normal","checked",5000,""))
            c.execute("INSERT INTO gold_exposure VALUES(?,0)",(f,))
        specs=[(sha,1000,"release",.001,0),(sha,1300,"weak",.3,0),
               (sha,1500,"other",.5,0),(sha,1800,"contact",.99,1),
               (other,1000,"release",.85,0),(hold,1200,"weak",.001,0)]
        for ident,(f,at,role,score,audit) in zip(ids,specs):
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident,f,at,role,"jolt","",1,-1,audit,b"f",at,at+20,score))
            c.execute("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",(ident,1,1,0.,score,score,-1))
    st.set("round",1)
    result=gold.current(st,sid)
    p=result["plan"];assert p["sha"]==sha
    assert [x["id"] for x in p["tasks"]]==[ids[1],ids[2],ids[0]]
    assert [x["phase"] for x in p["tasks"]]==["priority","priority","sweep"]
    assert ids[3] not in [x["id"] for x in p["metadata"]["events"]]
    assert p["automatic"]==1
    assert [x["id"] for x in p["remaining"]]==[ids[1],ids[2]]
    marker=next(x for x in p["metadata"]["events"] if x["id"]==ids[0])
    assert marker["label"]==0 and marker["source"]=="teacher" and not marker["reviewed"]
    assert gold.current(st,sid)["plan"]["id"]==p["id"]
    other_plan=gold.current(st,sid2)["plan"]
    assert other_plan["sha"]==other
    assert [x["id"] for x in other_plan["remaining"]]==[ids[4]]
    with TestClient(create_app(st,"",False,no_auth=True)) as client:
        root=f"/api/gold/{sid}/plan/{p['id']}"
        assert client.post(root+"/finish",json={}).status_code==409
        bad=[dict(event_id=ids[1],decision=1,request="a"),dict(event_id=ids[3],decision=1,request="b")]
        assert client.post(root+"/review",json={"answers":bad}).status_code==409
        assert client.get("/api/status").json()["stats"]["reviewed"]==0
        good=[dict(event_id=ids[1],decision=1,request="a"),dict(event_id=ids[2],decision=-1,request="b")]
        got=client.post(root+"/review",json={"answers":good}).json()
        assert got["completed"]==3 and got["unsure"]==1 and not got["remaining"]
        assert client.post(root+"/review",json={"answers":good}).status_code==200
        # Restart keeps automatic resolution; manually correcting red is allowed.
        assert not gold.current(State(tmp_path),sid)["plan"]["remaining"]
        got=client.post(root+"/review",json={"answers":[dict(event_id=ids[0],decision=1,request="c")]}).json()
        assert got["completed"]==3 and not got["remaining"] and got["unsure"]==1
        marker=next(x for x in got["metadata"]["events"] if x["id"]==ids[0])
        assert marker["source"]=="human" and marker["label"]==1 and got["automatic"]==0
        assert client.post(root+"/finish",json={}).json()["block"]["done"]==1
    with st.connect() as c:
        assert c.execute("SELECT auto,seed FROM event WHERE id=?",(ids[0],)).fetchone()[:]==(-1,-1)
        assert c.execute("SELECT COUNT(*) FROM review").fetchone()[0]==3
    assert gold.current(State(tmp_path),sid)["reason"]=="no_high_value_tasks"


def test_prepared_recording_cache(monkeypatch,tmp_path):
    from event_workstation import engine as E
    E._prepared_recording.cache_clear()
    p=tmp_path/"x.csv";p.write_text("a\n1\n")
    calls=[]
    monkeypatch.setattr(E,"data_path",lambda rel:p)
    monkeypatch.setattr(E,"read_df",lambda path,sha:(calls.append(sha) or object(),sha))
    monkeypatch.setattr(E.TS,"signals",lambda df:{"t":np.array([0.])})
    monkeypatch.setattr(E.TS,"prepare",lambda s:{"ex":np.zeros((1,3))})
    row=dict(path="x",sha="a"*64)
    assert E.prepared_recording(row) is E.prepared_recording(row)
    assert len(calls)==1
    p.write_text("a\n100\n")
    E.prepared_recording(row)
    assert len(calls)==2
    E._prepared_recording.cache_clear()


def test_fit_revision_ignores_audit_and_unsure(tmp_path):
    from event_workstation.engine import answer,undo
    st=State(tmp_path)
    ids=["a"*64,"b"*64,"c"*64]
    with st.connect() as c:
        for ident,audit,seed in zip(ids,[1,0,0],[-1,-1,1]):
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident,ident,1500,"contact","jolt","",1,seed,audit,b"f",1490,1520,.8))
    answer(st,ids[0],1,False,None,"audit")
    answer(st,ids[1],-1,True,None,"unknown")
    assert st.get("review_revision")==2 and st.get("fit_revision")==0
    answer(st,ids[2],-1,True,None,"override-seed")
    assert st.get("fit_revision")==1
    undo(st);assert st.get("fit_revision")==2
    undo(st);assert st.get("fit_revision")==2


def test_acceptance_only_preserves_fit_revision(tmp_path):
    from event_workstation.engine import refresh_acceptance,answer
    st=State(tmp_path)
    ident="a"*64
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
        c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (ident,ident,1500,"release","jolt","",1,-1,1,b"f",1490,1520,.001))
        c.execute("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",(ident,1,0,0,.001,.001,0))
    st.set("round",1);st.set("teacher_fit_revision",0)
    answer(st,ident,0,False,None,"audit")
    refresh_acceptance(st)
    assert st.get("round")==1 and st.get("teacher_fit_revision")==0
    assert st.get("acceptance_revision")==st.get("review_revision")==1


def test_student_mining_priority_keeps_known_labels(tmp_path):
    from event_workstation import gold
    r=dict(human=None,audit=0,score=.001,waveform=.001,compact=.001,
           role="release",beat="",seed=-1,auto=-1,cluster=1,anchor=1,
           mining_priority=13.,mining_reason="Embedded student activates")
    assert gold.priority(r,10)==(13.,"Embedded student activates")
    r["human"]=0
    assert gold.priority(r,10) is None
    r["human"]=None;r["audit"]=1
    assert gold.priority(r,10) is None


def test_development_readiness_cannot_pass_zero_recall():
    from event_workstation.student import readiness
    m={"by_kind":{"normal":{"recall":0.},"soft":{"recall":0.}},
       "double_both":0.,"four_fraction":0.,"ref":100,"pair":10}
    assert not readiness(dict(nominal=m,placement=m,passes_caps=True,bytes=9000))["passed"]


def test_frozen_audit_fixed_samples_are_not_training_labels(tmp_path):
    from event_workstation import verification as V,sessions
    st=State(tmp_path);sid=sessions.create(st,"Frozen",{})
    ids=[f"{i:08x}0"+"a"*55 for i in range(1,7)]
    with st.connect() as c:
        for i,ident in enumerate(ids):
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"TAP.csv",1,"TAP","normal","checked",2000,""))
            target=i%2;score=.999 if target else .001
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident,ident,1500,"contact" if target else "release","jolt","",1,-1,1,b"f",1490,1520,score))
            c.execute("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",(ident,1,0,0,score,score,target))
    st.set("round",1);st.set("teacher_fit_revision",0);st.set("acceptance_revision",0)
    assert V.REQUIRED==299 and V.lower(299,299)>=.99 and V.lower(298,298)<.99
    with TestClient(create_app(st,"",False,no_auth=True)) as client:
        assert client.post("/api/frozen/start",json={"session_id":sid}).status_code==409
        run=client.post("/api/frozen/start",json={"session_id":sid,"allow_short":True}).json()
        assert run["planned"]==6 and run["status"]=="active"
        assert client.get("/api/next").status_code==409
        assert client.post("/api/teacher",json={}).status_code==409
        for i in range(6):
            ident=V.next_sample(st,sid)
            with st.connect() as c:
                expected=c.execute("SELECT expected FROM frozen_sample WHERE run_id=? AND event_id=?",(run["id"],ident)).fetchone()[0]
            out=client.post("/api/frozen/answer",json=dict(session_id=sid,event_id=ident,decision=expected,request=f"v{i}")).json()
        assert out["status"]=="complete" and not out["result"]["passed"]
        assert all(x["correct"]==3 and not x["passed"] for x in out["result"]["classes"].values())
    with st.connect() as c:assert c.execute("SELECT COUNT(*) FROM review").fetchone()[0]==0
    assert st.get("fit_revision")==0


def test_evidence_preference_persists_per_named_session(tmp_path):
    st=State(tmp_path)
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        a=c.post("/api/sessions",json={"name":"Evidence visible"}).json()
        b=c.post("/api/sessions",json={"name":"Evidence hidden"}).json()
        assert a["checkpoint"]["evidence_visible"] is True
        assert b["checkpoint"]["evidence_visible"] is True
        sid=b["session"]["id"]
        saved=c.post("/api/sessions/"+sid+"/checkpoint",json={"evidence_visible":False}).json()["session"]
        assert saved["evidence_visible"] is False
        assert not saved["seen"]
        assert c.get("/api/sessions/"+sid).json()["checkpoint"]["evidence_visible"] is False
        assert c.get("/api/sessions/"+a["session"]["id"]).json()["checkpoint"]["evidence_visible"] is True
    with TestClient(create_app(State(tmp_path),"",False,no_auth=True)) as c:
        assert c.get("/api/sessions/"+sid).json()["checkpoint"]["evidence_visible"] is False


def test_teacher_quality_current_scores_and_blind_separation(tmp_path):
    from event_workstation.engine import teacher_quality,answer
    st=State(tmp_path)
    ids=["1"*64,"2"*64,"3"*8+"8"+"3"*55,"4"*64,"5"*64,"6"*64]
    # Three human decisions, one unreviewed disagreement, one reserved
    # validation event, one locked-negative event: the latter two must
    # not enter the teacher-quality dashboard.
    with st.connect() as c:
        for i,ident in enumerate(ids):
            folder="FINGER" if i==5 else "TAP";fold=4 if i==4 else 1
            score=[.9,.8,.1,.5,.9,.9][i];a,b=(.9,.1) if i==3 else (score,score)
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,"recording.csv",fold,folder,"normal","checked",2000,""))
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident,ident,1500,"contact","jolt","",1,-1,int(i==2),b"f",1490,1520,score))
            c.execute("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",(ident,1,0,0,a,b,-1))
    st.set("round",1)
    answer(st,ids[0],1,True,None,"quality-1")
    answer(st,ids[1],0,True,None,"quality-2")
    answer(st,ids[2],1,False,None,"quality-3")
    q=teacher_quality(st)
    assert q["human"]["n"]==3 and q["human"]["tp"]==1
    assert q["human"]["fp"]==1 and q["human"]["fn"]==1
    assert q["human"]["agreement"]==1/3
    assert q["blind"]["n"]==1 and q["blind"]["balanced"] is None
    assert q["committee"]["n"]==1 and q["committee"]["disagree"]==1
    assert q["committee"]["uncertain"]==1
    assert q["accepted"]=={"tap":2,"not_tap":1,"unknown":1}
    with TestClient(create_app(st,"",False,no_auth=True)) as c:
        assert c.get("/api/teacher-quality").json()==q
        html=c.get("/").text
        from html.parser import HTMLParser
        class Ids(HTMLParser):
            def __init__(self):
                super().__init__();self.ids=[]
            def handle_starttag(self,tag,attrs):
                self.ids.extend(v for k,v in attrs if k=="id")
        p=Ids();p.feed(html)
        assert len(p.ids)==len(set(p.ids))
        assert html.count('id="train"')==1
        assert 'id="qualityMetrics"' in html and 'id="advancedTools"' in html


def test_training_report_numpy_scalar_serialization(tmp_path):
    """Reproduce the real worker failure while retaining strict JSON types."""
    import json
    import pytest
    from event_workstation.engine import atomic_json
    from event_workstation.student import rank,readiness
    path=tmp_path/"progress.json"
    m={"by_kind":{k:{"minutes":np.float64(2),"fp_min":np.float64(1.2)} for k in ("finger","fist","hand")},
       "recall":np.float32(.5),"four_fraction":np.float64(.1),"double_both":np.float64(.3),"ref":10,"pair":2}
    caps={k:1. for k in ("finger","fist","hand","other")}
    key=rank(m,m,caps,9200)
    assert type(key[0]) is bool and key[0] is False
    # The failure involved a NumPy boolean in progress.json; retain native
    # bool/int/float in persisted artifacts, not "True" or "9200" strings.
    row=dict(bytes=np.int64(9200),passes_caps=np.bool_(True),nominal=m,placement=m,
             data={"rows":np.int32(600000)})
    row["readiness"]=readiness(row)
    atomic_json(path,[row])
    got=json.loads(path.read_text())[0]
    assert got["passes_caps"] is True and type(got["bytes"]) is int
    assert type(got["nominal"]["recall"]) is float
    assert got["data"]["rows"]==600000 and not got["readiness"]["passed"]
    with pytest.raises(ValueError):
        atomic_json(path,{"invalid":np.float32(np.nan)})
    with pytest.raises(TypeError):
        atomic_json(path,{"invalid":object()})
    assert json.loads(path.read_text())[0]["passes_caps"] is True


def test_student_training_smoke_writes_progress_and_final_report(tmp_path,monkeypatch):
    """Run the actual bounded trial loop, metrics, export and report writer.

    Synthetic features only; does not assert real gesture quality or read
    the reserved evaluation fold.
    """
    import json
    from event_workstation import student as S
    st=State(tmp_path)
    st.set("scan_complete",True);st.set("round",1)
    monkeypatch.setattr(S,"threads",lambda:1)
    monkeypatch.setattr(S,"OPTUNA_TRIALS",10)
    # A small separable feature matrix makes real XGBoost training cheap.
    X=np.zeros((400,len(S.NAMES)),np.float32)
    X[200:,0]=100
    y=np.r_[np.zeros(200,np.float32),np.ones(200,np.float32)]
    w=np.ones(400,np.float32)
    monkeypatch.setattr(S,"assemble",lambda st,wide:(X,y,w,{"trainable_events":10,"untrainable_events":0,"rows":len(y)}))
    t=np.arange(0,2200,1000/225)
    neutral=np.zeros((len(t),len(S.NAMES)),np.float32)
    tap=neutral.copy();tap[(t>=1500)&(t<=1560),0]=100
    def record(kind,sub,features,refs):
        return dict(t=t,X=features,stress=features,refs=refs,like=[],kind=kind,subtype=sub)
    vals=[record("FINGER","finger",neutral,[]),record("FINGER","fist",neutral,[]),
          record("WRIST","hand",neutral,[]),record("TAP","normal",tap,[1500.])]
    def val(st,fold,final=False):
        assert fold==S.VALID and not final
        return vals
    monkeypatch.setattr(S,"validation_records",val)
    S.train(st,{})
    out=st.path/"students"/st.get("latest_student")
    progress=json.loads((out/"progress.json").read_text())
    report=json.loads((out/"report.json").read_text())
    assert len(progress)==10
    assert report["search"]["requested_trials"]==10
    assert len(report["selected_models"])==10
    assert len({v["trial"] for v in report["selected_models"]})==10
    assert all(v["size_bytes"]<=S.BUDGET for v in report["selected_models"])
    assert (out/"optuna_study.sqlite3").exists()
    assert (out/"optuna_trials.json").exists()
    assert (out/"rank_10"/"TAP_EVENT.h").exists()
    assert (out/"models.zip").exists()
    assert json.loads((out/"training_status.json").read_text())["stage"]=="complete"
    assert type(report["winner"]["passes_caps"]) is bool
    assert report["size_bytes"]<=S.BUDGET
    assert (out/"TAP_EVENT.h").exists()
    assert not st.get("final_used")


def test_student_artifact_browser_and_path_safety(tmp_path):
    import json
    from event_workstation.engine import atomic_json
    st=State(tmp_path)
    run="20261206-123456-123"
    out=st.path/"students"/run;out.mkdir(parents=True)
    rank=out/"rank_01";rank.mkdir()
    (rank/"TAP_EVENT.h").write_text("/* example header */")
    (rank/"model.joblib").write_bytes(b"model")
    row={"rank":1,"trial":4,"folder":"rank_01","model":"regression-tight",
         "size_bytes":9200,"passes_caps":True,"nominal":{"recall":.93,"four_fraction":.9},
         "placement":{"recall":.88}}
    atomic_json(rank/"report.json",row)
    atomic_json(out/"report.json",{"id":run,"winner":row,"selected_models":[row],"search":{"requested_models":10}})
    atomic_json(out/"progress.json",[dict(row,rank_key=[True,0,.88])])
    atomic_json(out/"training_status.json",{"stage":"complete","completed":40,"total":40})
    (out/"models.zip").write_bytes(b"zip")
    (out/"_work").mkdir();(out/"_work"/"hidden.npy").write_bytes(b"hidden")
    outside=tmp_path/"secret.txt";outside.write_text("secret")
    (out/"events.json").symlink_to(outside)
    st.set("active_student",run);st.set("latest_student",run)
    with TestClient(create_app(st,"x"*32,False)) as c:
        auth={"Authorization":"Bearer "+"x"*32}
        assert c.get("/api/student-runs").status_code==401
        data=c.get("/api/student-runs",headers=auth).json()
        assert data["selected"]["id"]==run
        assert data["selected"]["models"][0]["recall"]==.93
        assert data["selected"]["best"]["trial"]==4
        names={f["name"] for f in data["selected"]["files"]}
        assert "rank_01/TAP_EVENT.h" in names and "models.zip" in names
        assert "events.json" not in names and "_work/hidden.npy" not in names
        url=f"/api/student-runs/{run}/files/"
        assert c.get(url+"rank_01/TAP_EVENT.h",headers=auth).text=="/* example header */"
        assert c.get(url+"rank_01/model.joblib",headers=auth).content==b"model"
        assert c.get(url+"models.zip",headers=auth).content==b"zip"
        assert c.get(url+"events.json",headers=auth).status_code==404
        assert c.get(url+"_work/hidden.npy",headers=auth).status_code==404
        assert c.get(url+"rank_01/%2e%2e/%2e%2e/secret.txt",headers=auth).status_code==404
        assert c.get("/api/student-runs?run_id=missing",headers=auth).status_code==404


def test_target_diagnostic_is_behavior_preserving():
    from event_workstation.student import make_targets
    t=np.arange(0,2200,1000/225)
    ex=np.zeros((len(t),3));ex[(t>=1490)&(t<=1530),0]=2.
    s={"ptr":np.ones(len(t))}
    p={"ex":ex,"exE":np.zeros((len(t),3,5))}
    event=dict(id="a",role="contact",kind="TAP",at=1500.,human_at=None,human=1,
               seed=-1,auto=-1,anchor=1)
    unresolved=dict(event,id="b",role="other",at=1510.,human=None)
    weak=dict(event,id="c",at=1800.,anchor=0)
    ev=[event,unresolved,weak]
    base=make_targets(t,ev,"TAP",s,p)
    trace=[];with_trace=make_targets(t,ev,"TAP",s,p,diagnostics=trace)
    assert np.array_equal(base[0],with_trace[0]) and np.array_equal(base[1],with_trace[1])
    assert base[2:]==with_trace[2:]
    assert len(trace)==2 and any(x["reason"]=="no_measured_anchor" for x in trace)
    assert any(x["provenance"]=="human" and x["core_rows"]>0 for x in trace)

def test_diagnosis_is_read_only_and_excludes_validation_and_final(tmp_path,monkeypatch):
    from event_workstation import diagnose as D
    st=State(tmp_path)
    with st.connect() as c:
        for i,fold in enumerate((1,4,0)):
            ident=str(i)*64
            c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(ident,str(i)+".csv",fold,"TAP","soft","checked",2000,""))
    st.set("review_revision",7)
    before=st.db.read_bytes()
    calls=[]
    monkeypatch.setattr(D,"data_path",lambda path:tmp_path/path)
    monkeypatch.setattr(D,"read_df",lambda path,sha:(calls.append(sha) or object(),sha))
    t=np.arange(0,2000,5.)
    monkeypatch.setattr(D.TS,"signals",lambda df:{"t":t,"ptr":np.zeros(len(t))})
    monkeypatch.setattr(D.TS,"prepare",lambda s:{"ex":np.zeros((len(t),3)),"exE":np.zeros((len(t),3,5))})
    monkeypatch.setattr(D.S,"recording_refs",lambda *a:([1500.],[]))
    result=D.diagnose(tmp_path)
    assert calls==["0"*64] and result["review_revision"]==7
    assert result["by_gesture"]["soft"]["repaired_reference_events"]==1
    assert st.db.read_bytes()==before


def test_complete_file_sweep_migrates_old_plan_and_requires_all_answers(tmp_path):
    from event_workstation import gold,sessions
    from event_workstation.engine import undo
    st=State(tmp_path)
    sid=sessions.create(st,"Complete review",{})
    sha="d"*64
    ids=[f"{i:064x}" for i in range(1,6)]
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,"file.csv",1,"TAP","soft","checked",5000,""))
        c.execute("INSERT INTO gold_exposure VALUES(?,0)",(sha,))
        for i,ident in enumerate(ids):
            seed=1 if i==1 else -1
            auto=0 if i==2 else -1
            audit=int(i==4)
            c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b,score,auto) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ident,sha,1000+100*i,["release","contact","other","other","other"][i],"jolt","",1,seed,audit,b"f",None,None,[.01,.95,.25,.85,.01][i],auto))
        c.execute("INSERT INTO gold_block VALUES(?,?,?,?)",(sid,1,10,0))
        # Simulate a saved plan created by the former priority-only version.
        import json
        c.execute("INSERT INTO gold_file(id,session_id,block,sha,round,tasks,opened) VALUES(?,?,?,?,?,?,?)",
                  ("legacy",sid,1,sha,1,json.dumps([dict(id=ids[3],priority=9.,reason="priority")]),0))
    st.set("round",1)
    p=gold.current(st,sid)["plan"]
    assert p["id"]=="legacy"
    assert [v["id"] for v in p["remaining"]]==[ids[3],ids[2]]
    assert p["automatic"]==2
    labels={v["id"]:v for v in p["metadata"]["events"]}
    assert labels[ids[0]]["label"]==0 and labels[ids[1]]["label"]==1
    assert all(labels[i]["source"]=="teacher" and not labels[i]["reviewed"] for i in ids[:2])
    def answer(ident,decision,request):
        return gold.batch(st,sid,"legacy",[dict(event_id=ident,decision=decision,request=request)])
    answer(ids[3],1,"one")
    answer(ids[0],1,"two")
    answer(ids[1],0,"three")
    p=answer(ids[2],-1,"four")
    assert not p["remaining"] and p["unsure"]==1 and p["completed"]==4
    assert undo(st,sid,sha)==ids[2]
    p=gold.current(st,sid)["plan"]
    assert [v["id"] for v in p["remaining"]]==[ids[2]]
    import pytest
    with pytest.raises(ValueError,match="remaining points"):
        gold.finish(st,sid,"legacy",True)
    answer(ids[2],0,"five")
    assert gold.finish(st,sid,"legacy")["done"]==1
    with st.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM review WHERE event_id=?",(ids[4],)).fetchone()[0]==0
        assert c.execute("SELECT outcome FROM gold_file WHERE id='legacy'").fetchone()[0]=="reviewed"



def test_confidence_label_strict_boundaries_and_audit_isolation():
    from event_workstation.engine import confidence_label
    r=dict(kind="TAP",audit=0,human=None,score=None,role="release",beat="",seed=-1,anchor=1)
    for score,expected in ((None,None),(.249999,0),(.25,None),(.5,None),(.85,None),(.850001,None),(1.,None)):
        assert confidence_label(dict(r,score=score))==expected
    contact=dict(r,role="contact",seed=1)
    assert confidence_label(dict(contact,score=.99))==1
    assert confidence_label(dict(contact,score=.85)) is None
    assert confidence_label(dict(contact,score=.01)) is None
    assert confidence_label(dict(r,role="other",source="impact_v1",score=.01)) is None
    assert confidence_label(dict(r,role="other",source="impact_v1",score=.99)) is None
    assert confidence_label(dict(contact,score=.99,audit=1)) is None
    assert confidence_label(dict(contact,score=.99,human=0)) is None
    assert confidence_label(dict(contact,score=.99,kind="FINGER")) is None


def test_pointer_independent_impact_expansion(monkeypatch,tmp_path):
    import numpy as np
    from event_workstation import engine as E
    st=State(tmp_path)
    t=np.arange(160)*4.4
    ex=np.zeros((len(t),3))
    # Soft first contact, second contact in same hypothetical pointer hold,
    # off-axis peak, and movement candidate. No pointer use in discovery.
    for k,axis,height in ((30,0,.18),(60,1,.9),(100,2,.35),(130,0,.7)):
        ex[k-2:k+3,axis]=height*np.array([.2,.7,1.,.7,.2])
    p=dict(ex=ex,quiet=np.all(ex==0,axis=1))
    monkeypatch.setattr(E.TS,"signals",lambda df:{"t":t,"ptr":np.zeros(len(t))})
    monkeypatch.setattr(E.TS,"prepare",lambda s:p)
    monkeypatch.setattr(E,"event_features",lambda *a:np.zeros(3,dtype="<f4"))
    extra=E.impact_proposals(None,"a"*64,"TAP",[t[60]])
    assert [v[2] for v in extra]==[t[30],t[100],t[130]]
    assert all(v[7]==-1 for v in extra)
    assert all(v[11]-v[10]<=8*4.4+1e-6 for v in extra)
    assert all(v[7]==0 for v in E.impact_proposals(None,"b"*64,"FINGER",[]))
    sha="a"*64;old="1"*64
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,"file.csv",1,"TAP","soft","checked",float(t[-1]),""))
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",("b"*64,"hold.csv",4,"TAP","soft","checked",float(t[-1]),""))
        c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat) VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (old,sha,float(t[60]),"contact","jolt","",1,1,0,b"f"))
        c.execute("INSERT INTO review(event_id,decision,evidence,created,request) VALUES(?,?,?,?,?)",(old,1,1,0,"existing"))
    monkeypatch.setattr(E,"read_df",lambda path,sha:(None,sha))
    monkeypatch.setattr(E,"data_path",lambda path:path)
    assert E.expand_impacts(st)
    assert not E.expand_impacts(st)
    with st.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM event WHERE sha=?",(sha,)).fetchone()[0]==4
        assert c.execute("SELECT decision FROM review WHERE event_id=?",(old,)).fetchone()[0]==1
        assert c.execute("SELECT COUNT(*) FROM event WHERE sha=?",("b"*64,)).fetchone()[0]==0
