import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from event_workstation import engine as E, simple_web as W

def test_default_ui_has_one_training_action_and_no_legacy_routes(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    jobs=[]
    monkeypatch.setattr(W.Jobs,"start",lambda self,action,settings:jobs.append((action,settings)) or {"started":action})
    monkeypatch.setattr(W.Jobs,"status",lambda self:{"status":"idle"})
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        html=c.get("/").text
        assert 'id="start"' in html and 'id="detail"' in html
        assert "Review activation zones" not in html and "Legacy point review" not in html
        assert c.get("/api/status").status_code==200 and not jobs
        first=c.post("/api/start",json={"name":"Alex"})
        assert first.status_code==200,first.text
        assert first.json()["session"]["name"]=="Alex"
        assert jobs==[("selflearn",{"rounds":3})]
        assert c.get("/api/sessions").status_code==404
        assert c.post("/api/train",json={"session_id":first.json()["session"]["id"],"run":"20261206-160000-1"}).status_code==409
    with TestClient(W.create_app(st,"secret")) as c:
        assert c.get("/api/status").status_code==401
        assert c.get("/api/status",headers={"Authorization":"Bearer secret"}).status_code==200

def test_plot_partial_manifest_and_hidden_validation(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    run="20261206-160000-1";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    sha="a"*64;other="b"*64
    row=dict(sha=sha,path="DATA_TAP/TAP/a.csv",fold=1,kind="TAP",rows=4,
             original_tap=1,tap=2,recovered_tap_rows=1,removed_tap_rows=0,uncertain=1)
    E.atomic_json(folder/"manifest.partial.json",[row,dict(row,sha=other,fold=4)])
    ts=np.array([100,104,109,113]);t=(ts-ts[0]).astype(float)
    np.savez(folder/"labels"/(sha+".npz"),t=t,timestamp=ts,original=[0,1,0,0],
        state=[0,1,1,-1],certainty=[.9,.95,.9,0.],ml_prob=[.1,.95,.9,.6],
        ml_prob_initial=[.1,.8,.7,.8],ml_prob_prev=[.1,.9,.8,.7],disagreed=[False,False,True,True])
    monkeypatch.setattr(W.E,"data_path",lambda rel:tmp_path/"a.csv")
    monkeypatch.setattr(W.E,"read_df",lambda path,sha:(pd.DataFrame({"Timestamp":ts}),sha))
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        out=c.get("/api/recordings",params={"run":run}).json()["recordings"]
        assert len(out)==1 and out[0]["sha"]==sha
        p=c.get("/api/plot/"+sha,params={"run":run})
        assert p.status_code==200,p.text
        q=p.json()
        assert q["state"]==[0,1,1,-1] and q["initial_available"]
        assert [(d["lo"],d["hi"],d["label"]) for d in q["dots"]]==[(1,2,1),(3,3,-1)]
        green=q["dots"][0]
        assert green["source"]=="automatic" and green["teacher_score"]==.8 and green["selflearn_score"]==.95
        assert q["t"]==[0.,4.,9.,13.] and len(q["acc"])==3 and len(q["emg"])==3
        assert c.get("/api/plot/"+other,params={"run":run}).status_code==409


def test_session_correction_resume_and_undo(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path)
    run="20261206-160000-9";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    sha="a"*64;row=dict(sha=sha,path="DATA_TAP/TAP/a.csv",fold=1,kind="TAP",rows=20,original_tap=0,tap=0,recovered_tap_rows=0,removed_tap_rows=0,uncertain=5)
    E.atomic_json(folder/"manifest.json",[row])
    E.atomic_json(st.path/"selflearn"/"latest.json",{"run":run})
    ts=np.arange(20)*4+100;t=(ts-ts[0]).astype(float)
    state=np.zeros(20,np.int8);state[5:10]=-1
    np.savez(folder/"labels"/(sha+".npz"),t=t,timestamp=ts,original=np.zeros(20,np.int8),state=state,certainty=np.zeros(20),ml_prob=np.ones(20)*.7,ml_prob_prev=np.ones(20)*.6,disagreed=state<0)
    monkeypatch.setattr(W.E,"data_path",lambda rel:tmp_path/"a.csv")
    monkeypatch.setattr(W.E,"read_df",lambda path,sha:(pd.DataFrame({"Timestamp":ts}),sha))
    monkeypatch.setattr(W.Jobs,"start",lambda *a:(_ for _ in ()).throw(AssertionError("must resume without restarting")))
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        a=c.post("/api/start",json={"name":"Review"})
        assert a.status_code==200,a.text
        sid=a.json()["session"]["id"]
        assert not a.json()["started"]
        p=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert p["tasks"]==[{"lo":5,"hi":9}]
        body=dict(session_id=sid,run=run,sha=sha,row_index=5,lo=5,hi=9,decision=1,positive=[[5,9]],request="once")
        assert c.post("/api/review",json=body).status_code==200
        assert c.post("/api/review",json=body).status_code==200
        assert st.get("selflearn_review_revision")==1
        p=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert p["state"][5:10]==[1]*5 and not p["tasks"]
        resumed=c.post("/api/start",json={"session_id":sid}).json()
        assert resumed["session"]["cursor"]["row_index"]==10 and resumed["session"]["reviewed"]==1
        rev,history=H.snapshot(st)
        y,mask=H.apply(state,history[sha]);assert np.all(y[5:10]==1) and mask.sum()==5
        assert c.post("/api/undo",json={"session_id":sid}).json()["cursor"]["row_index"]==5
        assert c.get("/api/plot/"+sha,params={"run":run}).json()["tasks"]==[{"lo":5,"hi":9}]

def test_entire_database_gate_defer_and_retrain(tmp_path,monkeypatch):
    st=E.State(tmp_path);run="20261206-160000-7";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    rows=[]
    for sha in ("a"*64,"b"*64):
        row=dict(sha=sha,path="DATA_TAP/TAP/"+sha+".csv",fold=1,kind="TAP",rows=10,
                 original_tap=0,tap=0,recovered_tap_rows=0,removed_tap_rows=0,uncertain=3)
        rows.append(row);state=np.zeros(10,np.int8);state[3:6]=-1
        np.savez(folder/"labels"/(sha+".npz"),original=np.zeros(10,np.int8),automatic_state=state,state=state)
    E.atomic_json(folder/"manifest.json",rows);E.atomic_json(st.path/"selflearn"/"latest.json",{"run":run,"policy":W.M.POLICY})
    calls=[]
    monkeypatch.setattr(W.Jobs,"start",lambda self,action,settings:calls.append((action,settings)) or {"started":action})
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        sid=c.post("/api/start",json={"name":"Round"}).json()["session"]["id"]
        train=dict(session_id=sid,run=run);again=dict(session_id=sid,retrain=True)
        assert c.get("/api/status").json()["gate"]["uncertain_rows"]==6
        assert c.post("/api/train",json=train).status_code==409
        assert c.post("/api/start",json=again).status_code==200
        # No positives yet: partial training must still require both classes.
        assert c.post("/api/train",json=dict(train,allow_unresolved=True)).status_code==409
        def answer(sha,decision,request):
            return c.post("/api/review",json=dict(train,sha=sha,row_index=3,lo=3,hi=5,decision=decision,
                positive=[[3,5]] if decision==1 else [],request=request))
        assert answer(rows[0]["sha"],1,"first").json()["gate"]["uncertain_rows"]==3
        gate=c.get("/api/status").json()["gate"]
        assert gate["resolved_rows"]==17 and gate["resolved_tap_rows"]==3
        assert gate["development_rows"]==20
        assert c.post("/api/train",json=dict(train,allow_unresolved=True)).status_code==200
        assert answer(rows[1]["sha"],-1,"defer").json()["gate"]["uncertain_rows"]==3
        assert c.post("/api/train",json=train).status_code==409
        assert answer(rows[1]["sha"],1,"resolved").json()["gate"]["ready"]
        assert c.post("/api/start",json=again).status_code==200
        assert c.post("/api/train",json=train).status_code==200
        assert calls==[("selflearn",{"rounds":3}),("train",{"selflearn":True,"confirm":True,"allow_unresolved":True}),
                       ("selflearn",{"rounds":3}),("train",{"selflearn":True,"confirm":True})]
        assert c.post("/api/train",json=dict(train,trials_per_family=250)).status_code==200
        assert calls[-1]==("train",{"selflearn":True,"confirm":True,"trials_per_family":250})
        for invalid in (0,-1,True,2.5,"250",100001):
            assert c.post("/api/train",json=dict(train,trials_per_family=invalid)).status_code==422
        assert c.post("/api/undo",json={"session_id":sid}).json()["gate"]["uncertain_rows"]==3
        assert c.post("/api/train",json=train).status_code==409


def test_dot_mapping_and_full_answer_without_fixed_window(tmp_path):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);sid=H.open_session(st,name="Dots")["id"]
    y=np.zeros(40,np.int8);y[3:19]=-1;y[24:26]=-1
    human=np.zeros(40,bool);acc=np.zeros((3,40));acc[1,12]=3;acc[0,25]=4
    p=np.full(40,.65);prior=np.zeros(40,np.int8)
    dots=W.review_dots(y,human,acc,p,prior,p)
    assert [(d["lo"],d["hi"],d["row"],d["label"]) for d in dots]==[(3,18,12,-1),(24,25,25,-1)]
    row=dict(sha="c"*64,fold=1,kind="TAP")
    H.save(st,sid,"20261206-160000-1",row,40,3,18,1,[],"tap-long")
    H.save(st,sid,"20261206-160000-1",row,40,24,25,0,[],"reject")
    _,history=H.snapshot(st);state,mask=H.apply(y,history[row["sha"]])
    assert np.all(state[3:19]==1) and np.all(state[24:26]==0)
    assert not np.any(state<0)
    assert [(d["row"],d["label"]) for d in W.review_dots(state,mask,acc,p,prior,p)]==[(12,1),(25,0)]
    H.undo(st,sid);_,history=H.snapshot(st);state,mask=H.apply(y,history[row["sha"]])
    assert np.all(state[24:26]==-1)

def test_all_existing_tap_labels_visible_with_separate_scores():
    state=np.array([0,1,1,0,-1,-1,0,1,1,0,0],np.int8)
    human=np.array([0,0,0,0,0,0,1,1,1,0,0],bool)
    acc=np.zeros((3,len(state)));acc[0,[2,5,8]]=1
    teacher=np.linspace(.1,.9,len(state));final=np.linspace(.9,.1,len(state))
    dots=W.review_dots(state,human,acc,final,state,np.ones(len(state)),teacher)
    assert [(d["row"],d["label"],d["source"]) for d in dots]==[(2,1,"automatic"),(5,-1,"automatic"),(6,0,"human"),(8,1,"human")]
    assert dots[1]["teacher_score"]==teacher[5]
    assert dots[1]["selflearn_score"]==final[5]
    covered=np.zeros(len(state),bool)
    for d in dots:
        if d["label"]==1:covered[d["lo"]:d["hi"]+1]=True
    assert np.array_equal(covered,state==1)
    old=W.review_dots(state,human,acc,final,state,np.ones(len(state)))
    assert all(d["teacher_score"] is None for d in old)


def test_view_preferences_survive_session_resume_and_do_not_change_labels(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path)
    monkeypatch.setattr(W.Jobs,"start",lambda *a:{"started":"selflearn"})
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        first=c.post("/api/start",json={"name":"Zoom test"}).json()["session"]
        sid=first["id"]
        assert first["view"] is None
        old_revision=st.get("selflearn_review_revision",0)
        for count in (64,1024,0,512):
            r=c.post("/api/view",json={"session_id":sid,"visible_samples":count,"show_channels":True})
            assert r.status_code==200,r.text
            assert r.json()["visible_samples"]==count
        assert c.post("/api/view",json={"session_id":sid,"visible_samples":17}).status_code==422
        # Reopen State as if the server was restarted. No dependency on
        # browser storage, cursor updates, model rounds or review history.
        reopened=H.open_session(E.State(tmp_path),sid)
        assert reopened["view"]=={"visible_samples":512,"show_channels":True}
        assert c.post("/api/start",json={"session_id":sid}).json()["session"]["view"]==reopened["view"]
        assert st.get("selflearn_review_revision",0)==old_revision
        second=H.open_session(st,name="Other session")
        assert second["view"] is None


def test_parallel_claims_and_device_specific_resume_undo(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);run="20261206-170000-1";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    rows=[]
    for sha in ("a"*64,"b"*64):
        rows.append(dict(sha=sha,path=sha+".csv",fold=1,kind="TAP",rows=10,uncertain=3,
                         original_tap=0,tap=0,recovered_tap_rows=0,removed_tap_rows=0))
        y=np.zeros(10,np.int8);y[3:6]=-1
        np.savez(folder/"labels"/(sha+".npz"),original=np.zeros(10,np.int8),state=y)
    E.atomic_json(folder/"manifest.json",rows);E.atomic_json(st.path/"selflearn"/"latest.json",{"run":run,"policy":W.M.POLICY})
    a,b,cid="1"*32,"2"*32,"3"*32
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        sid=c.post("/api/start",json={"name":"Shared","client_id":a}).json()["session"]["id"]
        assert c.post("/api/start",json={"session_id":sid,"client_id":b}).json()["session"]["id"]==sid
        def body(client,**extra):return dict(session_id=sid,client_id=client,run=run,**extra)
        def claim(client,**extra):return c.post("/api/claim",json=body(client,**extra))
        first=claim(a).json()["assignment"];second=claim(b).json()["assignment"]
        assert first["sha"]!=second["sha"]
        assert claim(cid).json()["assignment"] is None
        assert claim(b,sha=first["sha"],automatic=False).status_code==409
        def answer(client,sha,key,decision):
            return c.post("/api/review",json=body(client,sha=sha,row_index=3,lo=3,hi=5,decision=decision,request=key))
        assert answer(b,first["sha"],"blocked",0).status_code==409
        assert answer(a,first["sha"],"a",1).json()["gate"]["uncertain_rows"]==3
        assert answer(b,second["sha"],"b",0).json()["gate"]["ready"]
        assert c.post("/api/start",json={"session_id":sid,"client_id":a}).json()["session"]["cursor"]["sha"]==first["sha"]
        assert c.post("/api/start",json={"session_id":sid,"client_id":b}).json()["session"]["cursor"]["sha"]==second["sha"]
        undo=c.post("/api/undo",json={"session_id":sid,"client_id":a}).json()
        assert undo["cursor"]["sha"]==first["sha"] and undo["gate"]["uncertain_rows"]==3
        assert c.post("/api/heartbeat",json=body(b,sha=second["sha"])).status_code==200
        assert c.post("/api/release",json=body(a,sha=first["sha"])).status_code==200
        assert claim(cid).json()["assignment"]["sha"]==first["sha"]
        assert answer(a,first["sha"],"old",1).status_code==409
        # A crashed client loses its reservation; saved answers are retained.
        with st.connect() as db:db.execute("UPDATE selflearn_lease SET expires=0 WHERE client_id=?",(cid,))
        assert claim(a).json()["assignment"]["sha"]==first["sha"]
        assert answer(a,first["sha"],"a2",1).json()["gate"]["ready"]
        assert c.post("/api/view",json={"session_id":sid,"client_id":a,"visible_samples":512,"show_channels":False}).status_code==200
        assert c.post("/api/view",json={"session_id":sid,"client_id":b,"visible_samples":64,"show_channels":True}).status_code==200
        assert H.open_session(st,sid,client=a)["view"]["visible_samples"]==512
        assert H.open_session(st,sid,client=b)["view"]["visible_samples"]==64


def test_simultaneous_claims_are_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);sid=H.open_session(st,name="Concurrent")["id"]
    run="20261206-170000-2";files=[("a"*64,5),("b"*64,9)]
    clients=["1"*32,"2"*32,"3"*32]
    barrier=Barrier(len(clients))
    def take(client):
        barrier.wait()
        return H.claim(st,sid,client,run,files)
    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        claimed=list(pool.map(take,clients))
    assert {a["sha"] for a in claimed if a}=={sha for sha,_ in files}
    assert sum(a is None for a in claimed)==1
    assert len(H.leases(st,run))==2


def test_auto_label_only_current_file_strict_threshold_and_batch_undo(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);run="20261206-170000-3";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    sha="a"*64;other="b"*64
    rows=[dict(sha=s,path=s+".csv",fold=1,kind="TAP",rows=18,uncertain=8,
        original_tap=0,tap=0,recovered_tap_rows=0,removed_tap_rows=0) for s in (sha,other)]
    state=np.zeros(18,np.int8);state[1:3]=-1;state[5:7]=-1;state[9:11]=-1;state[13:15]=-1
    teacher=np.zeros(18);prob=np.zeros(18)
    teacher[1:3]=.974;prob[1:3]=.998
    teacher[5:7]=.95;prob[5:7]=.99
    teacher[9:11]=.99;prob[9:11]=.95
    teacher[13:15]=.96;prob[13:15]=.97
    ts=np.arange(18)*4+100
    for row in rows:
        np.savez(folder/"labels"/(row["sha"]+".npz"),t=(ts-ts[0]).astype(float),timestamp=ts,
            original=np.zeros(18,np.int8),state=state,certainty=np.zeros(18),
            ml_prob=prob,ml_prob_prev=prob,ml_prob_initial=teacher,disagreed=state<0)
    E.atomic_json(folder/"manifest.json",rows);E.atomic_json(st.path/"selflearn"/"latest.json",{"run":run,"policy":W.M.POLICY})
    monkeypatch.setattr(W.E,"data_path",lambda rel:tmp_path/rel)
    monkeypatch.setattr(W.E,"read_df",lambda path,sha:(pd.DataFrame({"Timestamp":ts}),sha))
    client="1"*32
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        sid=c.post("/api/start",json={"name":"Auto","client_id":client}).json()["session"]["id"]
        body=dict(session_id=sid,client_id=client,run=run,sha=sha)
        assert c.post("/api/claim",json=dict(body,automatic=False)).status_code==200
        assert c.get("/api/plot/"+sha,params={"run":run}).json()["auto_eligible"]==2
        result=c.post("/api/auto-label",json=body)
        assert result.status_code==200,result.text
        q=result.json()
        assert q["dots"]==2 and q["rows"]==4 and q["gate"]["uncertain_rows"]==12
        assert c.post("/api/auto-label",json=body).json()["dots"]==0
        plot=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert plot["state"][1:3]==[1,1] and plot["state"][13:15]==[1,1]
        assert plot["state"][5:7]==[-1,-1] and plot["state"][9:11]==[-1,-1]
        assert not any(plot["human"])
        assert sum(d["auto_accepted"] for d in plot["dots"])==2
        assert c.get("/api/plot/"+other,params={"run":run}).json()["state"]==state.tolist()
        assert not H.snapshot(st)[1]  # auto labels are not permanent human answers
        _,history=H.snapshot(st,run)
        y,h=H.apply(state,history[sha]);assert not h.any() and y[1]==1
        assert c.post("/api/undo",json={"session_id":sid,"client_id":client}).json()["gate"]["uncertain_rows"]==16
        assert c.post("/api/auto-label",json=body).json()["dots"]==2
        manual=dict(body,row_index=1,lo=1,hi=2,decision=0,request="manual-override")
        assert c.post("/api/review",json=manual).status_code==200
        plot=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert plot["state"][1:3]==[0,0] and plot["human"][1:3]==[1,1]
        assert c.post("/api/auto-label",json=body).json()["dots"]==0
        _,history=H.snapshot(st,"20261206-170000-4")
        assert len(history[sha])==1 and not history[sha][0]["auto_batch"]

def test_auto_rule_does_not_accept_human_deferred_or_missing_teacher():
    from event_workstation import selflearn_review as H
    good=dict(label=-1,source="automatic",teacher_score=.974,selflearn_score=.998)
    assert H.eligible_dot(good)
    for patch in (dict(source="human"),dict(source="mixed"),dict(teacher_score=None),
                  dict(teacher_score=.95),dict(selflearn_score=.95),dict(label=1)):
        assert not H.eligible_dot(good|patch)


def test_auto_not_tap_current_file_strict_threshold_and_undo(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);run="20261206-190000-1";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    sha="c"*64;other="d"*64
    rows=[dict(sha=s,path=s+".csv",fold=1,kind="TAP",rows=24,uncertain=10,
        original_tap=0,tap=0,recovered_tap_rows=0,removed_tap_rows=0) for s in (sha,other)]
    state=np.zeros(24,np.int8)
    for a in (1,5,9,13,17):state[a:a+2]=-1
    teacher=np.zeros(24);prob=np.zeros(24)
    for a,x,y in ((1,.02,.03),(5,.50,.01),(9,.01,.50),(13,.49,.48),(17,.98,.99)):
        teacher[a:a+2]=x;prob[a:a+2]=y
    ts=np.arange(24)*4+100
    for row in rows:
        np.savez(folder/"labels"/(row["sha"]+".npz"),t=(ts-ts[0]).astype(float),timestamp=ts,
            original=np.zeros(24,np.int8),state=state,certainty=np.zeros(24),
            ml_prob=prob,ml_prob_prev=prob,ml_prob_initial=teacher,disagreed=state<0)
    E.atomic_json(folder/"manifest.json",rows);E.atomic_json(st.path/"selflearn"/"latest.json",{"run":run,"policy":W.M.POLICY})
    monkeypatch.setattr(W.E,"data_path",lambda rel:tmp_path/rel)
    monkeypatch.setattr(W.E,"read_df",lambda path,sha:(pd.DataFrame({"Timestamp":ts}),sha))
    client="2"*32
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        sid=c.post("/api/start",json={"name":"Auto negative","client_id":client}).json()["session"]["id"]
        body=dict(session_id=sid,client_id=client,run=run,sha=sha)
        assert c.post("/api/claim",json=dict(body,automatic=False)).status_code==200
        before=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert before["auto_not_tap_eligible"]==2 and before["auto_eligible"]==1
        result=c.post("/api/auto-label",json=dict(body,decision=0))
        assert result.status_code==200,result.text
        q=result.json();assert q["dots"]==2 and q["rows"]==4 and q["gate"]["uncertain_rows"]==16
        plot=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert plot["state"][1:3]==[0,0] and plot["state"][13:15]==[0,0]
        for a in (5,9,17):assert plot["state"][a:a+2]==[-1,-1]
        assert not any(plot["human"])
        assert [(d["lo"],d["hi"]) for d in plot["dots"] if d["label"]==0 and d["auto_accepted"]]==[(1,2),(13,14)]
        assert c.get("/api/plot/"+other,params={"run":run}).json()["state"]==state.tolist()
        assert c.post("/api/auto-label",json=dict(body,decision=0)).json()["dots"]==0
        assert c.post("/api/undo",json={"session_id":sid,"client_id":client}).json()["gate"]["uncertain_rows"]==20
        assert c.post("/api/auto-label",json=dict(body,decision=0)).json()["dots"]==2
        assert c.post("/api/review",json=dict(body,row_index=1,lo=1,hi=2,decision=1,request="override-negative")).status_code==200
        after=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert after["state"][1:3]==[1,1] and after["human"][1:3]==[1,1]
        assert c.post("/api/auto-label",json=dict(body,decision=0)).json()["dots"]==0
        assert c.post("/api/auto-label",json=body).json()["dots"]==1
        _,history=H.snapshot(st,"20261206-190000-2")
        assert len(history[sha])==1 and not history[sha][0]["auto_batch"]

def test_auto_not_tap_rule_protects_human_and_excludes_boundaries():
    from event_workstation import selflearn_review as H
    d=dict(label=-1,source="automatic",teacher_score=.49,selflearn_score=.48)
    assert H.eligible_dot(d,0) and not H.eligible_dot(d,1)
    for patch in (dict(teacher_score=.5),dict(selflearn_score=.5),dict(teacher_score=.51),dict(selflearn_score=.51),dict(teacher_score=None),
                  dict(source="human"),dict(source="mixed"),dict(label=0)):
        assert not H.eligible_dot(d|patch,0)


def test_final_training_progress_uses_real_trial_count(tmp_path,monkeypatch):
    from event_workstation import binary_f1 as BF
    st=E.State(tmp_path)
    monkeypatch.setattr(W.Jobs,"status",lambda self:dict(status="running",action="train",started=100))
    stamp="20261206-190000-1";folder=st.path/"students"/stamp;folder.mkdir(parents=True)
    st.set("active_student",stamp)
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        status=c.get("/api/status").json()
        assert status["final_progress"] is None
        assert status["final_config"]["max_model_size_bytes"]==102400
        assert status["final_config"]["min_realistic_size"]==6144
        assert status["final_config"]["total_trials"]==2*BF.TRIALS_PER_FAMILY
        E.atomic_json(folder/"training_status.json",dict(stage="optuna",updated=99,completed=10,total=40))
        assert c.get("/api/status").json()["final_progress"] is None
        E.atomic_json(folder/"training_status.json",dict(stage="optuna",updated=101,completed=13,total=BF.TOTAL_TRIALS,family="LightGBM",best_cv=.95))
        p=c.get("/api/status").json()["final_progress"]
        assert p["completed"]==13 and p["total"]==BF.TOTAL_TRIALS and p["best_cv"]==.95


def test_boundary_review_queue_uses_same_effective_labels_as_plot(tmp_path,monkeypatch):
    from event_workstation import selflearn_review as H
    st=E.State(tmp_path);run="20261208-101000-1";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    sha="e"*64
    y=np.array([0,-1,-1,1,-1,-1,0,-1,-1,-1,0],np.int8)
    a=np.array([.01,.7,.97,.99,.98,.8,.6,.5,.8,.99,.01])
    b=np.array([.01,.6,.96,.99,.97,.7,.5,.4,.7,.98,.01])
    ts=np.arange(len(y))*4+100
    row=dict(sha=sha,path="DATA_TAP/TAP/boundary.csv",fold=1,kind="TAP",rows=len(y))
    np.savez(folder/"labels"/(sha+".npz"),t=(ts-ts[0]).astype(float),timestamp=ts,
        original=np.maximum(y,0),state=y,automatic_state=y,certainty=np.zeros(len(y)),
        ml_prob_initial=a,ml_prob=b,ml_prob_prev=b,disagreed=y<0)
    E.atomic_json(folder/"manifest.json",[row]);E.atomic_json(st.path/"selflearn"/"latest.json",dict(run=run,policy=W.M.POLICY))
    monkeypatch.setattr(W.E,"data_path",lambda rel:tmp_path/rel)
    monkeypatch.setattr(W.E,"read_df",lambda path,sha:(pd.DataFrame({"Timestamp":ts}),sha))
    with TestClient(W.create_app(st,"",no_auth=True)) as c:
        gate=c.get("/api/status").json()["gate"]
        assert gate["boundary_rows"]==3 and gate["boundary_promoted_rows"]==2
        assert gate["review_rows"]==2 and gate["review_regions"]==1 and gate["uncertain_rows"]==5
        assert gate["pending"][0]["first"]==8
        plot=c.get("/api/plot/"+sha,params={"run":run}).json()
        assert plot["tasks"]==[dict(lo=8,hi=9)]
        assert plot["state"]==[0,-1,1,1,1,-1,0,-1,-1,-1,0]
        assert [(d["lo"],d["hi"]) for d in plot["dots"] if d["boundary_ignored"]]==[(1,1),(5,5),(7,7)]
        assert not any(d["auto_eligible"] or d["auto_not_tap_eligible"] for d in plot["dots"] if d["boundary_ignored"])
        sid=c.post("/api/start",json={"name":"Boundary"}).json()["session"]["id"]
        body=dict(session_id=sid,run=run,sha=sha,row_index=5,lo=5,hi=5,decision=0,request="boundary-manual")
        after=c.post("/api/review",json=body).json()["gate"]
        assert after["boundary_rows"]==1 and after["review_rows"]==3
        assert c.post("/api/undo",json={"session_id":sid}).json()["gate"]["boundary_rows"]==3
        assert not H.snapshot(st)[1]
    with np.load(folder/"labels"/(sha+".npz")) as z:assert np.array_equal(z["state"],y)
