import numpy as np
from event_workstation import reference64 as R, engine as E
from event_workstation.web import create_app
from fastapi.testclient import TestClient

def test_row_confusion_excludes_unknown():
    c=R.confusion([1,1,0,0,-1],[True,False,True,False,True])
    assert c==dict(tp=1,tn=1,fp=1,fn=1)
    assert R.summarize(c)["f1"]==.5

def test_reviewed_event_confusion_one_click_and_warmup():
    t=np.arange(0,4000,4.4)
    reviews=[dict(at=1500,human=1,human_at=None),dict(at=2000,human=1,human_at=None),
             dict(at=1510,human=0,human_at=None),dict(at=2700,human=0,human_at=None),
             dict(at=3000,human=0,human_at=None),dict(at=600,human=1,human_at=None),
             dict(at=3300,human=-1,human_at=None)]
    assert R.reviewed_event_confusion(t,[1510,2700],reviews)==dict(tp=1,tn=2,fp=1,fn=1)

def test_reference_status_and_budget(tmp_path):
    st=E.State(tmp_path)
    assert R.status(st)["latest"] is None
    assert R.BF.T.worst_case_tree_payload_bytes("LightGBM",R.N_TREES,R.N_LEAVES)<=R.BUDGET
    with TestClient(create_app(st,"",False,no_auth=True)) as client:
        assert client.get("/api/status").json()["reference64"]["budget_bytes"]==65536
        assert client.post("/api/reference64").status_code==409


def test_reference_refresh_real_three_fold_fit(tmp_path,monkeypatch):
    st=E.State(tmp_path)
    st.set("round",1)
    t=np.arange(600)*4.4
    seen=[]
    with st.connect() as c:
        for fold in (0,1,2,3,4):
            for k,kind in enumerate(("TAP","FINGER")):
                sha=f"{10*fold+k+100:064x}"
                c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",
                          (sha,f"DATA_TAP/{kind}/{sha}.csv",fold,kind,"soft" if k==0 else "finger","checked",float(t[-1]),""))
                if kind=="TAP" and fold in (1,2,3):
                    for i,(at,label) in enumerate(((1500.,1),(2000.,0))):
                        ident=f"{1000+10*fold+i:064x}"
                        c.execute("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (ident,sha,at,"other","jolt","",1,-1,0,b"f"))
                        c.execute("INSERT INTO review(event_id,decision,evidence,created,request) VALUES(?,?,?,?,?)",
                                  (ident,label,1,0,ident))
    def prepare(row,reviews,cache,names):
        seen.append(row["fold"])
        y=np.zeros(len(t),np.int8)
        if row["kind"]=="TAP":y[320:365]=1
        rng=np.random.default_rng(10*row["fold"]+(row["kind"]=="TAP"))
        x=np.column_stack((y*10+rng.normal(0,.1,len(t)),rng.normal(0,1,len(t)))).astype(np.float32)
        path=cache/(row["sha"]+".npz")
        np.savez(path,t=t,x=x,aug=x)
        return path,y
    monkeypatch.setattr(R,"_cached_record",prepare)
    monkeypatch.setattr(R.BF.B.F,"legacy_model_inputs",lambda:["x","y"])
    monkeypatch.setattr(R.S,"threads",lambda:1)
    report=R.refresh(st)
    assert set(seen)=={1,2,3}
    assert report["files"]==6 and report["rows"]["n"]==3600
    assert report["reviewed"]["n"]==6 and report["max_bytes"]<=65536
    assert len(report["folds"])==3 and report["negative"]["finger"]["minutes"]>0
    assert R.status(st)["progress"]["stage"]=="complete"
    assert not R.needs_refresh(st)
