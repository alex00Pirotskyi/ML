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
