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
        assert c.post("/api/start").status_code==200
        assert jobs==[("selflearn",{"rounds":3})]
        assert c.get("/api/sessions").status_code==404
        assert c.post("/api/train",json={}).status_code==404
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
        assert q["t"]==[0.,4.,9.,13.] and len(q["acc"])==3 and len(q["emg"])==3
        assert c.get("/api/plot/"+other,params={"run":run}).status_code==409
