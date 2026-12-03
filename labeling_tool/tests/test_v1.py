import gzip
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from labeling_tool.server.core import ACC,EMG,candidates,digest,fold_for
from labeling_tool.server.store import Store
from labeling_tool.server.main import create_app

def fixture(tmp_path,kind="TAP",off=None,want_holdout=False):
    root=tmp_path/"DATA_TAP"
    folder=root/kind
    folder.mkdir(parents=True,exist_ok=True)
    t=np.arange(0,1200,5.)
    d={"Timestamp":t,"PointerState":((t>=400)&(t<450)).astype(int)}
    for group in ACC+EMG:
        for col in group:
            d[col]=200+3000*np.exp(-((t-400)/20)**2)+2500*np.exp(-((t-700)/20)**2)
    if off is not None: d["n_ch_off"]=np.full(len(t),off)
    for i in range(100):
        d["Timestamp"]=t+i*2000
        data=pd.DataFrame(d).to_csv(index=False).encode()
        if (fold_for(digest(data),kind)==0)==want_holdout:
            p=folder/f"{i}.csv.gz"
            p.write_bytes(gzip.compress(data))
            return root,p
    raise AssertionError("could not find fixture fold")

def test_independent_double_peaks():
    t=np.arange(0,500,5.)
    sig=np.zeros((len(t),6))
    sig[:,0]=2*np.exp(-((t-150)/12)**2)+2*np.exp(-((t-200)/12)**2)
    result=candidates(t,sig,{"PointerState":((t>=150)&(t<250)).astype(int)})
    assert len(result)==2 and "pointer" in result[0]["sources"]
    assert "pointer" not in result[1]["sources"]

def test_api_and_export(tmp_path):
    root,p=fixture(tmp_path,off=0)
    store=Store(tmp_path/"state")
    store.scan(root)
    client=TestClient(create_app(store,"a"*32,["https://example.test"]))
    h={"Authorization":"Bearer "+"a"*32}
    assert client.get("/api/progress").status_code==401
    q=client.get("/api/next?session=s",headers=h).json()["candidate"]
    assert q and len(q["trace"]["t"])<=300
    body=dict(candidate_id=q["id"],session="s",request_id="r",answer="unsure")
    assert client.post("/api/answers",headers=h,json=body).status_code==200
    assert client.post("/api/answers",headers=h,json=body).status_code==200
    assert Store(tmp_path/"state").progress()["answered"]==1
    e=client.post("/api/export",headers=h).json()
    rows=(store.state/"exports"/e["version"]/"answers.jsonl").read_text().splitlines()
    assert len(rows)==1 and json.loads(rows[0])["event_label"]==-1
    assert json.loads(rows[0])["fold"]!=0
    assert client.post("/api/answers/undo",headers=h,json={"session":"s"}).status_code==200
    assert store.progress()["answered"]==0
    p.rename(p.with_name("renamed.csv.gz"))
    store.scan(root)
    assert store.progress()["total"]>=2

def test_holdout_disconnect_and_duplicate(tmp_path):
    root,p=fixture(tmp_path,want_holdout=True)
    fixture(tmp_path,kind="FINGER",off=2)
    store=Store(tmp_path/"state")
    store.scan(root)
    assert store.progress()["total"]==0
    assert store.next("s") is None
    assert store.export()["count"]==0

def test_duplicate_conflict(tmp_path):
    root,p=fixture(tmp_path)
    store=Store(tmp_path/"state")
    store.scan(root)
    assert store.progress()["total"]>0
    other=root/"FINGER"
    other.mkdir()
    (other/p.name).write_bytes(p.read_bytes())
    store.scan(root)
    assert store.progress()["total"]==0
