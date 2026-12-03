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
