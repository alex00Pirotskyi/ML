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
