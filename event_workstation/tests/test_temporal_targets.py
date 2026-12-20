import numpy as np
import pytest

from event_workstation import temporal_targets as T, log_cadence as LC
from event_workstation import student as S
from event_workstation import tap_score_v2 as V
from event_workstation.engine import State, atomic_json


def sample(n=160, dt=4.4):
    t = 1200. + np.arange(n)*dt
    baseline = np.zeros(n, np.int8)
    score = np.full(n, .05)
    signals = {"ptr": np.zeros(n, np.int8)}
    p = {"ex": np.zeros((n, 3)), "exE": np.zeros((n, 3, 5))}
    return t, baseline, score, signals, p


def review(k, d=1, seq=1, hi=None):
    return dict(lo=k, hi=k if hi is None else hi, decision=d, seq=seq)


def build(t, b, s, signals, p, reviews=(), kind="TAP", events=(), wide=False):
    return T.build(t, b, s, reviews, kind, signals, p, events, wide)


def test_single_sample_impact_and_weak_yes_produce_causal_four_row_targets():
    t,b,s,signals,p = sample()
    p["ex"][50,0] = 2.
    s[50] = .99
    # Second human-confirmed soft event is below any ACC gate and the OOF
    # score is weak. Neither can veto the human's exact anchor.
    y,w,trace,c = build(t,b,s,signals,p,[review(50),review(90,seq=2)])
    assert c["human_yes"] == c["human_v2_usable"] == 2
    assert c["unique_trainable_events"] == 2
    assert np.all(y[50:54] == 1.) and np.all(y[90:94] == 1.)
    assert np.all(y[46:50] != 1.)
    assert np.all(w[y == 1] == 3.)
    assert np.all(w[y < 0] == 0.)


def test_integer_4_5ms_jitter_passes_and_true_gap_keeps_only_observed_rows():
    t,b,s,signals,p = sample()
    t = np.rint(t)
    y,w,_,c = build(t,b,s,signals,p,[review(50)])
    assert c["human_v2_usable"] == c["human_v2_full_proxy_core"] == 1
    assert np.all(y[50:54] == 1)
    t[52:] += 100
    y,w,trace,c = build(t,b,s,signals,p,[review(50)])
    assert c["human_v2_usable"] == 1
    assert c["human_v2_full_proxy_core"] == 0
    assert c["human_v2_partial"] == 1
    assert trace[0]["reason"] == "partial_observed_readiness"
    assert np.all(y[50:52] == 1)
    assert not (y[52:] > 0).any()


def test_duplicate_teacher_hypothesis_never_erases_human_core():
    t,b,s,signals,p = sample()
    b[49:53]=1;s[49:53]=.99
    events=[dict(kind="TAP",anchor=1,seed=1,at=t[54],id="legacy")]
    y,w,trace,c = build(t,b,s,signals,p,[review(50)],events=events)
    assert c["human_v2_usable"] == 1
    assert np.all(y[50:54] == 1)
    assert c["unique_trainable_events"] == 1


@pytest.mark.parametrize("wide",[False,True])
def test_separate_fast_events_do_not_merge_and_rearm(wide):
    t,b,s,signals,p = sample()
    y,w,trace,c = build(t,b,s,signals,p,[review(50),review(57,seq=2)],wide=wide)
    assert c["unique_trainable_events"] == 2
    assert np.all(y[50:54] == 1) and np.all(y[57:61] == 1)
    assert np.all((y[54:57] >= 0)&(y[54:57] < .5))
    # Only the designed local targets are replayed; unknown is not a
    # supervised zero. This checks the shape, not real-model performance.
    assert len(S.replay(t,np.maximum(y,0))) == 2


def test_silver_requires_corroboration_and_review_has_priority():
    t,b,s,signals,p = sample()
    b[40:44]=1;s[40:44]=.99
    b[60:64]=1;s[60:64]=.20
    s[80]=.999
    b[100:104]=1;s[100:104]=.99
    y,w,trace,c=build(t,b,s,signals,p,[review(100,0)],kind="SWIPE")
    assert np.all(y[40:44]==1)
    assert not (y[60:64]>0).any()
    assert y[80]==-1  # even very confident model-only peak is unknown
    assert y[100]==0
    assert not (y[100:104]>0).any()
    assert c["source:v10_oof_agreement:usable"]==1


def test_unknown_neighbor_does_not_erase_nonoverlapping_yes():
    t,b,s,signals,p=sample()
    y,w,trace,c=build(t,b,s,signals,p,[review(50),review(54,-1,seq=2)])
    assert c["human_v2_usable"]==1
    assert np.all(y[50:54]==1)
    assert y[54]==-1 and w[54]==0


def test_negative_folders_locked_even_with_high_scores():
    t,b,s,signals,p=sample()
    s[:]=1;b[:]=1
    y,w,trace,c=build(t,b,s,signals,p,kind="FINGER")
    assert (y==0).all() and not trace


def test_replay_does_not_reduce_window_on_sparse_logs():
    t=np.arange(1200,2200,10.)
    assert len(S.replay(t,np.ones(len(t))))==0
    t=np.arange(1200,2200,4.4)
    p=np.zeros(len(t));p[20:24]=1.
    assert len(S.replay(t,p))==1


def test_assembly_uses_actual_score_file_and_exact_saved_anchors(tmp_path, monkeypatch):
    st=State(tmp_path)
    sha="a"*64
    sid=V.create_session(st,"V2 integration")["id"]
    run="20261215-123456-abcdef123456"
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",
                  (sha,"tap.csv",1,"TAP","normal","checked",3000,""))
    folder=V.root(st)/"runs"/run
    (folder/"scores").mkdir(parents=True)
    t,b,score,signals,p=sample()
    import pandas as pd
    timestamps=np.rint(t).astype(np.int64)
    df=pd.DataFrame({"Timestamp":timestamps})
    t=timestamps.astype(float)
    signals["t"]=t
    b[75:79]=1;score[75:79]=.99
    np.savez_compressed(folder/"scores"/(sha+".npz"),timestamp=timestamps,
                        baseline=b,score=score)
    atomic_json(folder/"manifest.json",dict(policy=V.POLICY,run=run,session_id=sid,
        recordings=[dict(sha=sha,path="tap.csv",fold=1,kind="TAP",subtype="normal")]))
    monkeypatch.setattr(S,"data_path",lambda path:tmp_path/path)
    monkeypatch.setattr(S,"read_df",lambda path,digest:(df,sha))
    monkeypatch.setattr(S.TS,"signals",lambda _:signals)
    monkeypatch.setattr(S.TS,"prepare",lambda _:p)
    monkeypatch.setattr(S,"features",lambda df,aug=None:np.zeros((len(df),len(S.NAMES)),np.float32))
    monkeypatch.setattr(S.AUG,"draw",lambda name:None)
    X,y,w,info=S.assemble(st,False,{sha:[review(40),review(110,0,seq=2)]},run)
    assert info["target_counts"]["human_v2_usable"]==1
    assert info["target_counts"]["source:v10_oof_agreement:usable"]==1
    assert info["trainable_events"]==2
    assert info["core_rows"]==16 # 2 cores, 4 rows, nominal plus augmented
    assert np.any(y==0) and np.any(y==1)


def test_release_targets_even_when_previous_score_stays_high():
    t,b,s,signals,p=sample()
    s[50:57]=.99
    y,w,_,_=build(t,b,s,signals,p,[review(50)])
    assert np.allclose(y[50:57],[1,1,1,1,.30,.10,0])


def test_no_on_v10_seed_teaches_local_negative_core():
    t,b,s,signals,p=sample()
    b[50:54]=1;s[50:54]=.99
    y,w,_,_=build(t,b,s,signals,p,[review(50,0)])
    assert np.all(y[50:54]==0)
    assert np.all(w[50:54]==3)


def test_sparse_negative_coverage_cannot_pass_caps():
    m={"by_kind":{k:{"minutes":1.,"total_minutes":10.,"observed_fraction":.1,
                     "fp_min":0.} for k in ("finger","fist","hand")}}
    caps={k:1. for k in ("finger","fist","hand","other")}
    penalty,missing=S.violation(m,caps)
    assert penalty>0 and set(missing)=={"finger","fist","hand"}


@pytest.mark.parametrize("period,window",[(4.4,4),(6.4,3),(7.4,2),(9.,2)])
def test_target_width_follows_recorded_cadence(period,window):
    t,b,s,signals,p=sample(dt=period)
    assert LC.estimate(t).window==window
    y,w,trace,c=build(t,b,s,signals,p,[review(50)])
    assert c["human_v2_usable"]==c["human_v2_full_proxy_core"]==1
    assert trace[0]["core_rows"]==window
    assert np.all(y[50:50+window]==1.)
    assert y[50+window]<.5
    assert len(y)==len(t)


def test_realistic_host_delivery_jitter_no_longer_drops_gold():
    t,b,s,signals,p=sample()
    # Model the 1/7/8/14 ms burst delivery seen in archived CSVs.
    dt=np.resize(np.array([1,7,8,14,0,9,12,13],float),len(t)-1)
    t=1200.+np.r_[0.,np.cumsum(dt)]
    reviews=[review(30),review(65,seq=2),review(100,seq=3)]
    y,w,trace,c=build(t,b,s,signals,p,reviews)
    assert c["human_v2_usable"]==c["human_v2_full_proxy_core"]==3
    assert all(y[r["lo"]]==1. for r in reviews)
    assert LC.estimate(t).window==2
    assert c["cadence_window:2"]==1


def test_cadence_proxy_reports_strict_availability_separately():
    t,b,s,signals,p=sample(dt=9.)
    prediction=np.zeros(len(t))
    prediction[50:52]=1.
    assert len(S.replay(t,prediction))==0
    assert len(S.cadence_replay(t,prediction))==1
    class Model:
        def predict(self,x):return x[:,0]
    rec=dict(t=t,X=prediction[:,None],stress=prediction[:,None],
             kind="TAP",subtype="normal",refs=[t[50]],like=[])
    m=S.metrics(Model(),[rec],"nominal",cadence_proxy=True)
    assert m["recall"]==m["four_fraction"]==1.
    assert m["strict_four_observed_availability"]==0.
    assert m["strict_four_observed_fraction"]==0.
    assert m["strict_four_given_available"] is None
    assert m["four_metric_mode"]=="cadence_adjusted_observed_proxy"


def test_cadence_proxy_resets_on_large_gap():
    t,b,s,signals,p=sample(dt=9.)
    t[51:]+=100.
    prediction=np.zeros(len(t))
    prediction[50:52]=1.
    assert len(S.cadence_replay(t,prediction))==0
