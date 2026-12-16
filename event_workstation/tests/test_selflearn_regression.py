import numpy as np
import pytest

from event_workstation import continuous_tap as C
from event_workstation import engine as E
import tap_f1_features as TF


def sample():
    t=1200.+np.arange(420,dtype=np.float64)*8.
    n=len(t);k=240
    seed=np.zeros(n,dtype=np.float32)
    ix=np.arange(k-6,k+7)
    seed[ix]=np.exp(-.5*((ix-k)/2.)**2)
    ids=np.zeros(n,dtype=np.int64)
    ids[k-2:k+3]=1
    state=np.zeros(n,dtype=np.int8)
    state[k-2:k+3]=1
    prob=np.zeros(n,dtype=np.float32)
    prob[k]=.99
    return t,seed,ids,state,prob,k


def test_v10_profile_is_preserved_and_uncertain_boundaries_are_masked():
    t,seed,ids,state,prob,k=sample()
    state[k-3]=-1
    state[k+3]=-1
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,kind="TAP")
    assert y[k]==pytest.approx(1.)
    assert 0<y[k-1]<1
    assert y[k-3]<0 and w[k-3]==0
    assert y[k+3]<0 and w[k+3]==0
    assert y[k-4]==0 and w[k-4]==1
    assert y[100]==0 and w[100]>0
    assert stats["v10_events_retained_by_selflearn"]==1
    assert stats["fractional_rows"]>0


def test_selflearn_rejection_removes_the_entire_v10_profile():
    t,seed,ids,state,prob,k=sample()
    state[:]=0
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,kind="TAP")
    assert not np.any(y>0)
    assert np.all(w[ k-6:k+7 ]>0)
    assert stats["v10_events_rejected_by_selflearn"]==1


def test_entirely_uncertain_v10_event_is_not_relabelled_negative():
    t,seed,ids,state,prob,k=sample()
    state[k-2:k+3]=-1
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,kind="TAP")
    assert np.all(y[k-6:k+7]<0)
    assert np.all(w[k-6:k+7]==0)
    assert stats["v10_events_uncertain"]==1


def test_recovered_selflearn_event_uses_probability_peak_and_temporal_profile():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    state[k-2:k+3]=1
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,kind="TAP")
    assert y[k]==pytest.approx(1.)
    assert 0<y[k-1]<1 and 0<y[k+1]<1
    assert w[k]>0 and stats["selflearn_recovered_events"]==1
    assert stats["unique_trainable_events"]==1


def test_broad_recovered_motion_block_is_left_uncertain():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    state[k-5:k+5]=1
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,kind="TAP")
    assert np.all(y[k-5:k+5]<0)
    assert np.all(w[k-5:k+5]==0)
    assert stats["unanchored_selflearn_positive_runs"]==1


def test_short_auto_batch_acceptance_can_anchor_a_recovered_event():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    state[k]=1
    history=[dict(lo=k,hi=k,decision=1,seq=1,auto_batch=True)]
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,history,kind="TAP")
    assert y[k]==pytest.approx(1.)
    assert w[k]==pytest.approx(1.)
    assert stats["unique_trainable_events"]==1


def test_selflearn_human_yes_overrides_unknown_anchor_only():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    state[k-1:k+2]=-1
    human=np.zeros(len(t),dtype=bool);human[k]=True
    history=[dict(lo=k-1,hi=k+1,decision=1,positive=[(k,k)],seq=1,source="human")]
    y,w,_,_=C.build_selflearn(t,seed,ids,state,prob,history,kind="TAP",human_mask=human)
    assert y[k]==pytest.approx(1.)
    assert w[k]==pytest.approx(3.)
    assert y[k-1]<0 and w[k-1]==0
    assert y[k+1]<0 and w[k+1]==0


def test_human_yes_overrides_known_background_only_inside_review_region():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    history=[dict(lo=k-1,hi=k+1,decision=1,positive=[(k,k)],seq=1,source="human")]
    y,w,_,_=C.build_selflearn(t,seed,ids,state,prob,history,kind="TAP")
    assert y[k]==pytest.approx(1.)
    assert 0<y[k-1]<1 and 0<y[k+1]<1
    assert y[k-2]==0 and w[k-2]==1
    assert y[k+2]==0 and w[k+2]==1


def test_v10_check_no_vetoes_a_v10_event():
    t,seed,ids,state,prob,k=sample()
    checked=[dict(lo=k-2,hi=k+2,decision=0,source="human",weight=3)]
    y,w,_,stats=C.build_selflearn(t,seed,ids,state,prob,v10_check_reviews=checked,kind="TAP")
    assert not np.any(y[k-6:k+7]>0)
    assert np.all(w[k-6:k+7]==3)
    assert stats["v10_check_no"]==1


def test_v10_check_left_out_masks_recovered_profile_not_only_core_rows():
    t,seed,ids,state,prob,k=sample()
    seed[:]=0;ids[:]=0;state[:]=0
    state[k-2:k+3]=1
    checked=[dict(lo=k-2,hi=k+2,decision=-1,source="left_out",weight=1)]
    y,w,_,_=C.build_selflearn(t,seed,ids,state,prob,v10_check_reviews=checked,kind="TAP")
    assert np.all(y[k-6:k+7]<0)
    assert np.all(w[k-6:k+7]==0)


def test_selflearn_human_yes_wins_over_prior_v10_check_no():
    t,seed,ids,state,prob,k=sample()
    human=np.zeros(len(t),dtype=bool);human[k]=True
    checked=[dict(lo=k-2,hi=k+2,decision=0,source="human",weight=3)]
    history=[dict(lo=k,hi=k,decision=1,positive=[(k,k)],seq=2,source="human")]
    y,w,_,_=C.build_selflearn(t,seed,ids,state,prob,history,checked,"TAP",human_mask=human)
    assert y[k]==pytest.approx(1.)
    assert y[k-1]>0 and y[k+1]>0


def test_swipe_remains_a_positive_event_and_negative_categories_stay_zero():
    t,seed,ids,state,prob,k=sample()
    assert "SWIPE" in E.POS
    y,_,_,_=C.build_selflearn(t,seed,ids,state,prob,kind="SWIPE")
    assert y[k]>0
    negative=next(iter(E.NEG))
    yn,wn,_,_=C.build_selflearn(t,seed,ids,np.zeros_like(state),prob,kind=negative)
    assert np.all(yn==0) and np.all(wn==1)


def test_invalid_tri_state_is_rejected():
    t,seed,ids,state,prob,k=sample()
    state[k]=2
    with pytest.raises(ValueError,match="only -1, 0, and 1"):
        C.build_selflearn(t,seed,ids,state,prob,kind="TAP")


def test_strong_and_mid_paths_are_diagnostic_tap_strata():
    assert E.subtype("TAP","DATA/TAP/STRONG/record.csv")=="strong"
    assert E.subtype("TAP","DATA/TAP/MID/record.csv")=="mid"
    assert E.subtype("TAP","DATA/TAP/SOFT/record.csv")=="soft"


def test_strong_and_mid_folders_are_canonical_tap_categories():
    assert TF.tap_category("STRONG","record.csv")=="TAP"
    assert TF.tap_category("MID","record.csv")=="TAP"
    assert TF.tap_category("TAP_STRONG","record.csv")=="TAP"
    assert TF.tap_category("SOFT","record.csv")=="TAP"
    assert TF.tap_category("TAP_SOFT","record.csv")=="TAP"
    assert TF.tap_category("DOUBLE","record.csv")=="TAP"
    assert TF.tap_category("MID","TapOnMotion_record.csv")=="SWIPE"


def test_non_tap_subtype_detection_remains_basename_only():
    assert E.subtype("FINGER","DATA/FIST/record.csv")=="finger"
