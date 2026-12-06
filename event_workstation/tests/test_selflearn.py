import numpy as np
from event_workstation import selflearn as M

def test_disagreement_and_locked_negatives():
    y=np.array([0,0,0,1,1,1],np.int8)
    p=np.array([0,.5,.51,0,.05,.06])
    assert M.disagreement(y,p).tolist()==[False,False,True,True,True,False]
    assert not M.disagreement(y,p,locked=True).any()

def test_resolve_recover_remove_and_leave_ambiguous():
    y=np.zeros(40,np.int8);y[12:17]=1;y[22:26]=1
    a=np.zeros(40);b=np.zeros(40)
    a[2:7]=b[2:7]=.97
    a[22:26]=b[22:26]=.01
    a[12:17]=b[12:17]=.95;a[12]=b[12]=.01
    a[32:35]=.8;b[32:35]=.98
    ever=M.disagreement(y,a)|M.disagreement(y,b)
    final,certainty=M.resolve(y,a,b,ever)
    assert np.all(final[2:7]==1) and np.all(final[22:26]==0)
    assert final[12]==-1 and np.all(final[13:17]==1)
    assert np.all(final[32:35]==-1) and certainty[32]==0
    assert np.allclose(certainty[2:7],.97)
    locked,cert=M.resolve(y,a,b,ever,locked=True)
    assert not locked.any() and np.all(cert==1)

def test_broad_activation_not_promoted():
    y=np.zeros(20,np.int8);p=np.full(20,.98)
    state,cert=M.resolve(y,p,p,M.disagreement(y,p))
    assert np.all(state==-1) and not cert.any()

def test_clean_pair_does_not_train_on_peer_predictions(monkeypatch):
    a=dict(y=np.array([0,1,0]),nominal=np.zeros((3,2)),locked=np.array([False,False,True]))
    b=dict(y=np.array([0,1,0]),nominal=np.ones((3,2)),locked=np.array([False,False,True]))
    masks=[np.ones(3,bool),np.ones(3,bool)]
    called=[]
    def fit(p,m):
        called.append(p[0]);return p[0],100
    monkeypatch.setattr(M,"fit",fit)
    monkeypatch.setattr(M,"predict",lambda model,x:np.array([.99,.01,.99]))
    out=M.clean_pair([a,b],masks)
    assert called[0] is a and called[1] is b
    assert out[0].tolist()==out[1].tolist()==[False,False,True]
    assert a["y"].tolist()==[0,1,0] and b["y"].tolist()==[0,1,0]
