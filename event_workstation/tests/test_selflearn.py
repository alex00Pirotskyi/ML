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

def test_stable_scores_have_no_fixed_sample_limit():
    for n in (1,2,9,13,20,37):
        y=np.zeros(n,np.int8);p=np.full(n,.98)
        state,cert=M.resolve(y,p,p,M.disagreement(y,p))
        assert np.all(state==1) and np.allclose(cert,.98)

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


def test_prepare_reuses_relative_cache_and_preserves_timestamp(tmp_path,monkeypatch):
    import pandas as pd
    from event_workstation import engine as E
    st=E.State(tmp_path)
    sha="a"*64
    row=dict(sha=sha,path="DATA_TAP/TAP/example.csv",fold=1,kind="TAP",subtype="soft")
    ts=np.array([123456,123460,123465],np.int64)
    df=pd.DataFrame({"Timestamp":ts})
    monkeypatch.setattr(M.E,"data_path",lambda path:tmp_path/"example.csv")
    monkeypatch.setattr(M.E,"read_df",lambda path,sha:(df,sha))
    monkeypatch.setattr(M.BF.B,"labels",lambda *a:(np.array([0,1,0],np.int8),{}))
    monkeypatch.setattr(M.BF,"feature_matrix",lambda *a:np.zeros((3,2),np.float32))
    monkeypatch.setattr(M.BF.B.AUG,"draw",lambda *a:None)
    cache=tmp_path/"cache";cache.mkdir()
    a=M.prepare(st,row,["a","b"],cache)
    assert np.array_equal(a["t"],[0,4,9]) and np.array_equal(a["ts"],ts)
    monkeypatch.setattr(M.BF,"feature_matrix",lambda *a:(_ for _ in ()).throw(AssertionError("cache not reused")))
    b=M.prepare(st,row,["a","b"],cache)
    assert a["feature"]==b["feature"]
    folder=tmp_path/"export";folder.mkdir();(folder/"labels").mkdir()
    M.save_labels(folder,b,b["y"],np.ones(3),np.ones(3),np.ones(3),np.zeros(3,bool))
    with np.load(folder/"labels"/(sha+".npz")) as z:
        assert np.array_equal(z["timestamp"],ts)
        assert np.array_equal(z["t"],[0,4,9])

def test_complete_nested_selflearn_and_untouched_validation(tmp_path,monkeypatch):
    from event_workstation import engine as E
    st=E.State(tmp_path)
    rows=[]
    for fold in (1,2,3,4):
        for kind in ("TAP","FINGER"):
            sha=f"{fold*10+(kind=='TAP'):064x}"
            rows.append(dict(sha=sha,path=f"DATA_TAP/{kind}/{sha}.csv",fold=fold,kind=kind,subtype="soft" if kind=="TAP" else "finger"))
    seen=[];reused=[]
    def prepare(st,row,names,cache,baseline=None):
        seen.append(row["fold"]);reused.append(baseline is not None)
        t=np.arange(600)*4.4
        y=np.zeros(600,np.int8)
        if row["kind"]=="TAP":
            for k in range(100,550,30):y[k:k+6]=1
        if baseline is not None:assert np.array_equal(y,baseline)
        rng=np.random.default_rng(int(row["sha"],16))
        x=np.column_stack((y*10+rng.normal(0,.1,len(y)),rng.normal(0,1,len(y)))).astype(np.float32)
        path=cache/(row["sha"]+".npz")
        np.savez(path,t=t,x=x,aug=x)
        return dict(row=row,feature=path,y=y,t=t,ts=t.astype(np.int64)+123456)
    monkeypatch.setattr(M,"_records",lambda st:rows)
    monkeypatch.setattr(M,"prepare",prepare)
    monkeypatch.setattr(M.BF.B.F,"legacy_model_inputs",lambda:["x","y"])
    monkeypatch.setattr(M.R,"snapshot",lambda st:(1,0,0,0,[],{}))
    monkeypatch.setattr(M.S,"threads",lambda:1)
    report=M.run(st,rounds=2)
    assert seen[:6]==[1,1,2,2,3,3] and seen[6:]==[4,4]
    assert report["files"]==8 and len(report["folds"])==6
    assert report["totals"]["rows"]==3600
    assert report["validation"]["selflearn"]["rows"]["n"]==1200
    assert M.status(st)["progress"]["stage"]=="complete"
    from pathlib import Path
    for row in rows:
        with np.load(Path(report["folder"])/"labels"/(row["sha"]+".npz")) as z:
            if row["fold"]==4:assert np.array_equal(z["state"],z["original"])
            if row["kind"]=="FINGER":assert np.all(z["state"]==0)

    # A second cycle must consume the partially resolved labels, not run
    # V10 again. Introduce a correction and leave another region unknown.
    from event_workstation import selflearn_review as H
    from event_workstation import binary_f1 as BF
    import pytest
    session=H.open_session(st,name="round test")["id"]
    chosen=next(r for r in rows if r["fold"]==1 and r["kind"]=="TAP")
    # Force an unresolved automatic region in the saved synthetic result.
    # It must enter the next round as -1, not as an original V10 label.
    artifact=Path(report["folder"])/"labels"/(chosen["sha"]+".npz")
    with np.load(artifact,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    arrays["state"][70:73]=-1;arrays["automatic_state"][70:73]=-1
    np.savez(artifact,**arrays)
    H.save(st,session,report["run"],chosen,600,50,52,1,[[50,52]],"new-contact")
    gate=M.review_state(st)
    assert gate["uncertain_rows"]>=3
    with pytest.raises(RuntimeError,match="uncertain"):
        BF.train(st,{"selflearn":True})
    second=M.run(st,rounds=2)
    assert second["input_uncertain_rows"]==gate["uncertain_rows"]
    assert second["cycle"]==2 and second["parent_run"]==report["run"]
    assert reused==[False]*8+[True]*8
    with np.load(Path(second["folder"])/"labels"/(chosen["sha"]+".npz")) as z:
        assert np.all(z["original"][50:53]==0)
        assert np.all(z["input_state"][50:53]==1)
        assert np.all(z["state"][50:53]==1)
        assert np.all(z["automatic_state"][50:53]==arrays["automatic_state"][50:53])
        assert np.all(z["input_state"][70:73]==-1)


def test_carried_unknowns_resolve_only_with_consistent_support():
    y=np.full(6,-1,np.int8)
    a=np.array([.99,.01,.80,.99,.01,.06])
    b=np.array([.92,.04,.98,.05,.99,.01])
    state,certainty=M.resolve(y,a,b,np.zeros(6,bool))
    assert state.tolist()==[1,0,-1,-1,-1,-1]
    assert np.allclose(certainty[:2],[.92,.96])
    assert np.all(certainty[2:]==0)

def test_training_pool_excludes_unknowns_even_with_human_defer(tmp_path,monkeypatch):
    y=np.array([0,1,-1,0,1,-1,0],np.int8)
    x=np.arange(len(y),dtype=np.float32).reshape(-1,1)
    path=tmp_path/"feature.npz";np.savez(path,x=x,aug=x)
    item=dict(row=dict(kind="TAP",path="example.csv"),y=y,t=np.arange(len(y))*4.4,feature=path,
              human=[dict(lo=5,hi=5,decision=-1,positive=[])])
    monkeypatch.setattr(M.BF.B,"thin_tap_rows",lambda y,kind,share:y.copy())
    pool=M.training_pool([item])
    assert pool["y"].tolist()==[0,1,0,1,0]
    assert pool["nominal"][:,0].tolist()==[0,1,3,4,6]
    assert not pool["locked"].any()


def test_partial_export_preserves_unknown_and_human_labels(tmp_path,monkeypatch):
    import pytest
    from types import SimpleNamespace
    from event_workstation import engine as E, selflearn_review as H
    st=E.State(tmp_path);run="20261206-210000-1";folder=st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    rows=[];records=[]
    for fold in (1,2,3,4):
        raw=(f"recording-{fold}").encode();sha=E.digest(raw);path=f"DATA_TAP/TAP/f{fold}.csv"
        source=tmp_path/path;source.parent.mkdir(parents=True,exist_ok=True);source.write_bytes(raw)
        y=np.array([0,1,-1,-1,0],np.int8) if fold!=4 else np.array([0,1,0,0,0],np.int8)
        original=np.array([0,1,0,0,0],np.int8)
        row=dict(sha=sha,path=path,fold=fold,kind="TAP",rows=5,validation_original=fold==4)
        rows.append(row);records.append((SimpleNamespace(category="TAP",rel=path),row))
        np.savez(folder/"labels"/(sha+".npz"),original=original,state=y,automatic_state=y)
    E.atomic_json(folder/"manifest.json",rows)
    E.atomic_json(st.path/"selflearn"/"latest.json",dict(run=run,policy=M.POLICY,files=4))
    monkeypatch.setattr(E,"data_path",lambda rel:tmp_path/rel)
    monkeypatch.setattr(M.BF.B,"_rel",lambda rec:rec.rel)
    sid=H.open_session(st,name="Partial")["id"]
    H.save(st,sid,run,rows[0],5,2,2,1,[],"one")
    output=tmp_path/"labels"
    with pytest.raises(RuntimeError,match="uncertain"):M.copy_labels(st,records,output)
    latest,report=M.copy_labels(st,records,output,allow_unresolved=True)
    assert latest["label_revision"]==1
    assert np.load(output/"TAP"/"f1.csv.npy").tolist()==[0,1,1,-1,0]
    assert np.load(output/"TAP"/"f1.csv.zone.npy").tolist()==[False,False,True,False,False]
    assert np.load(output/"TAP"/"f4.csv.npy").tolist()==[0,1,0,0,0]
    assert sum(v["uncertain"] for v in report)==5
    assert sum(v["human_resolved"] for v in report)==1
    assert M.review_state(st)["uncertain_rows"]==5
    with np.load(folder/"labels"/(rows[0]["sha"]+".npz")) as z:
        assert z["state"].tolist()==[0,1,-1,-1,0]


def test_boundary_refinement_only_consensus_shoulders_and_no_fixed_width():
    from event_workstation import selflearn_review as H
    # Two score lobes; the right-hand rise remains a possible separate TAP.
    y=np.array([0,-1,-1,1,-1,-1,0,-1,-1,-1,0],np.int8)
    a=np.array([.01,.7,.97,.99,.98,.8,.6,.5,.8,.99,.01])
    b=np.array([.01,.6,.96,.99,.97,.7,.5,.4,.7,.98,.01])
    human=np.zeros(len(y),bool)
    out,ignored,promoted=H.refine_boundaries(y,human,a,b)
    assert out.tolist()==[0,-1,1,1,1,-1,0,-1,-1,-1,0]
    assert np.flatnonzero(ignored).tolist()==[1,5,7]
    assert np.flatnonzero(promoted).tolist()==[2,4]
    assert y[2]==-1 and y[4]==-1
    human[5]=True
    out,ignored,promoted=H.refine_boundaries(y,human,a,b)
    assert not ignored[5] and not ignored[7] and out[5]==-1
    out,ignored,promoted=H.refine_boundaries(y,human,None,b)
    assert np.array_equal(out,y) and not ignored.any() and not promoted.any()
    # No fixed duration: a descending score lobe can have arbitrary width.
    n=80;z=np.full(n,-1,np.int8);z[0]=1
    p=np.linspace(.999,.1,n)
    out,ignored,promoted=H.refine_boundaries(z,np.zeros(n,bool),p,p)
    assert np.array_equal(out[1:]==1,p[1:]>.95)
    assert ignored.sum()+promoted.sum()==n-1

def test_boundary_refinement_does_not_cross_human_or_separate_model_peak():
    from event_workstation import selflearn_review as H
    y=np.array([1,-1,-1,-1,-1,-1],np.int8)
    a=np.array([.99,.98,.9,.8,.7,.6]);b=np.array([.99,.97,.85,.86,.7,.6])
    h=np.zeros(len(y),bool)
    out,ignored,promoted=H.refine_boundaries(y,h,a,b)
    assert promoted.tolist()==[False,True,False,False,False,False]
    # A one-percentage-point rise is ordinary score jitter, not a new TAP.
    assert ignored.tolist()==[False,False,True,True,True,True]
    h[1]=True
    out,ignored,promoted=H.refine_boundaries(y,h,a,b)
    assert not ignored.any() and not promoted.any()



def test_boundary_refinement_handles_jitter_and_offset_model_peaks():
    from event_workstation import selflearn_review as H
    # The two models never both exceed .95 on the established TAP,
    # but support it at different rows. All its noisy shoulders can
    # be skipped without declaring them positive or negative.
    y=np.array([0,-1,0,-1,1,1,-1,-1,0,-1,0,-1],np.int8)
    a=np.array([.01,.40,.50,.48,.94,.65,.60,.62,.45,.25,.04,.70])
    b=np.array([.01,.42,.49,.54,.66,.93,.73,.76,.50,.28,.04,.75])
    out,ignored,promoted=H.refine_boundaries(y,np.zeros(len(y),bool),a,b)
    assert np.array_equal(out,y)
    assert np.flatnonzero(ignored).tolist()==[1,3,6,7,9]
    assert not promoted.any()
    # The next lobe after low-score background stays actionable.
    assert not ignored[11]


def test_boundary_refinement_rewinds_gradual_second_peak_in_both_directions():
    from event_workstation import selflearn_review as H
    y=np.array([1,-1,-1,0,-1,-1,-1,-1,-1],np.int8)
    a=np.array([.99,.9,.7,.35,.30,.34,.40,.49,.95])
    b=np.array([.99,.91,.73,.38,.31,.35,.42,.50,.97])
    for reverse in (False,True):
        idx=slice(None,None,-1 if reverse else 1)
        out,ignored,promoted=H.refine_boundaries(y[idx],np.zeros(len(y),bool),a[idx],b[idx])
        assert np.array_equal(out[idx],y)
        # The .34/.35 sample begins the new rise, even though it
        # was below the rebound threshold when first encountered.
        assert np.flatnonzero(ignored[idx]).tolist()==[1,2,4]
        assert not promoted.any()


def test_boundary_refinement_preserves_one_model_second_peak_and_human_deferral():
    from event_workstation import selflearn_review as H
    y=np.array([1,-1,-1,-1,-1,-1,-1],np.int8)
    a=np.array([.99,.97,.80,.40,.45,.57,.65])
    b=np.array([.99,.98,.83,.45,.42,.40,.38])
    h=np.zeros(len(y),bool)
    out,ignored,promoted=H.refine_boundaries(y,h,a,b)
    assert np.flatnonzero(promoted).tolist()==[1]
    assert np.flatnonzero(ignored).tolist()==[2,3]
    assert out[4:].tolist()==[-1,-1,-1]
    h[2]=True
    out,ignored,promoted=H.refine_boundaries(y,h,a,b)
    assert promoted[1] and not ignored.any() and out[2]==-1
    # A human-confirmed green event can also anchor uncertain shoulders
    # when both models are weak; they still cannot promote such rows.
    y=np.array([1,-1,-1],np.int8);p=np.array([.45,.35,.25])
    out,ignored,promoted=H.refine_boundaries(y,np.array([True,False,False]),p,p)
    assert ignored.tolist()==[False,True,True] and not promoted.any()
    out,ignored,promoted=H.refine_boundaries(y,np.zeros(3,bool),p,p)
    assert not ignored.any() and not promoted.any()


def test_v10_wl_free_motion_policy(tmp_path):
    import pandas as pd
    from event_workstation import selflearn_review as H
    B=M.BF.B
    rel="DATA_TAP/TAP/user_Tap_On_Motion.csv"
    sha="a"*64
    df=pd.DataFrame({"Timestamp":[10,14,19],"PointerState":[0,1,0],
        "class_id":[1,1,1],"p_core->wl[CH1]":[10,20,30],
        "p_core->wl_head[CH2]":[4,5,6],"p_core->cload_lite[CH1]":[1,2,3],
        "p_core->emg_psd[0][CH1][0]":[100,200,300]})
    src=tmp_path/"original.csv";df.to_csv(src,index=False);before=src.read_bytes()
    copy,clean=B.no_wl_copy(df,rel,sha,tmp_path/"DATA_TAP_NO_WL")
    assert copy.parent.name=="SWIPE"
    assert src.read_bytes()==before
    pd.testing.assert_frame_equal(pd.read_csv(copy),clean)
    assert list(clean.columns)==["Timestamp","PointerState","class_id","p_core->emg_psd[0][CH1][0]"]
    row=M.effective_record(dict(path=rel,kind="TAP",sha=sha,fold=3))
    assert (row["kind"],row["source_kind"],row["fold"],row["sha"])==("SWIPE","TAP",3,sha)
    assert B.F.tap_category("TAP","user_Soft_Tap.csv")=="TAP"
    assert B.F.tap_category("ARM","user_TapOnArm.csv")=="ARM"
    y=np.zeros(3,np.int8);p=np.array([.96,.98,.99])
    normal,_=M.resolve(y,p,p,M.disagreement(y,p))
    strict,_=M.resolve(y,p,p,M.disagreement(y,p),strict=True)
    assert normal.tolist()==[1,1,1] and strict.tolist()==[-1,-1,1]
    dot=dict(state=-1,teacher=.97,selflearn=.97)
    # Exercise the exact strict promotion path rather than change normal TAP rules.
    state=np.array([0,1,-1],np.int8)
    scores=np.array([.1,.99,.97])
    _,_,promoted=H.refine_boundaries(state,np.zeros(3,bool),scores,scores,strict=True)
    assert not promoted.any()
