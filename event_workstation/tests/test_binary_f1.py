"""Binary F1 adapter tests: actual original trainer and contact block rules."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from event_workstation import binary_f1 as BF
from event_workstation import student as S
from event_workstation.engine import State,TS

def test_binary_labels_preserve_weak_contacts_and_human_override(monkeypatch):
    t=np.arange(0,1000,8.)
    ex=np.zeros((len(t),3))
    # Two very short contact blocks. Old regression excluded these by
    # its minimum duration; original binary top_block keeps 3 rows.
    ex[25,0]=.12
    ex[50,0]=.15
    s={"t":t,"ptr":np.zeros(len(t))}
    J=pd.DataFrame([dict(t=t[k],k=k,axis=0,h=ex[k,0],role="weak",y=1) for k in (25,50)])
    base=np.zeros(len(t),np.int8)
    for k in (25,50):
        a,b=TS.top_block(t,ex[:,0],k,ex[k,0],*BF.LABEL_OPTIONS["top"],max_rows=BF.MAX_TAP_ROWS)
        base[a:b+1]=1
    monkeypatch.setattr(TS,"signals",lambda df:s)
    monkeypatch.setattr(TS,"prepare",lambda *a,**kw:{"ex":ex})
    def label(sig,folder,name,opts):
        assert opts["weak"]=="tap" and not opts.get("confirm") and opts["top_max_rows"]==9
        return base.copy(),J,{"taps":2}
    monkeypatch.setattr(TS,"label",label)
    assert BF.LABEL_OPTIONS["top"]==(0.4,50.)
    # Unpromoted score by itself is not a veto of weak / short contacts.
    unanswered=dict(at=t[25],human=None,human_at=None,auto=-1,seed=-1,score=.001)
    df=pd.DataFrame({"Timestamp":t})
    y,_=BF.binary_labels(df,"TAP","soft.csv",[unanswered])
    assert np.array_equal(y,base) and set(np.unique(y))=={0,1}
    automatic=dict(unanswered,auto=0)
    y,_=BF.binary_labels(df,"TAP","soft.csv",[automatic])
    assert not np.any(y[20:35]==1) and np.any(y[20:35]==-1) and np.any(y[45:60]==1)
    neg=dict(unanswered,human=0)
    y,_=BF.binary_labels(df,"TAP","soft.csv",[neg])
    assert not np.any(y[20:35]==1) and np.any(y[45:60]==1)
    unsure=dict(unanswered,human=-1)
    y,_=BF.binary_labels(df,"TAP","soft.csv",[unsure])
    assert np.any(y[20:35]==-1) and np.any(y[45:60]==1)
    human=dict(unanswered,human=1,auto=0)
    y,_=BF.binary_labels(df,"TAP","soft.csv",[human])
    assert np.any(y[20:35]==1)
    # The fixed negative recording protocol wins even over bogus review.
    y,_=BF.binary_labels(df,"FINGER","fist.csv",[human])
    assert np.all(y==0)

def test_f1_adapter_uses_original_builder_and_trainer(tmp_path,monkeypatch):
    T=BF.T
    root=tmp_path/"DATA";root.mkdir()
    transformed=tmp_path/"processed";transformed.mkdir()
    records=[]
    feature_names=["p_core->acc_psd[0][X][1]","p_core->acc_psd[0][Y][1]"]
    # A real canonical file roadmap: reserve fold 0, train 1–3, holdout 4.
    # Raw files need not exist for transformed-file metadata lookup.
    for fold in range(5):
        for category,cls in (("TAP",1),("FINGER",3)):
            name=f"test_{fold}_{category}.csv"
            rel=f"DATA_TAP/{category}/{name}"
            fid=f"{fold}-{category}"
            records.append(dict(file_id=fid,filename=name,fold_id=fold,gesture=category,
                sample_rows=400,recording_id=fid,organized_content_sha256=fid,content_sha256=fid,
                exclude_from_training=False,canonical_file_id=fid,
                destinations=[dict(dataset="DATA_TAP",category=category,class_id=cls,relative_csv_path=rel)]))
            if fold==0:continue
            path=transformed/category/name;path.parent.mkdir(exist_ok=True)
            y=np.tile([0,1],200) if cls==1 else np.zeros(400,dtype=int)
            # Insert unknown samples into training TAP files. They must
            # disappear before fitting or CV, not become negative targets.
            if fold in (1,2,3) and cls==1:y=np.r_[y,[-1,-1,-1]]
            # Identical known class support in each synthetic fold: the test exercises
            # integration, not extrapolation across a shifted histogram boundary.
            pd.DataFrame({feature_names[0]:y*100,feature_names[1]:y*100+3,
                          "state":y,"class_id":cls,"weight":1.}).to_csv(path,index=False)
    roadmap=root/"fold_roadmap_files.json"
    roadmap.write_text(json.dumps(dict(n_folds=5,default_fold_plan="file_level_gesture_aware",
                    identity_review_required={},files=records,summary={},warnings=[])))
    settings={"FOLD_ROADMAP_PATH":roadmap,"FOLD_ROADMAP_DATA_ROOT":root,"TEST_FOLD_ID":4,
              "EXCLUDED_ROADMAP_FOLDS":(0,),"CV_FOLDS":3,"MAX_MODEL_SIZE_BYTES":S.BUDGET,
              "TRAINING_CPU_BUDGET":1,"XGBOOST_OPTUNA_JOBS":1,"XGBOOST_MODEL_THREADS":1,
              "LIGHTGBM_OPTUNA_JOBS":1,"LIGHTGBM_MODEL_THREADS":1,
              "MEMORY_RESERVE_BYTES":1,"OBJECTIVE":"f1","OBJECTIVE_LABEL":"F1"}
    for k,v in settings.items():monkeypatch.setattr(T,k,v)
    # The unmodified search, F1 objective, model fitting and exporter run
    # end-to-end; deterministic starting trial avoids CI random pruning.
    import optuna
    fixed={"preprocessing":"none","n_features":2,"xgb_n_estimators":40,
           "xgb_max_depth":3,"xgb_leaf_budget_fraction":.5,"xgb_learning_rate":.15,
           "xgb_min_child_weight":1.,"xgb_gamma":0.,"xgb_reg_alpha":0.,"xgb_reg_lambda":1.,
           "xgb_subsample":1.,"xgb_colsample_bytree":1.,"xgb_scale_pos_weight":2.,"xgb_max_bin":128}
    monkeypatch.setattr(T,"make_optuna_sampler",lambda *a:optuna.samplers.PartialFixedSampler(fixed,optuna.samplers.RandomSampler(seed=4)))
    selected=T._roadmap_file_selection(transformed)
    assert {x[1] for x in selected}=={1,2,3,4}
    forbidden=transformed/"TAP"/"test_0_TAP.csv";forbidden.write_text("forbidden")
    with pytest.raises(ValueError,match="reserved"):
        T._roadmap_file_selection(transformed)
    forbidden.unlink()
    out=tmp_path/"models";out.mkdir()
    seen=[]
    models,infos,schema=T.optimize_tree_simple("TAP",1,out,data_folder=transformed,
        model_types=("XGBoost",),trials_by_model={"XGBoost":1},csv_workers=1,
        permutation_top_ranks=0,trial_callback=lambda family,trial:seen.append((family,trial.state.name)))
    assert len(models)==len(infos)==1 and seen==[("XGBoost","COMPLETE")]
    assert infos[0]["roadmap_cv_validation_folds"]==[1,2,3]
    assert infos[0]["roadmap_test_fold"]==4 and infos[0]["cv_objective"]=="f1"
    assert infos[0]["cv_f1_score"]>.95 and infos[0]["decision_threshold"]==.85
    assert infos[0]["split_summary"]["train_rows"]==2400
    assert infos[0]["split_summary"]["test_rows"]==800
    report=T.export_to_c_header(models[0],infos[0],out/"TAP_EVENT.h",schema,validate=True)
    assert report["total_static_data_bytes"]<=S.BUDGET
    p=BF.Predictor(models[0]).predict(np.array([[0,3],[100,103]],np.float32))
    assert p[0]<.85<p[1]

def test_frame_counter_same_as_existing_generator(monkeypatch):
    from event_workstation.binary_f1 import B
    import generate_lean8_features as G
    import tap_f1_features as F
    cols=S.RAW
    n=20
    raw=pd.DataFrame(np.ones((n,len(cols)),np.float32)*100,columns=cols)
    raw[G.PSD_NOW[0]]=np.repeat(np.arange(5),4)*20+100
    # Both routes use the same generator frame count and Lean-lite helper.
    frames=G.compute(raw)["lean8_frames"].to_numpy()
    expected=F.lite_rows(raw[cols].to_numpy(np.float32),cols,frames)
    monkeypatch.setenv("TAP_F1_COMPUTE_FRAMES","1")
    actual,names=B.base_fields(raw,"DATA_TAP/TAP/test.csv",True)
    assert names==cols+F.LITE_COLUMNS
    assert np.array_equal(actual[:,-len(F.LITE_COLUMNS):],expected)


@pytest.mark.parametrize("dt",[4.4,1.,8.])
def test_max_nine_contact_rows(dt):
    t=np.arange(100)*dt
    ex=np.ones(len(t))
    for k in (0,1,40,98,99):
        a,b=TS.top_block(t,ex,k,1.,*BF.LABEL_OPTIONS["top"],max_rows=BF.MAX_TAP_ROWS)
        assert a<=k<=b and b-a+1<=9
    a,b=TS.top_block(t,ex,40,1.,*BF.LABEL_OPTIONS["top"],max_rows=9)
    assert b-a+1==min(9,1+int(10//dt)+int(50//dt))
    # A one-row impulse retains the legacy minimum, not nine padded rows.
    ex[:]=0
    ex[40]=1
    a,b=TS.top_block(t,ex,40,1.,*BF.LABEL_OPTIONS["top"],max_rows=9)
    assert b-a+1==3


def test_max_nine_after_overlapping_corrections(monkeypatch):
    t=np.arange(100)*4.4
    ex=np.ones((len(t),3))
    s={"t":t,"ptr":np.zeros(len(t))}
    J=pd.DataFrame([dict(t=t[30],k=30,axis=0,h=1.,role="contact",y=1)])
    base=np.zeros(len(t),np.int8)
    a,b=TS.top_block(t,ex[:,0],30,1.,*BF.LABEL_OPTIONS["top"],max_rows=9)
    base[a:b+1]=1
    monkeypatch.setattr(TS,"signals",lambda df:s)
    monkeypatch.setattr(TS,"prepare",lambda *a,**kw:{"ex":ex})
    monkeypatch.setattr(TS,"label",lambda *a,**kw:(base.copy(),J,{"taps":1}))
    df=pd.DataFrame({"Timestamp":t})
    # A moved human contact and a teacher positive can join the original block.
    events=[dict(at=t[36],human=1,human_at=None,auto=-1),dict(at=t[43],human=None,human_at=None,auto=1)]
    y,counts=BF.binary_labels(df,"TAP","overlap.csv",events)
    edges=np.diff(np.r_[0,(y==1).astype(np.int8),0])
    assert max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1))<=9
    assert counts["overlap_cap_unknown_rows"]>0
    assert y[30]==y[36]==y[43]==1
    assert np.any(y==-1)


def test_final_f1_configuration_preserves_legacy_trial_semantics(monkeypatch):
    from event_workstation import binary_f1 as BF
    from event_workstation import student as S
    from event_workstation import selflearn as M
    import gesture_constants as G
    T=BF.T
    assert BF.MAX_MODEL_SIZE_BYTES==G.MAX_MODEL_SIZE_BYTES==102400
    assert BF.MIN_REALISTIC_SIZE==G.MIN_REALISTIC_SIZE==6144
    assert BF.TRIALS_PER_FAMILY==G.N_TRIALS
    assert BF.TOTAL_TRIALS==2*G.N_TRIALS
    # Register all configuration mutations for rollback by pytest.
    for key in ("EXCLUDED_ROADMAP_FOLDS","TEST_FOLD_ID","CV_FOLDS","MAX_MODEL_SIZE_BYTES",
                "MIN_REALISTIC_SIZE","N_TRIALS","LIGHTGBM_TRIALS","XGBOOST_TRIALS",
                "OBJECTIVE","OBJECTIVE_LABEL","DEFAULT_THRESHOLD","TRAINING_CPU_BUDGET",
                "XGBOOST_OPTUNA_JOBS","LIGHTGBM_OPTUNA_JOBS","XGBOOST_MODEL_THREADS","LIGHTGBM_MODEL_THREADS"):
        monkeypatch.setattr(T,key,getattr(T,key))
    monkeypatch.setattr(BF.B,"TEST_FOLD",BF.B.TEST_FOLD)
    monkeypatch.setenv("TAP_F1_RFE_WORKERS","1")
    monkeypatch.setenv("TAP_F1_COMPUTE_FRAMES","1")
    BF.configure_trainer()
    assert T.MAX_MODEL_SIZE_BYTES==102400 and T.MIN_REALISTIC_SIZE==6144
    assert T.N_TRIALS==T.XGBOOST_TRIALS==T.LIGHTGBM_TRIALS==G.N_TRIALS
    assert T.OBJECTIVE=="f1" and T.DEFAULT_THRESHOLD==.85
    assert T.normalized_model_size(4096)==T.normalized_model_size(6144)
    assert T.normalized_model_size(8192)>T.normalized_model_size(6144)
    assert M.BUDGET==64*1024 and S.BUDGET==14*1024
    row=dict(bytes=100000,passes_caps=True,nominal=dict(by_kind={}),placement=dict(by_kind={}))
    assert S.readiness(row,model_budget=BF.MAX_MODEL_SIZE_BYTES)["checks"]["model_budget"]["passed"]
    assert not S.readiness(row)["checks"]["model_budget"]["passed"]
