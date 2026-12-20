import numpy as np
import pytest
from event_workstation import zones as Z, engine as E

def test_runs_and_missed_impacts():
    t=np.arange(80)*4.4;p=np.zeros(80);y=np.zeros(80,np.int8);acc=np.zeros(80)
    p[10:17]=.9;p[30:34]=.7;acc[[13,31,55]]=1
    candidates=[dict(at=t[k],human=None,human_at=None,seed=-1) for k in (13,31,55)]
    tasks=Z.make_tasks(t,p,y,acc,candidates,[])
    assert {v["source"] for v in tasks}=={"model activation","missed impact"}
    regions=sorted((v["lo"],v["hi"]) for v in tasks)
    assert len(regions)==3 and all(b-a+1==9 for a,b in regions)
    assert all(any(a<=k<=b for a,b in regions) for k in (13,31,55))
    assert all(a2>b1 for (_,b1),(a2,_) in zip(regions,regions[1:]))
    assert all(v["hi"]-v["lo"]+1>0 for v in tasks)
    assert all(b-a+1<=9 for v in tasks for a,b in v["suggested"])
    a,b=regions[0]
    answered=[dict(lo=a,hi=b,decision=0,positive=[])]
    assert all(v["hi"]<a or v["lo"]>b for v in Z.make_tasks(t,p,y,acc,candidates,answered))

def test_exact_zone_labels_and_split():
    y=np.ones(40,np.int8)
    z=[dict(lo=3,hi=25,decision=1,positive=[[5,9],[18,22]]),
       dict(lo=26,hi=30,decision=-1,positive=[])]
    positive,touched=Z.apply(y,z)
    assert positive.sum()==10 and touched.sum()==28
    assert np.all(y[3:5]==0) and np.all(y[10:18]==0) and np.all(y[26:31]==-1)
    assert np.all(y[:3]==1) and np.all(y[31:]==1)
    with pytest.raises(ValueError):Z.validate_windows(0,30,1,[[1,10]])
    with pytest.raises(ValueError):Z.validate_windows(0,30,1,[[1,5],[6,8]])

def test_saved_zone_answer_and_undo(tmp_path):
    import json
    from event_workstation import sessions
    st=E.State(tmp_path);sid=sessions.create(st,"zone test",{})
    sha="a"*64;ident="b"*32
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,"file.csv",1,"TAP","soft","checked",3000,""))
        c.execute("INSERT INTO zone_file VALUES(?,?,?,?,?,?,NULL)",(ident,sid,sha,"round-1-rev-0-1",
            json.dumps([dict(id="10:30",lo=10,hi=30,source="model activation",suggested=[[12,19]])]),0))
    plan=Z.answer(st,sid,ident,"10:30",1,[[12,19]],"req")
    assert plan["remaining"]==0 and st.get("zone_revision")==1
    assert st.get("fit_revision")==0
    assert Z.answer(st,sid,ident,"10:30",1,[[12,19]],"req")["completed"]==1
    with st.connect() as c:assert Z.corrections(c)[sha][0]["positive"]==[[12,19]]
    assert Z.undo(st,sid,ident)["remaining"]==1 and st.get("zone_revision")==2
    with pytest.raises(ValueError,match="Review all"):Z.finish(st,sid,ident)
    Z.answer(st,sid,ident,"10:30",0,[],"req2")
    assert Z.finish(st,sid,ident)["finished"]


def test_zone_mask_and_preserve_explicit_contact():
    y=np.ones(30,np.int8)
    z=[dict(lo=8,hi=16,decision=1,positive=[[8,16]])]
    explicit,mask=Z.apply(y,z)
    Z.protect_positive_windows(y,explicit)
    assert np.all(y[8:17]==1) and y[7]==y[17]==-1
    assert np.array_equal(mask,Z.training_mask(len(y),z))


def test_focus_budget_and_legacy_plan_migration(tmp_path):
    import json
    from event_workstation import sessions
    tasks=[dict(id=f"{i*20}:{i*20+8}",lo=i*20,hi=i*20+8,source="model activation" if i%2 else "missed impact",auc=float(i%17),priority=float(i%17),max_score=.95 if i%2 else .1,suggested=[[i*20,i*20+5]]) for i in range(300)]
    chosen=Z.select_focus(tasks,salt="fixed")
    assert len(chosen)==len(set(chosen))==10
    assert chosen==Z.select_focus(tasks,salt="fixed")
    selected=[v for v in tasks if v["id"] in chosen]
    assert sum(v["source"]=="model activation" for v in selected)>=4
    assert sum(v["source"]=="missed impact" for v in selected)>=4
    st=E.State(tmp_path);sid=sessions.create(st,"large plan",{})
    sha="a"*64;ident="c"*32
    with st.connect() as c:
        c.execute("INSERT INTO rec VALUES(?,?,?,?,?,?,?,?)",(sha,"file.csv",1,"TAP","soft","checked",30000,""))
        c.execute("INSERT INTO zone_file VALUES(?,?,?,?,?,?,NULL)",(ident,sid,sha,"round-1-rev-0-1",json.dumps(tasks),0))
        # Simulate answers saved before upgrading the old all-required plan.
        for v in tasks[:3]:
            c.execute("INSERT INTO zone_review(plan_id,sha,task,lo,hi,decision,positive,request,created) VALUES(?,?,?,?,?,?,?,?,?)",(ident,sha,v["id"],v["lo"],v["hi"],0,"[]",v["id"],0))
    plan=Z.current(st,sid)["plan"]
    assert plan["focus_total"]==10 and plan["remaining"]==7 and plan["optional_remaining"]==290
    assert len(plan["tasks"])==300 and plan["completed"]==3
    focus_ids={v["id"] for v in plan["tasks"] if v["focus"]}
    assert focus_ids=={v["id"] for v in Z.current(E.State(tmp_path),sid)["plan"]["tasks"] if v["focus"]}
    for v in plan["tasks"]:
        if v["focus"] and not v["answer"]:
            Z.answer(st,sid,ident,v["id"],0,[],"new-"+v["id"])
    assert Z.finish(st,sid,ident)["finished"]
    with st.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM zone_review WHERE plan_id=?",(ident,)).fetchone()[0]==10
