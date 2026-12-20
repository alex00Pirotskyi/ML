"""Human review of frozen out-of-fold row-probability activation intervals.

Zone answers are explicit row-index ranges on content-hashed recordings.
The original event reviews remain immutable; precise zone decisions supersede
older point labels only inside the explicitly reviewed range.
"""
from __future__ import annotations
import json
import re
import secrets
import time
from pathlib import Path
import numpy as np

from . import engine as E

THRESHOLD=.5
MAX_TAP_ROWS=9
AUTO_INTERVAL=10
FOCUS_BUDGET=10
FOCUS_POLICY="balanced-active-v1"

def runs(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,dtype=np.int8),0])
    return list(zip(np.flatnonzero(edges==1).tolist(),(np.flatnonzero(edges==-1)-1).tolist()))

def corrections(c):
    """Read immutable-fold human zone corrections within caller's transaction."""
    out={}
    for r in c.execute("""SELECT z.* FROM zone_review z JOIN rec r ON r.sha=z.sha
            WHERE z.undone IS NULL AND r.quality='checked' AND r.fold IN(1,2,3)
            AND r.kind IN('TAP','SWIPE') ORDER BY z.seq"""):
        out.setdefault(r["sha"],[]).append(dict(zone=True,id="zone-"+str(r["seq"]),
            lo=r["lo"],hi=r["hi"],decision=r["decision"],positive=json.loads(r["positive"]),
            audit=False))
    return out

def apply(y,answers):
    """Apply exact human intervals last; return explicit positive mask."""
    positive=np.zeros(len(y),bool)
    touched=np.zeros(len(y),bool)
    for z in answers:
        lo,hi=int(z["lo"]),int(z["hi"])
        if not 0<=lo<=hi<len(y):raise ValueError("Zone indices outside immutable recording")
        val=int(z["decision"])
        if val not in (-1,0,1):raise ValueError("Invalid zone label")
        spans=validate_windows(lo,hi,val,z["positive"])
        y[lo:hi+1]=0 if val==1 else val
        touched[lo:hi+1]=True;positive[lo:hi+1]=False
        for a,b in spans:
            y[a:b+1]=1;positive[a:b+1]=True
    return positive,touched

def training_mask(n,answers):
    mask=np.zeros(n,bool)
    for z in answers:
        lo,hi=int(z["lo"]),int(z["hi"])
        if not 0<=lo<=hi<n:raise ValueError("Zone indices outside immutable recording")
        mask[lo:hi+1]=True
    return mask

def protect_positive_windows(y,explicit):
    # If a legacy positive tail adjoins an explicit contact, remove only
    # the old boundary sample before the generic maximum-run guard.
    for lo,hi in runs(y==1):
        if hi-lo+1<=MAX_TAP_ROWS or not explicit[lo:hi+1].any():continue
        for a,b in runs(explicit[lo:hi+1]):
            a+=lo;b+=lo
            if b-a+1>MAX_TAP_ROWS:raise ValueError("Adjacent reviewed TAPs exceed nine samples")
            if a>lo:y[a-1]=-1
            if b<hi:y[b+1]=-1

def validate_windows(lo,hi,label,windows):
    if label!=1:
        if windows:raise ValueError("Only TAP answers may include positive windows")
        return []
    if not windows:raise ValueError("Select at least one actual TAP contact window")
    out=[]
    for a,b in sorted(windows):
        if not lo<=a<=b<=hi or not 1<=b-a+1<=MAX_TAP_ROWS:
            raise ValueError("Each TAP window must contain 1–9 samples inside the review zone")
        if out and a<=out[-1][1]+1:raise ValueError("Separate TAP windows with at least one non-TAP sample")
        out.append([int(a),int(b)])
    return out

def task(lo,hi,source,t,p,y,acc):
    peak=lo+int(np.argmax(acc[lo:hi+1]))
    # A suggested contact is intentionally shorter than the full probability
    # region. The reviewer can move, shorten or add independent windows.
    a=max(lo,peak-2);b=min(hi,a+MAX_TAP_ROWS-1)
    a=max(lo,min(a,b-2))
    d=np.minimum(np.maximum(np.diff(t[lo:hi+1],append=t[hi]+4.4),0),4.4)
    area=float(np.sum(np.maximum(p[lo:hi+1]-THRESHOLD,0)*d))
    wrong=float(np.sum((p[lo:hi+1]>=.85)&(y[lo:hi+1]==0)))
    return dict(id=f"{lo}:{hi}",lo=lo,hi=hi,source=source,
                auc=area,max_score=float(np.max(p[lo:hi+1])),
                priority=area+2*wrong+(12 if source=="missed impact" else 0),
                high_disagreement=int(wrong),
                baseline_positive=int(np.sum(y[lo:hi+1]==1)),
                missed_positive=int(np.sum((y[lo:hi+1]==1)&(p[lo:hi+1]<=THRESHOLD))),
                uncertain=int(np.sum((p[lo:hi+1]>.35)&(p[lo:hi+1]<.75))),
                suggested=[[a,b]])

def make_tasks(t,p,y,acc,candidates,answered):
    """All >.5 runs plus independent candidate peaks, including zero scores.

    Covered human-reviewed rows are not asked again automatically. The
    generated tasks are nonoverlapping; no transitive merging of nearby taps.
    """
    t,p,y,acc=map(np.asarray,(t,p,y,acc))
    n=len(t)
    if not n or not(len(p)==len(y)==len(acc)==n):raise ValueError("Mismatched zone data")
    covered=np.zeros(n,bool)
    for z in answered:covered[z["lo"]:z["hi"]+1]=True
    active=p>THRESHOLD
    occupied=covered|active;out=[]
    for lo,hi in runs(active&~covered):
        # Very short activations need neighboring context so the reviewer
        # can restore a missed leading/trailing part of a genuine contact.
        # Never expand into another activation or an already reviewed zone.
        while hi-lo+1<MAX_TAP_ROWS:
            left=lo>0 and not occupied[lo-1]
            right=hi+1<n and not occupied[hi+1]
            if not left and not right:break
            if left and (not right or p[lo-1]>=p[hi+1]):lo-=1;occupied[lo]=True
            else:hi+=1;occupied[hi]=True
        out.append(task(lo,hi,"model activation",t,p,y,acc))
    # One independent hypothesis for each uncovered peak. Prefer strong or
    # reviewed TAP evidence; every newly proposed weak impact can be reached.
    for c in sorted(candidates,key=lambda r:(r["human"]!=1, -int(r["seed"]==1),r["at"])):
        if c["human"]==0:continue
        at=c["human_at"] if c["human"]==1 and c["human_at"] is not None else c["at"]
        k=int(np.argmin(np.abs(t-at)))
        if occupied[k]:continue
        lo=max(0,k-3);hi=min(n-1,k+5)
        while lo<k and occupied[lo:k].any():lo+=1
        while hi>k and occupied[k+1:hi+1].any():hi-=1
        v=task(lo,hi,"missed impact",t,p,y,acc)
        v["contact_evidence"]=int(c["human"]==1)*3+int(c["seed"]==1)*2+int(c.get("role") in ("weak","second","recovered","missing_contact","contact"))
        v["impact_strength"]=float(acc[k])
        out.append(v)
        occupied[lo:hi+1]=True
    return sorted(out,key=lambda z:(-z["priority"],z["lo"]))

def _run_dir(st,run):
    if not isinstance(run,str) or not re.fullmatch(r"round-\d+-rev-\d+-\d+",run):
        raise ValueError("Invalid frozen reference snapshot")
    return st.path/"reference64"/run/"zone_predictions"

def _prediction(st,run,sha):
    if not re.fullmatch(r"[0-9a-f]{64}",sha):raise ValueError("Invalid recording")
    path=_run_dir(st,run)/(sha+".npz")
    if not path.is_file():raise ValueError("Frozen probability snapshot unavailable; refresh reference model")
    with np.load(path,allow_pickle=False) as z:return z["t"],z["p"],z["y"]

def _record(c,sha):
    row=c.execute("""SELECT * FROM rec WHERE sha=? AND quality='checked'
        AND fold IN(1,2,3) AND kind IN('TAP','SWIPE')""",(sha,)).fetchone()
    if not row:raise ValueError("Recording is not in development TAP/SWIPE")
    return dict(row)

def _active(c,sid):
    if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():
        raise ValueError("Unknown session")
    return c.execute("SELECT * FROM zone_file WHERE session_id=? AND finished IS NULL",(sid,)).fetchone()

def select_focus(tasks,answered=(),salt="",budget=FOCUS_BUDGET):
    """Select a bounded, diverse acquisition batch, never change labels.

    Four likely false activations, four independent missed-impact hypotheses,
    two deterministic representative spot checks. Fill empty buckets from the
    rest. Prior completed answers count toward the budget on migration.
    """
    if not tasks:return []
    answered=set(answered)
    picked=[v for v in tasks if v["id"] in answered]
    if len(picked)>=budget:return [v["id"] for v in picked]
    used={v["id"] for v in picked}
    span=max(1,max(v["hi"] for v in tasks)-min(v["lo"] for v in tasks))
    center=lambda v:(v["lo"]+v["hi"])/2
    def diversity(v):
        return min((abs(center(v)-center(w))/span for w in picked),default=1.)
    def choose(pool,score,n):
        pool=[v for v in pool if v["id"] not in used]
        # Normalize within each bucket; nearby repetitive peaks are less
        # useful than similarly ranked examples elsewhere in the recording.
        while pool and n>0 and len(picked)<budget:
            max_score=max(1.,max(float(score(v)) for v in pool))
            v=max(pool,key=lambda v:(.8*float(score(v))/max_score+.2*min(1.,diversity(v)*4),-v["lo"]))
            picked.append(v);used.add(v["id"]);pool.remove(v);n-=1
    activation=[v for v in tasks if v["source"]=="model activation"]
    missed=[v for v in tasks if v["source"]!="model activation"]
    false_score=lambda v:4*v.get("high_disagreement",0)+float(v.get("auc",0))+.1*float(v.get("priority",0))
    miss_score=lambda v:6*v.get("contact_evidence",0)+4*v.get("missed_positive",0)+2*v.get("impact_strength",0)+float(v.get("max_score",0))
    # Existing answers also consume their corresponding bucket allocation.
    n_missed=sum(v["source"]!="model activation" for v in picked)
    n_activation=len(picked)-n_missed
    choose(activation,false_score,max(0,4-n_activation))
    choose(missed,miss_score,max(0,4-n_missed))
    # Spot checks deliberately include high confidence agreements and low
    # confidence impacts. They are assisted checks, not independent audits.
    spot=lambda v:int(E.digest((salt+":"+v["id"]).encode())[:8],16)/0xffffffff
    choose(tasks,spot,2)
    choose(tasks,lambda v:float(v.get("priority",0)),budget-len(picked))
    return [v["id"] for v in picked]

def _view(c,row):
    answers={r["task"]:dict(decision=r["decision"],positive=json.loads(r["positive"]))
             for r in c.execute("SELECT task,decision,positive FROM zone_review WHERE plan_id=? AND undone IS NULL",(row["id"],))}
    tasks=json.loads(row["tasks"])
    # Persist the selected queue once, including on old 300-zone plans.
    # Unanswered optional tasks retain their original status and bounds.
    if tasks and any(v.get("focus_policy")!=FOCUS_POLICY for v in tasks):
        chosen=set(select_focus(tasks,answers,row["sha"]+":"+row["run"]))
        for v in tasks:
            v["focus"]=v["id"] in chosen
            v["focus_policy"]=FOCUS_POLICY
        c.execute("UPDATE zone_file SET tasks=? WHERE id=?",(json.dumps(tasks,allow_nan=False),row["id"]))
    for v in tasks:v["answer"]=answers.get(v["id"])
    rec=_record(c,row["sha"])
    focus=[v for v in tasks if v.get("focus")]
    remaining=sum(v["answer"] is None for v in focus)
    optional_remaining=sum(v["answer"] is None and not v.get("focus") for v in tasks)
    return dict(id=row["id"],sha=row["sha"],run=row["run"],filename=Path(rec["path"]).name,
        kind=rec["subtype"],tasks=tasks,remaining=remaining,focus_total=len(focus),
        focus_completed=len(focus)-remaining,optional_remaining=optional_remaining,
        total_remaining=remaining+optional_remaining,
        completed=sum(v["answer"] is not None for v in tasks))

def _check(st):
    if st.get("final_used"):raise ValueError("Final fold frozen")

def current(st,sid):
    _check(st)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        active=_active(c,sid)
        if active:return dict(plan=_view(c,active))
        from .reference64 import status
        latest=status(st)["latest"]
        run=latest.get("zone_run") if latest else None
        if not run:return dict(plan=None,reason="Waiting for first 64 KiB probability snapshot")
        index_path=_run_dir(st,run)/"index.json"
        if not index_path.exists():return dict(plan=None,reason="Waiting for completed reference snapshot")
        index=json.loads(index_path.read_text())
        blocked={r[0] for r in c.execute("SELECT sha FROM gold_file WHERE finished IS NULL UNION SELECT sha FROM zone_file WHERE finished IS NULL UNION SELECT sha FROM frozen_sample")}
        exposed={r[0] for r in c.execute("SELECT sha FROM gold_exposure")}
        blind={r[0] for r in c.execute("""SELECT DISTINCT e.sha FROM review h JOIN event e ON e.id=h.event_id
               WHERE h.undone IS NULL AND e.audit=1 AND h.evidence=0""")}
        previous={r[0] for r in c.execute("SELECT DISTINCT sha FROM zone_file")}
        finished={r[0] for r in c.execute("SELECT sha FROM zone_file WHERE run=? AND finished IS NOT NULL",(run,))}
        already=corrections(c)
        for x in sorted(index,key=lambda x:(x["sha"] in previous,-x["priority"],x["sha"])):
            sha=x["sha"]
            if sha in blocked or sha in blind or sha in finished:continue
            if sha not in exposed and int(sha[:8],16)%100<15:continue
            rec=_record(c,sha)
            t,p,y=_prediction(st,run,sha)
            s,prepared=E.prepared_recording(rec)
            if not np.array_equal(t,s["t"]):raise ValueError("Frozen prediction timestamps do not match recording")
            cand=[dict(v) for v in c.execute(E.LIGHT+" AND e.sha=? AND e.audit=0 ORDER BY e.at",(sha,))]
            tasks=make_tasks(t,p,y,prepared["ex"].max(1),cand,already.get(sha,[]))
            if not tasks:continue
            ident=secrets.token_hex(16)
            c.execute("INSERT INTO zone_file VALUES(?,?,?,?,?,?,NULL)",
                      (ident,sid,sha,run,json.dumps(tasks,allow_nan=False),time.time()))
            c.execute("INSERT OR IGNORE INTO gold_exposure VALUES(?,?)",(sha,time.time()))
            return dict(plan=_view(c,_active(c,sid)))
    return dict(plan=None,reason="All eligible recordings sampled in this snapshot; refresh the model to continue")

def waveform(st,sid,ident):
    _check(st)
    with st.connect() as c:
        row=_active(c,sid)
        if not row or row["id"]!=ident:raise ValueError("No matching active zone recording")
        rec=_record(c,row["sha"]);run=row["run"]
        answered=corrections(c).get(rec["sha"],[])
        points=[E.event_annotation(r) for r in c.execute(E.LIGHT+" AND e.sha=? AND e.audit=0 ORDER BY e.at",(rec["sha"],))]
    t,p,y=_prediction(st,run,rec["sha"])
    s,prepared=E.prepared_recording(rec)
    if not np.array_equal(t,s["t"]):raise ValueError("Frozen prediction timestamps do not match recording")
    y=y.copy();apply(y,answered)
    return dict(t=t.tolist(),p=np.round(p,5).tolist(),labels=y.tolist(),
        acc=np.round(prepared["ex"],4).T.tolist(),emg=np.round(prepared["exE"].mean(2),4).T.tolist(),
        pointer=s["ptr"].tolist(),beat=s["met"].tolist(),points=points)

def _bump(c):
    E.bump(c,fit=False)
    c.execute("INSERT OR REPLACE INTO meta VALUES('zone_revision',?)",(json.dumps(E.counter(c,"zone_revision")+1),))

def answer(st,sid,ident,task_id,label,windows,request):
    _check(st)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row=_active(c,sid)
        if not row or row["id"]!=ident:raise ValueError("No matching active zone recording")
        old=c.execute("SELECT * FROM zone_review WHERE request=?",(request,)).fetchone()
        if old:
            if old["plan_id"]!=ident or old["task"]!=task_id or old["decision"]!=label or old["undone"] is not None:
                raise ValueError("Review request already used")
            return _view(c,row)
        v=next((v for v in json.loads(row["tasks"]) if v["id"]==task_id),None)
        if not v:raise ValueError("Unknown zone")
        if label not in (-1,0,1):raise ValueError("Invalid decision")
        lo,hi=v["lo"],v["hi"]
        spans=validate_windows(lo,hi,label,windows)
        overlap=c.execute("SELECT 1 FROM zone_review WHERE sha=? AND undone IS NULL AND lo<=? AND hi>=?",
                          (row["sha"],hi,lo)).fetchone()
        if overlap:raise ValueError("Zone already reviewed; undo before changing it")
        if spans:
            # Two independently labeled contacts must not join into one
            # contiguous positive block across adjacent reviewed areas.
            for prior in c.execute("SELECT positive FROM zone_review WHERE sha=? AND undone IS NULL AND decision=1 AND lo<=? AND hi>=?",
                                   (row["sha"],hi+1,lo-1)):
                if any(a<=d+1 and b>=c0-1 for a,b in spans for c0,d in json.loads(prior["positive"])):
                    raise ValueError("Leave a non-TAP sample between adjacent reviewed contact windows")
        c.execute("""INSERT INTO zone_review(plan_id,sha,task,lo,hi,decision,positive,request,created)
                  VALUES(?,?,?,?,?,?,?,?,?)""",(ident,row["sha"],task_id,lo,hi,label,json.dumps(spans),request,time.time()))
        _bump(c)
        c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),sid))
        return _view(c,row)

def add(st,sid,ident,lo,hi):
    _check(st)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row=_active(c,sid)
        if not row or row["id"]!=ident:raise ValueError("No matching active zone recording")
        rec=_record(c,row["sha"]);t,p,y=_prediction(st,row["run"],row["sha"])
        if not 0<=lo<=hi<len(t):raise ValueError("Invalid manual zone")
        tasks=json.loads(row["tasks"])
        if any(v["lo"]<=hi and v["hi"]>=lo for v in tasks):raise ValueError("Manual area overlaps a listed zone; select that zone")
        if c.execute("SELECT 1 FROM zone_review WHERE sha=? AND undone IS NULL AND lo<=? AND hi>=?",(row["sha"],hi,lo)).fetchone():
            raise ValueError("Manual area overlaps a previously reviewed zone")
        _,prepared=E.prepared_recording(rec)
        new_task=task(lo,hi,"manual missed area",t,p,y,prepared["ex"].max(1))
        new_task.update(focus=True,focus_policy=FOCUS_POLICY)
        tasks.insert(0,new_task)
        c.execute("UPDATE zone_file SET tasks=? WHERE id=?",(json.dumps(tasks),ident))
        return _view(c,_active(c,sid))

def undo(st,sid,ident):
    _check(st)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row=_active(c,sid)
        if not row or row["id"]!=ident:raise ValueError("No matching active zone recording")
        last=c.execute("SELECT seq FROM zone_review WHERE plan_id=? AND undone IS NULL ORDER BY seq DESC LIMIT 1",(ident,)).fetchone()
        if last:
            c.execute("UPDATE zone_review SET undone=? WHERE seq=?",(time.time(),last["seq"]))
            _bump(c)
        return _view(c,row)

def finish(st,sid,ident):
    _check(st)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row=_active(c,sid)
        if not row or row["id"]!=ident:raise ValueError("No matching active zone recording")
        if _view(c,row)["remaining"]:raise ValueError("Review all priority zones before moving to the next recording")
        # Closing a sampled recording is not a claim of exhaustive review.
        # The other tasks never become human answers or new training labels.
        c.execute("UPDATE zone_file SET finished=? WHERE id=?",(time.time(),ident))
    return {"finished":True}
