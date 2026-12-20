"""File-first supervision. Review plans are not label assignments.

All reads and writes are restricted to checked development TAP/SWIPE files.
Raw waveforms are immutable and cached independently of teacher predictions.
"""
from __future__ import annotations
import json
import math
import secrets
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

from . import engine as E

BLOCK_SIZE=10
PROTECTED={"contact","weak","second","recovered","missing_contact","verified"}
RARE={"weak","second","recovered","missing_contact"}
POLICY="file-first-v4-impact"

def _round(c):
    x=c.execute("SELECT v FROM meta WHERE k='round'").fetchone()
    return int(json.loads(x[0])) if x else 0

def _session(c,sid):
    if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():
        raise ValueError("Unknown named session")

def _file(c,sha):
    r=c.execute("SELECT * FROM rec WHERE sha=? AND quality='checked' AND fold IN (1,2,3) AND kind IN ('TAP','SWIPE')",(sha,)).fetchone()
    if r is None:raise ValueError("Recording not in the development review set")
    return r

def _active(c,sid):
    return c.execute("SELECT * FROM gold_file WHERE session_id=? AND finished IS NULL",(sid,)).fetchone()

def _block(c,sid,create=False):
    _session(c,sid)
    b=c.execute("SELECT * FROM gold_block WHERE session_id=? ORDER BY block DESC LIMIT 1",(sid,)).fetchone()
    if b is None and create:
        c.execute("INSERT INTO gold_block VALUES(?,?,?,?)",(sid,1,BLOCK_SIZE,time.time()))
        b=c.execute("SELECT * FROM gold_block WHERE session_id=? AND block=1",(sid,)).fetchone()
    if b is None:return None
    done=c.execute("SELECT COUNT(*) FROM gold_file WHERE session_id=? AND block=? AND finished IS NOT NULL",(sid,b["block"])).fetchone()[0]
    return dict(number=b["block"],target=b["target"],done=done)

def new_block(st,sid):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        b=_block(c,sid,True)
        if _active(c,sid):raise ValueError("Finish reviewing the active recording first")
        if b["done"]<b["target"]:return b
        c.execute("INSERT INTO gold_block VALUES(?,?,?,?)",(sid,b["number"]+1,BLOCK_SIZE,time.time()))
        return _block(c,sid)

def _family(r):
    role=r["role"]
    if role in RARE:return role
    if role in ("release","inpress"):return role
    if role in PROTECTED:return "contact"
    return "other"

def _stratum(r):
    a=r["score"]
    band=-1 if a is None else 0 if a<=.02 else 2 if a>=.98 else 1
    return (r["cluster"],_family(r),band)

def priority(r,n_seen):
    """Acquisition heuristic only; never changes a label."""
    if r["human"] is not None or r["audit"]:return None
    score=r["score"];a=r["waveform"];b=r["compact"]
    if "mining_priority" in r.keys() and r["mining_priority"] is not None:
        return (float(r["mining_priority"]),str(r["mining_reason"]))
    contact=r["role"] in PROTECTED or r["beat"]=="on_empty"
    negative_hint=r["role"] in ("release","inpress") or r["beat"]=="off"
    rare=r["role"] in RARE
    low=a is not None and b is not None and max(a,b)<=.02
    high=a is not None and b is not None and min(a,b)>=.98
    if r["seed"]==1 or r["auto"]==1:
        if score is None or score>=.5:return None
        return (9.0,"Accepted tap contradicts teacher")
    if r["auto"]==0:
        if not contact and (score is None or score<=.5):return None
        return (9.0,"Accepted non-event contradicts temporal or signal evidence")
    if r["source"]=="impact_v1":return (8.0+ (1-2*abs(score-.5) if score is not None else 1.),"New pointer-independent impact")
    if low and contact:return (10.0,"Possible missed contact despite low TAP score")
    if high and negative_hint:return (9.0,"High TAP score on a release / off-beat candidate")
    if rare and (not high or not r["anchor"]):return (7.0+(1 if not r["anchor"] else 0),"Rare or poorly localized contact")
    if score is None:
        return (5.0,"Unscored contact") if contact else None
    disagreement=abs(a-b) if a is not None and b is not None else 0.
    uncertainty=1-2*abs(score-.5)
    if low or high:
        # A single unfamiliar representative may still be informative, but
        # no recurring 0.1% release questions from an already seen stratum.
        if n_seen==0 and r["cluster"] is not None and not low:
            return (2.0,"Unfamiliar high-confidence pattern")
        return None
    if disagreement>=.15:return (5+5*disagreement+uncertainty,"Teacher disagreement")
    if uncertainty>=.3:return (3+4*uncertainty+1/(1+n_seen),"Uncertain event identity")
    if n_seen==0 and r["cluster"] is not None:return (2.5,"New pattern representative")
    return None

def _candidates(c,rnd,exclude=()):
    # Only select unreviewed normal events. Blind audits have their own queue.
    # Keep a deterministic 15% of never-reviewed file hashes away from the
    # assisted queue to preserve a source of blind verification recordings.
    q=E.LIGHT.replace("LEFT JOIN review","LEFT JOIN pattern p ON p.event_id=e.id LEFT JOIN gold_mining gm ON gm.event_id=e.id LEFT JOIN review")
    q=q.replace("SELECT e.id,","SELECT p.cluster,p.waveform,p.compact,gm.priority AS mining_priority,gm.reason AS mining_reason,e.id,",1)
    all_rows=c.execute(q+""" AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE')
        AND e.audit=0 ORDER BY e.sha,e.at,e.id""").fetchall()
    covered=defaultdict(set);by=defaultdict(list);pending=defaultdict(list)
    blocked=set(exclude)
    # Previously closed partial files can be reopened in a subsequent
    # block. Never let two sessions hold the same active recording.
    blocked.update(r[0] for r in c.execute("SELECT sha FROM gold_file WHERE finished IS NULL UNION SELECT sha FROM zone_file WHERE finished IS NULL"))
    blocked.update(r[0] for r in c.execute("SELECT DISTINCT sha FROM frozen_sample"))
    # Reserved by deterministic file hash only until already exposed/reviewed.
    prior={r[0] for r in c.execute("SELECT DISTINCT e.sha FROM review h JOIN event e ON e.id=h.event_id")}
    prior.update(r[0] for r in c.execute("SELECT sha FROM gold_exposure"))
    for r in all_rows:
        if r["human"] in (0,1):covered[_stratum(r)].add(r["sha"])
    for r in all_rows:
        if r["sha"] in blocked:continue
        if r["sha"] not in prior and int(r["sha"][:8],16)%100<15:continue
        if r["human"] is not None or E.confidence_label(r) is not None:continue
        pending[r["sha"]].append(r)
        p=priority(r,len(covered[_stratum(r)]))
        if p:by[r["sha"]].append((r,p))
    ranked=[]
    for sha,items in by.items():
        selected=[];used=defaultdict(int)
        # Group only question scheduling, never merge or classify hypotheses.
        # Two potential contacts must remain separate regardless of distance.
        for r,(v,why) in sorted(items,key=lambda pair:(-pair[1][0],pair[0]["at"],pair[0]["id"])):
            if any(abs(r["at"]-x[0]["at"])<=25 and
                   r["role"] not in PROTECTED and x[0]["role"] not in PROTECTED
                   for x in selected):continue
            key=_stratum(r)
            critical=v>=7
            if used[key]>=1 and not critical:continue
            used[key]+=1;selected.append((r,v,why))
        if not selected:continue
        total=sum(v/(1+.3*i) for i,(_,v,_) in enumerate(selected))
        cost=3+2.5*len(selected) # initial cost model; instrument before tuning
        tasks=[dict(id=r["id"],reason=why,priority=v) for r,v,why in sorted(selected,key=lambda x:x[0]["at"])]
        ranked.append((total/cost,sha,tasks))
    # Continue with ambiguous or unscored ordinary points.
    # Files containing only automatic decisions need no scheduled questions.
    if not ranked:
        for sha,rows in pending.items():
            tasks=[dict(id=r["id"],reason="Complete recording review",priority=0.) for r in rows]
            ranked.append((0.,sha,tasks))
    return sorted(ranked,key=lambda x:(-x[0],x[1]))

def _metadata(c,sha):
    rec=_file(c,sha)
    q=E.LIGHT.replace("LEFT JOIN review","LEFT JOIN pattern p ON p.event_id=e.id LEFT JOIN review")
    q=q.replace("SELECT e.id,","SELECT p.cluster,p.waveform,p.compact,e.id,",1)
    rows=c.execute(q+" AND e.sha=? AND e.audit=0 ORDER BY e.at,e.id",(sha,)).fetchall()
    counts={"tap":0,"not_tap":0,"unknown":0,"reviewed":0,"seed":0,"teacher":0}
    items=[]
    for row in rows:
        a=E.event_annotation(row,0.,confidence=True)
        counts[{1:"tap",0:"not_tap",-1:"unknown"}[a["label"]]]+=1
        counts["reviewed"]+=int(a["reviewed"])
        if a["source"] in ("seed","teacher"):counts[a["source"]]+=1
        items.append(dict(a,at=float(row["at"]),kind=row["subtype"],rhythm=row["beat"],anchor=bool(row["anchor"]),
            seed=row["seed"],auto=a["label"] if a["confidence_auto"] else row["auto"],committee=dict(waveform=row["waveform"],compact=row["compact"])
            if row["waveform"] is not None else None,cluster=row["cluster"]))
    return dict(sha=sha,filename=Path(rec["path"]).name,folder=rec["kind"],duration_ms=rec["duration"],
                events=items,counts=counts,round=_round(c))

def _plan_view(c,row):
    meta=_metadata(c,row["sha"])
    by={e["id"]:e for e in meta["events"]}
    # Keep acquisition priority, but automatically resolve extremes using
    # the latest teacher round. All markers remain visible and editable.
    # Rebuild from live metadata so old plans and undo reconcile.
    tasks=[];seen=set()
    for task in json.loads(row["tasks"]):
        ident=task["id"]
        if ident not in by or ident in seen:continue
        tasks.append(dict(task,phase="priority" if task.get("priority",0)>0 else "sweep"))
        seen.add(ident)
    for event in meta["events"]:
        if event["id"] in seen:continue
        tasks.append(dict(id=event["id"],reason="Complete recording review",priority=0.,phase="sweep"))
        seen.add(event["id"])
    remaining=[t for t in tasks if not by[t["id"]]["reviewed"] and not by[t["id"]]["confidence_auto"]]
    unsure=sum(e["reviewed"] and e["label"]==-1 for e in meta["events"])
    automatic=sum(e["confidence_auto"] for e in meta["events"])
    return dict(id=row["id"],sha=row["sha"],round=row["round"],tasks=tasks,remaining=remaining,
                completed=len(tasks)-len(remaining),automatic=automatic,unsure=unsure,
                metadata=meta,block=_block(c,row["session_id"]))

def current(st,sid,preferred=None):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        b=_block(c,sid,True)
        row=_active(c,sid)
        if row:return dict(plan=_plan_view(c,row),block=b)
        if b["done"]>=b["target"]:return dict(plan=None,block=b,reason="block_complete")
        rnd=_round(c)
        if rnd<=0:return dict(plan=None,block=b,reason="teacher_not_ready")
        prior_block=[r[0] for r in c.execute("SELECT sha FROM gold_file WHERE session_id=? AND block=?",(sid,b["number"]))]
        ranked=_candidates(c,rnd,prior_block)
        if not ranked:return dict(plan=None,block=b,reason="no_high_value_tasks")
        # Prefer the cached next recording only when it is still close to
        # the best current acquisition value, rather than hiding new errors.
        pick=next((x for x in ranked if x[1]==preferred and x[0]>=.9*ranked[0][0]),ranked[0])
        _,sha,tasks=pick
        ident=secrets.token_hex(16)
        c.execute("INSERT INTO gold_file(id,session_id,block,sha,round,tasks,opened) VALUES(?,?,?,?,?,?,?)",
                  (ident,sid,b["number"],sha,rnd,json.dumps(tasks),time.time()))
        c.execute("INSERT OR IGNORE INTO gold_exposure VALUES(?,?)",(sha,time.time()))
        row=_active(c,sid)
        return dict(plan=_plan_view(c,row),block=b)

def metadata(st,sid,ident):
    with st.connect() as c:
        _session(c,sid);r=_active(c,sid)
        if r is None or r["id"]!=ident:raise ValueError("No matching active recording")
        return _plan_view(c,r)

def prefetch(st,sid):
    with st.connect() as c:
        b=_block(c,sid)
        if b is None or b["done"]+1>=b["target"]:return None
        prior_block=[r[0] for r in c.execute("SELECT sha FROM gold_file WHERE session_id=? AND block=?",(sid,b["number"]))]
        ranked=_candidates(c,_round(c),prior_block)
        if not ranked:return None
        return ranked[0][1]

def waveform(st,sid,sha):
    with st.connect() as c:
        _session(c,sid);rec=_file(c,sha)
        # Only active file, or a prefetched file eligible for assisted
        # review. Never expose a reserved file through arbitrary browsing.
        row=_active(c,sid)
        if not row or row["sha"]!=sha:
            if not any(x[1]==sha for x in _candidates(c,_round(c))):
                raise ValueError("Recording is not available for assisted review")
        c.execute("INSERT OR IGNORE INTO gold_exposure VALUES(?,?)",(sha,time.time()))
    signals,p=E.prepared_recording(rec);t=signals["t"]
    return dict(sha=sha,t=np.round(t,3).tolist(),acc=np.round(p["ex"],4).T.tolist(),
                emg=np.round(p["exE"].mean(2),4).T.tolist(),
                pointer=signals["ptr"].tolist(),beat=signals["met"].tolist(),
                overview=E.overview_series(t,p["ex"].max(1),p["exE"].mean(2).max(1)))

def batch(st,sid,ident,answers):
    if not answers or len(answers)>128:raise ValueError("Select 1–128 explicitly reviewed events")
    if len({v["event_id"] for v in answers})!=len(answers):raise ValueError("Duplicate event in batch")
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE");row=_active(c,sid)
        if row is None or row["id"]!=ident:raise ValueError("No matching active recording")
        for v in answers:
            event=c.execute("SELECT sha,audit FROM event WHERE id=?",(v["event_id"],)).fetchone()
            if event is None or event["sha"]!=row["sha"] or event["audit"]:
                raise ValueError("Only visible non-audit events in this recording may be batch reviewed")
            E.answer(st,v["event_id"],v["decision"],True,v.get("shift"),v["request"],"inspection",sid,connection=c)
        return _plan_view(c,row)

def add_tap(st,sid,ident,at,request):
    if not math.isfinite(at):raise ValueError("Invalid contact location")
    with st.connect() as c:
        row=_active(c,sid)
        if row is None or row["id"]!=ident:raise ValueError("No matching active recording")
        rec=_file(c,row["sha"])
    signals,p=E.prepared_recording(rec);t=signals["t"]
    if at<0 or at>t[-1]:raise ValueError("Contact outside recording")
    k=int(np.argmin(abs(t-at)));at=float(t[k])
    event_id=E.digest(f"{E.VERSION}:{rec['sha']}:{at:.6f}:human_added".encode())
    a,b=E.tight_bounds(t,p,k,int(np.argmax(p["ex"][k])))
    feat=E.event_features(signals,p,at).tobytes()
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE");row=_active(c,sid)
        if row is None or row["id"]!=ident:raise ValueError("Recording changed")
        existing=c.execute("SELECT id FROM event WHERE sha=? AND ABS(at-?)<=25 AND id!=? LIMIT 1",(rec["sha"],at,event_id)).fetchone()
        if existing:raise ValueError("A nearby hypothesis already exists; inspect that contact rather than creating a duplicate")
        c.execute("""INSERT OR IGNORE INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",(event_id,rec["sha"],at,"contact","human_added","",int(a is not None),-1,0,feat,a,b))
        E.answer(st,event_id,1,True,0.,request,"inspection",sid,connection=c)
        return _plan_view(c,row)

def finish(st,sid,ident,defer=False):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE");row=_active(c,sid)
        if row is None or row["id"]!=ident:raise ValueError("No matching active recording")
        v=_plan_view(c,row)
        # Legacy clients may still send defer=true. Do not allow them to
        # bypass ambiguous-point supervision. UNSURE is a saved answer,
        # not a binary label; blind audits remain in their separate queue.
        if v["remaining"]:
            raise ValueError(f"Review all {len(v['remaining'])} remaining points before moving to the next recording")
        c.execute("UPDATE gold_file SET finished=?,outcome=? WHERE id=?",(time.time(),"reviewed",ident))
        return _block(c,sid)
