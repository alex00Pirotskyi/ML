"""Fixed-snapshot verification, independent of the teacher fitting loop.

One candidate per distinct, previously unreviewed recording, preselected
from eligible withheld proposals. The reported bound is nominal for
file-weighted trace judgments; it is not absolute physical ground truth.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
import secrets
import time
from collections import defaultdict

from scipy.stats import beta
from . import engine as E

TARGET=.99
ALPHA=.05
REQUIRED=math.ceil(math.log(ALPHA)/math.log(TARGET))

def lower(correct,n):
    return 0. if not correct or not n else float(beta.ppf(ALPHA,correct,n-correct+1))

def active_row(c):
    return c.execute("SELECT * FROM frozen_audit WHERE status='active'").fetchone()

def is_active(st):
    with st.connect() as c:return active_row(c) is not None

def _view(c,row):
    n,done=c.execute("SELECT COUNT(*),COUNT(decision) FROM frozen_sample WHERE run_id=?",(row["id"],)).fetchone()
    return dict(id=row["id"],session_id=row["session_id"],round=row["round"],status=row["status"],
                planned=n,done=done,remaining=n-done,target_per_class=REQUIRED,
                population=json.loads(row["population"]),
                result=json.loads(row["result"]) if row["result"] else None,
                stale=(row["round"]!=E.counter(c,"round") or row["revision"]!=E.revision(c)))

def summary(st):
    with st.connect() as c:
        row=c.execute("SELECT * FROM frozen_audit ORDER BY created DESC LIMIT 1").fetchone()
        return _view(c,row) if row else None

def _pools(c):
    candidates=defaultdict(lambda:defaultdict(list))
    ordinary={str(k):int(n) for k,n in c.execute("""SELECT p.eligible,COUNT(*) FROM pattern p
        JOIN event e ON e.id=p.event_id JOIN rec r ON r.sha=e.sha
        LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
        WHERE r.fold IN (1,2,3) AND r.quality='checked' AND r.kind IN ('TAP','SWIPE')
        AND p.eligible IN(0,1) AND e.seed=-1 AND e.audit=0 AND h.seq IS NULL
        GROUP BY p.eligible""")}
    q="""SELECT p.eligible,e.id,e.sha FROM pattern p JOIN event e ON e.id=p.event_id
        JOIN rec r ON r.sha=e.sha
        WHERE r.fold IN(1,2,3) AND r.quality='checked' AND r.kind IN('TAP','SWIPE')
        AND p.eligible IN(0,1) AND e.seed=-1 AND e.audit=1
        AND substr(e.id,9,1) IN('0','1','2','3','4','5','6','7')
        AND NOT EXISTS(SELECT 1 FROM review h JOIN event v ON v.id=h.event_id WHERE v.sha=e.sha)
        AND NOT EXISTS(SELECT 1 FROM review_exposure x JOIN event v ON v.id=x.event_id WHERE v.sha=e.sha)
        AND NOT EXISTS(SELECT 1 FROM gold_exposure x WHERE x.sha=e.sha)
        AND NOT EXISTS(SELECT 1 FROM frozen_sample x WHERE x.sha=e.sha)
        ORDER BY e.sha,e.id"""
    for cls,ident,sha in c.execute(q):candidates[cls][sha].append(ident)
    return candidates,dict(eligible_ordinary={str(k):ordinary.get(str(k),0) for k in (0,1)},
            available_blind_files={str(k):len(candidates[k]) for k in (0,1)})

def preview(st):
    with st.connect() as c:
        _,p=_pools(c)
        p["target_per_class"]=REQUIRED
        p["target_agreement"]=TARGET;p["confidence"]=1-ALPHA
        return p

def start(st,sid,allow_short=False):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():raise ValueError("Unknown session")
        old=active_row(c)
        if old:
            if old["session_id"]!=sid:raise ValueError("A different named session owns the active verification")
            return _view(c,old)
        rnd=E.counter(c,"round");rev=E.revision(c);fit=E.counter(c,"fit_revision")
        if not rnd or E.counter(c,"teacher_fit_revision",-1)!=fit or E.counter(c,"acceptance_revision",-1)!=rev:
            raise ValueError("Refresh the teacher and verification gates before freezing a snapshot")
        pools,pop=_pools(c)
        seed=secrets.token_hex(16);rng=random.Random(int(seed,16))
        chosen=[];used=set()
        # Allocate the smaller class first. One file may contribute only
        # one check across both classes, never multiple correlated peaks.
        for cls in sorted((0,1),key=lambda k:len(pools[k])):
            files=sorted(pools[cls]);rng.shuffle(files)
            n=0
            for sha in files:
                if sha in used:continue
                ident=rng.choice(pools[cls][sha]);chosen.append((ident,sha,cls));used.add(sha);n+=1
                if n>=REQUIRED:break
        counts={str(k):sum(v[2]==k for v in chosen) for k in (0,1)}
        pop["planned_by_class"]=counts
        if not chosen:raise ValueError("No untouched eligible verification recordings")
        if min(counts.values())<REQUIRED and not allow_short:
            raise ValueError(f"Insufficient independent samples for the 99% target: {counts}. A diagnostic audit is possible, not a certificate.")
        rng.shuffle(chosen)
        ident=secrets.token_hex(16)
        c.execute("INSERT INTO frozen_audit(id,session_id,round,revision,fit_revision,created,status,seed,population) VALUES(?,?,?,?,?,?,?,?,?)",
            (ident,sid,rnd,rev,fit,time.time(),"active",seed,json.dumps(pop)))
        c.executemany("INSERT INTO frozen_sample(run_id,ordinal,event_id,sha,expected) VALUES(?,?,?,?,?)",
                      [(ident,i,event,sha,cls) for i,(event,sha,cls) in enumerate(chosen)])
        return _view(c,active_row(c))

def next_sample(st,sid):
    with st.connect() as c:
        run=active_row(c)
        if run is None or run["session_id"]!=sid:return None
        row=c.execute("SELECT event_id FROM frozen_sample WHERE run_id=? AND decision IS NULL ORDER BY ordinal LIMIT 1",(run["id"],)).fetchone()
        return row["event_id"] if row else None

def answer(st,sid,ident,decision,request):
    if decision not in(-1,0,1):raise ValueError("Invalid answer")
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        run=active_row(c)
        if run is None:
            # Last-answer retries after completion are harmless.
            old=c.execute("""SELECT a.* FROM frozen_audit a JOIN frozen_sample s ON s.run_id=a.id
                WHERE a.session_id=? AND s.event_id=? AND s.request=? AND s.decision=?""",
                (sid,ident,request,decision)).fetchone()
            if old:return _view(c,old)
            raise ValueError("No active frozen verification")
        if run["session_id"]!=sid:raise ValueError("Different session owns the verification")
        if E.counter(c,"round")!=run["round"] or E.revision(c)!=run["revision"]:
            raise ValueError("Snapshot changed; abort and start a fresh verification")
        old=c.execute("SELECT decision,request FROM frozen_sample WHERE run_id=? AND event_id=?",(run["id"],ident)).fetchone()
        if old and old["decision"] is not None:
            if old["decision"]==decision and old["request"]==request:return _view(c,run)
            raise ValueError("Sample already answered")
        row=c.execute("SELECT event_id FROM frozen_sample WHERE run_id=? AND decision IS NULL ORDER BY ordinal LIMIT 1",(run["id"],)).fetchone()
        if row is None or row["event_id"]!=ident:raise ValueError("Answer the current blind sample")
        c.execute("UPDATE frozen_sample SET decision=?,request=?,answered=? WHERE run_id=? AND event_id=?",
                  (decision,request,time.time(),run["id"],ident))
        # Never insert these answers into the ordinary review/training table.
        if not c.execute("SELECT 1 FROM frozen_sample WHERE run_id=? AND decision IS NULL",(run["id"],)).fetchone():
            results={}
            for cls in (0,1):
                n,ok,unsure=c.execute("""SELECT COUNT(*),COALESCE(SUM(decision=expected),0),
                    COALESCE(SUM(decision=-1),0) FROM frozen_sample WHERE run_id=? AND expected=?""",(run["id"],cls)).fetchone()
                lb=lower(ok,n)
                results[str(cls)]={"n":n,"correct":ok,"unsure":unsure,"lower":lb,
                                  "passed":n>=REQUIRED and lb>=TARGET}
            passed=[int(k) for k,x in results.items() if x["passed"]]
            report={"classes":results,"passed_classes":passed,"passed":len(passed)==2,
                    "scope":"nominal one-sided 95% exact binomial bound on file-weighted blind trace agreement; not physical truth or deployment generalization"}
            c.execute("UPDATE frozen_audit SET status='complete',finished=?,result=? WHERE id=?",
                      (time.time(),json.dumps(report),run["id"]))
            cert=dict(round=run["round"],revision=run["revision"],run=run["id"],passed_classes=passed)
            c.execute("INSERT OR REPLACE INTO meta VALUES('frozen_certificate',?)",(json.dumps(cert),))
            E.acceptance_in_transaction(c)
        row=c.execute("SELECT * FROM frozen_audit WHERE id=?",(run["id"],)).fetchone()
        return _view(c,row)

def abort(st,sid):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE");row=active_row(c)
        if row is None or row["session_id"]!=sid:raise ValueError("No active verification for this session")
        c.execute("UPDATE frozen_audit SET status='aborted',finished=? WHERE id=?",(time.time(),row["id"]))
        return _view(c,c.execute("SELECT * FROM frozen_audit WHERE id=?",(row["id"],)).fetchone())
