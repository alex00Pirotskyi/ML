"""Small persistent correction overlay for the V10 self-learning workflow."""
from __future__ import annotations
from collections import defaultdict
import json
import secrets
import time
import numpy as np
from . import engine as E, sessions

VISIBLE_SAMPLES=(0,32,64,128,160,256,512,1024,2048)
LEASE_SECONDS=120
AUTO_TAP_THRESHOLD=.95
STRICT_AUTO_TAP_THRESHOLD=.98
AUTO_NOT_TAP_THRESHOLD=.50

def _view_key(sid,client=None):
    return "selflearn_view:"+sid+(":"+client if client else "")

def save_view(st,sid,visible_samples,show_channels,client=None):
    """Store display preferences separately from review cursors and labels."""
    if visible_samples not in VISIBLE_SAMPLES:raise ValueError("Invalid visible sample count")
    view=dict(visible_samples=int(visible_samples),show_channels=bool(show_channels))
    with st.connect() as c:
        if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():
            raise ValueError("Unknown session")
        c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",(_view_key(sid,client),json.dumps(view)))
    return view

def list_sessions(st):
    with st.connect() as c:
        return [dict(r) for r in c.execute("""SELECT s.id,s.name,s.updated,
            (SELECT COUNT(*) FROM selflearn_review h WHERE h.session_id=s.id AND h.undone IS NULL) AS reviewed
            FROM named_session s ORDER BY s.updated DESC,s.name_key""")]

def open_session(st,ident=None,name=None,client=None):
    if ident is None:
        if not name:raise ValueError("Enter a session name")
        name,key=sessions.normalize_name(name)
        with st.connect() as c:
            row=c.execute("SELECT id FROM named_session WHERE name_key=?",(key,)).fetchone()
        ident=row["id"] if row else sessions.create(st,name,{})
    with st.connect() as c:
        row=c.execute("SELECT id,name FROM named_session WHERE id=?",(ident,)).fetchone()
        if not row:raise ValueError("Unknown session")
        c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),ident))
        if client:
            cursor=c.execute("SELECT run,sha,row_index FROM selflearn_device_cursor WHERE session_id=? AND client_id=?",(ident,client)).fetchone()
            if cursor is None:
                cursor=c.execute("SELECT run,sha,row_index FROM selflearn_cursor WHERE session_id=?",(ident,)).fetchone()
        else:cursor=c.execute("SELECT run,sha,row_index FROM selflearn_cursor WHERE session_id=?",(ident,)).fetchone()
        count=c.execute("SELECT COUNT(*) FROM selflearn_review WHERE session_id=? AND undone IS NULL",(ident,)).fetchone()[0]
        pref=c.execute("SELECT v FROM meta WHERE k=?",(_view_key(ident,client),)).fetchone()
        if pref is None and client:pref=c.execute("SELECT v FROM meta WHERE k=?",(_view_key(ident),)).fetchone()
        view=json.loads(pref["v"]) if pref else None
        return dict(row,cursor=dict(cursor) if cursor else None,reviewed=count,view=view)

def _cursor(c,sid,run,sha,index,client=None):
    if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():raise ValueError("Unknown session")
    if client:
        c.execute("INSERT OR REPLACE INTO selflearn_device_cursor VALUES(?,?,?,?,?,?)",(sid,client,run,sha,index,time.time()))
    else:c.execute("INSERT OR REPLACE INTO selflearn_cursor VALUES(?,?,?,?,?)",(sid,run,sha,index,time.time()))
    c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),sid))

def _prune(c,now):
    c.execute("DELETE FROM selflearn_lease WHERE expires<=?",(now,))

def _claim(c,sid,client,run,candidates):
    now=time.time();_prune(c,now)
    if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():raise ValueError("Unknown session")
    occupied={r["sha"] for r in c.execute("SELECT * FROM selflearn_lease WHERE run=?",(run,))
              if (r["session_id"],r["client_id"])!=(sid,client)}
    for sha,index in candidates:
        if sha in occupied:continue
        c.execute("DELETE FROM selflearn_lease WHERE session_id=? AND client_id=?",(sid,client))
        c.execute("INSERT INTO selflearn_lease VALUES(?,?,?,?,?)",(run,sha,sid,client,now+LEASE_SECONDS))
        _cursor(c,sid,run,sha,index,client)
        return dict(run=run,sha=sha,row_index=index)
    return None

def claim(st,sid,client,run,candidates,release_empty=False):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        out=_claim(c,sid,client,run,candidates)
        if out is None and release_empty:
            c.execute("DELETE FROM selflearn_lease WHERE session_id=? AND client_id=?",(sid,client))
        return out

def leases(st,run):
    with st.connect() as c:
        return [dict(r) for r in c.execute("SELECT sha,session_id,client_id FROM selflearn_lease WHERE run=? AND expires>?",(run,time.time()))]

def release(st,sid,client,run,sha):
    with st.connect() as c:
        c.execute("DELETE FROM selflearn_lease WHERE session_id=? AND client_id=? AND run=? AND sha=?",(sid,client,run,sha))

def _require_lease(c,sid,client,run,sha):
    now=time.time()
    lease=c.execute("SELECT * FROM selflearn_lease WHERE run=? AND sha=? AND expires>?",(run,sha,now)).fetchone()
    if client:
        if not lease or (lease["session_id"],lease["client_id"])!=(sid,client):
            raise ValueError("Recording reservation expired or belongs to another reviewer. Open another file.")
        c.execute("UPDATE selflearn_lease SET expires=? WHERE run=? AND sha=?",(now+LEASE_SECONDS,run,sha))
    elif lease:
        raise ValueError("Recording reserved by another reviewer. Refresh the browser.")

def heartbeat(st,sid,client,run,sha):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        _require_lease(c,sid,client,run,sha)

def checkpoint(st,sid,run,sha,index,client=None):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        _require_lease(c,sid,client,run,sha)
        _cursor(c,sid,run,sha,index,client)

def snapshot(st,run=None):
    """Human history persists across rounds; auto accepts are round-local."""
    out=defaultdict(list)
    with st.connect() as c:
        c.execute("BEGIN")
        rev=E.counter(c,"selflearn_review_revision")
        for r in c.execute("""SELECT r.*,a.batch AS auto_batch,p.peak AS contact_peak,s.proposals AS split_data,
            edge.anchor AS edge_anchor FROM selflearn_review r
            LEFT JOIN selflearn_contact_review p ON r.seq=p.seq
            LEFT JOIN selflearn_contact_split s ON r.seq=s.seq
            LEFT JOIN selflearn_contact_edge edge ON r.seq=edge.seq
            LEFT JOIN selflearn_auto_review a ON r.seq=a.seq
            WHERE r.undone IS NULL AND (a.seq IS NULL OR r.run=?) ORDER BY r.seq""",(run,)):
            z=dict(r);z["positive"]=json.loads(z["positive"]);out[z["sha"]].append(z)
    return rev,out

def apply(y,reviews):
    """Auto accepts resolve unknown rows without creating protected human labels."""
    result=np.asarray(y,np.int8).copy()
    mask=np.zeros(len(result),bool)
    for z in reviews:
        lo,hi=z["lo"],z["hi"]
        if not 0<=lo<=hi<len(result):raise ValueError("Correction outside recording")
        if z.get("auto_batch"):
            part=result[lo:hi+1]
            part[(part<0)&~mask[lo:hi+1]]=z["decision"]
            continue
        mask[lo:hi+1]=True
        # A contact answer confirms the center only. Both shoulders must
        # stay out of fitting, even after a later learning round.
        outside=-1 if z.get("contact_peak") is not None else 0
        result[lo:hi+1]=outside if z["decision"]==1 else z["decision"]
        for a,b in z["positive"]:result[a:b+1]=1
    return result,mask

BOUNDARY_NEGATIVE_SUPPORT=.05
BOUNDARY_SINGLE_REBOUND=.15
BOUNDARY_JOINT_REBOUND=.10
BOUNDARY_ANCHOR_SUPPORT=.50
BOUNDARY_STRONG_ANCHOR=.85

def refine_boundaries(state,human,teacher=None,selflearn=None,*,strict=False):
    """Associate unknown shoulders with existing TAP score lobes.

    Allow small score fluctuations. A substantial rebound from a valley
    in either model, or concordant smaller rebounds, can signal another
    contact. Rewind to the valley so the rising part of that contact is
    not swallowed. No fixed sample-count, distance, or time window.
    Only contiguous unknown rows with BOTH scores > .95 become TAP;
    all other associated unknowns remain -1. Existing binary labels and
    human corrections are immutable. This is a score-shape heuristic,
    not physical event truth.
    """
    y=np.asarray(state,np.int8).copy();h=np.asarray(human,bool)
    ignored=np.zeros(len(y),bool);promoted=ignored.copy()
    if teacher is None or selflearn is None:return y,ignored,promoted
    a=np.asarray(teacher,float);b=np.asarray(selflearn,float)
    if y.ndim!=1 or not(y.shape==h.shape==a.shape==b.shape):return y,ignored,promoted
    valid=np.isfinite(a)&np.isfinite(b)&(a>=0)&(a<=1)&(b>=0)&(b<=1)
    threshold=STRICT_AUTO_TAP_THRESHOLD if strict else AUTO_TAP_THRESHOLD
    high=valid&(a>threshold)&(b>threshold)
    if not np.any(y==1) or not np.any((y<0)&~h):return y,ignored,promoted
    original=y.copy()
    edges=np.flatnonzero(np.diff(np.r_[False,original==1,False]))
    for lo,stop in zip(edges[::2],edges[1::2]):
        evidence=valid[lo:stop]
        if not evidence.any():continue
        peak_a=float(a[lo:stop][evidence].max())
        peak_b=float(b[lo:stop][evidence].max())
        # A previously labeled positive event is an anchor even if the
        # two classifiers peak at different rows. Human-confirmed TAPs
        # are also anchors. This does NOT relax new positive labeling.
        if not (h[lo:stop].any()
                or min(peak_a,peak_b)>=BOUNDARY_ANCHOR_SUPPORT
                or max(peak_a,peak_b)>=BOUNDARY_STRONG_ANCHOR):continue
        for start,step in ((lo,-1),(stop-1,1)):
            start=int(start)
            if not valid[start] or max(a[start],b[start])<=BOUNDARY_NEGATIVE_SUPPORT:continue
            min_a=float(a[start]);min_b=float(b[start])
            valley_a=valley_b=-1
            shoulder=[]
            i=start+step
            while 0<=i<len(y):
                if original[i]==1 or h[i] or not valid[i]:break
                k=len(shoulder)
                pa,pb=float(a[i]),float(b[i])
                rise_a=pa-min_a;rise_b=pb-min_b
                # Compare against the trough, not the preceding row.
                # A second event can start through several small rises.
                single_a=rise_a>=BOUNDARY_SINGLE_REBOUND
                single_b=rise_b>=BOUNDARY_SINGLE_REBOUND
                joint=min(rise_a,rise_b)>=BOUNDARY_JOINT_REBOUND
                if single_a or single_b or joint:
                    cuts=[]
                    if single_a or joint:cuts.append(valley_a+1)
                    if single_b or joint:cuts.append(valley_b+1)
                    shoulder=shoulder[:min(cuts)]
                    break
                shoulder.append(i)
                if pa<=min_a:min_a=pa;valley_a=k
                if pb<=min_b:min_b=pb;valley_b=k
                # Do not cross the jointly low-score resting background.
                if max(pa,pb)<=BOUNDARY_NEGATIVE_SUPPORT:break
                i+=step
            connected=True
            for i in shoulder:
                if original[i]==0:
                    connected=False
                elif original[i]<0:
                    if connected and high[i]:promoted[i]=True
                    else:ignored[i]=True;connected=False
    # A disagreement between two anchors stays uncertain.
    promoted&=~ignored
    y[promoted]=1
    return y,ignored,promoted

def effective_labels(automatic,reviews,teacher=None,selflearn=None,*,strict=False):
    state,human=apply(automatic,reviews)
    state,ignored,promoted=refine_boundaries(state,human,teacher,selflearn,strict=strict)
    return state,human,ignored,promoted

def eligible_dot(dot,decision=1,*,strict=False):
    a,b=dot.get("teacher_score"),dot.get("selflearn_score")
    if not (dot["label"]==-1 and not dot.get("boundary_ignored") and dot.get("source")=="automatic"
            and a is not None and b is not None
            and np.isfinite(a) and np.isfinite(b)
            and 0<=a<=1 and 0<=b<=1):
        return False
    if decision==1:
        threshold=STRICT_AUTO_TAP_THRESHOLD if strict else AUTO_TAP_THRESHOLD
        return a>threshold and b>threshold
    if decision==0:return a<AUTO_NOT_TAP_THRESHOLD and b<AUTO_NOT_TAP_THRESHOLD
    raise ValueError("Invalid automatic decision")

def save_auto(st,sid,run,row,dots,client,decision=1):
    """Persist one server-verified file batch atomically under its lease.

    The caller builds dots from current effective labels under the server
    mutex, never from browser-submitted scores or intervals.
    """
    if row["fold"] not in E.DEV or row["kind"] not in E.POS:raise ValueError("Only development TAP/SWIPE recordings are editable")
    if decision not in (0,1):raise ValueError("Invalid automatic decision")
    chosen=[d for d in dots if eligible_dot(d,decision,strict=row['kind']=='SWIPE')]
    if any(not 0<=d["lo"]<=d["hi"]<row["rows"] for d in chosen):raise ValueError("Invalid automatic dot")
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        _require_lease(c,sid,client,run,row["sha"])
        if not chosen:return dict(dots=0,rows=0,first=None)
        batch=secrets.token_hex(16)
        for i,d in enumerate(chosen):
            lo,hi=d["lo"],d["hi"]
            result=c.execute("""INSERT INTO selflearn_review(session_id,run,sha,lo,hi,decision,positive,request,created)
                VALUES(?,?,?,?,?,?,?,?,?)""",(sid,run,row["sha"],lo,hi,decision,json.dumps([[lo,hi]] if decision==1 else []),batch+":"+str(i),time.time()))
            seq=result.lastrowid
            c.execute("INSERT INTO selflearn_review_client VALUES(?,?)",(seq,client))
            c.execute("INSERT INTO selflearn_auto_review VALUES(?,?,?,?)",(seq,batch,d["teacher_score"],d["selflearn_score"]))
        first=chosen[0]["lo"]
        _cursor(c,sid,run,row["sha"],first,client)
        _bump(c)
        return dict(dots=len(chosen),rows=sum(d["hi"]-d["lo"]+1 for d in chosen),first=first)

def _bump(c):
    c.execute("INSERT OR REPLACE INTO meta VALUES('selflearn_review_revision',?)",(json.dumps(E.counter(c,"selflearn_review_revision")+1),))
    E.bump(c,fit=False)

def save(st,sid,run,row,n,lo,hi,decision,positive,request,client=None,*,contact_peak=None,split=None,edge=None):
    if row["fold"] not in E.DEV or row["kind"] not in E.POS:raise ValueError("Only development TAP/SWIPE recordings are editable")
    if not 0<=lo<=hi<n or decision not in (-1,0,1):raise ValueError("Invalid review region")
    spans=[]
    if decision==1:
        # Without explicit bounds, TAP resolves the complete selected dot.
        # Older clients may still submit a subinterval, without a length cap.
        if not positive:positive=[[lo,hi]]
        if len(positive)!=1:raise ValueError("Expected a single TAP interval")
        a,b=positive[0]
        if not lo<=a<=b<=hi:raise ValueError("TAP interval must be inside the selected dot")
        spans=[[a,b]]
    elif positive:raise ValueError("Only TAP can have a positive contact")
    if contact_peak is not None:
        if not lo<=contact_peak<=hi:raise ValueError("Select a peak inside this contact")
        if spans and not spans[0][0]<=contact_peak<=spans[0][1]:
            raise ValueError("The positive center must include the selected peak")
    if split is not None and (decision!=-1 or contact_peak is None or not lo<contact_peak<hi):
        raise ValueError("A split needs two unresolved sides")
    if edge is not None and (split is not None or decision!=-1 or contact_peak is None
                             or not 0<=edge<n or lo<=edge<=hi):
        raise ValueError("The edge must refer to a separate TAP center")
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        existing=c.execute("SELECT * FROM selflearn_review WHERE request=?",(request,)).fetchone()
        if existing:
            expected=(sid,run,row["sha"],lo,hi,decision,json.dumps(spans))
            actual=tuple(existing[k] for k in ("session_id","run","sha","lo","hi","decision","positive"))
            owner=c.execute("SELECT client_id FROM selflearn_review_client WHERE seq=?",(existing["seq"],)).fetchone()
            saved=c.execute("SELECT peak FROM selflearn_contact_review WHERE seq=?",(existing["seq"],)).fetchone()
            prior=c.execute("SELECT proposals FROM selflearn_contact_split WHERE seq=?",(existing["seq"],)).fetchone()
            if (json.loads(prior["proposals"]) if prior else None)!=split:raise ValueError("Review request already used")
            link=c.execute("SELECT anchor FROM selflearn_contact_edge WHERE seq=?",(existing["seq"],)).fetchone()
            if (link["anchor"] if link else None)!=edge:raise ValueError("Review request already used")
            if (saved["peak"] if saved else None)!=contact_peak or actual!=expected or existing["undone"] is not None or (owner["client_id"] if owner else None)!=client:
                raise ValueError("Review request already used")
            return
        _require_lease(c,sid,client,run,row["sha"])
        _cursor(c,sid,run,row["sha"],min(n-1,hi+1),client)
        result=c.execute("""INSERT INTO selflearn_review(session_id,run,sha,lo,hi,decision,positive,request,created)
            VALUES(?,?,?,?,?,?,?,?,?)""",(sid,run,row["sha"],lo,hi,decision,json.dumps(spans),request,time.time()))
        if contact_peak is not None:
            c.execute("INSERT INTO selflearn_contact_review VALUES(?,?)",(result.lastrowid,contact_peak))
        if split is not None:
            c.execute("INSERT INTO selflearn_contact_split VALUES(?,?)",(result.lastrowid,json.dumps(split)))
        if edge is not None:
            c.execute("INSERT INTO selflearn_contact_edge VALUES(?,?)",(result.lastrowid,edge))
        if client:c.execute("INSERT INTO selflearn_review_client VALUES(?,?)",(result.lastrowid,client))
        _bump(c)

def undo(st,sid,client=None,latest_run=None):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if client:
            row=c.execute("""SELECT r.*,a.batch AS auto_batch FROM selflearn_review r
                JOIN selflearn_review_client d ON r.seq=d.seq LEFT JOIN selflearn_auto_review a ON r.seq=a.seq
                WHERE r.session_id=? AND d.client_id=? AND r.undone IS NULL
                AND (a.seq IS NULL OR r.run=COALESCE(?,r.run)) ORDER BY r.seq DESC LIMIT 1""",(sid,client,latest_run)).fetchone()
        else:
            row=c.execute("""SELECT r.*,NULL AS auto_batch FROM selflearn_review r LEFT JOIN selflearn_review_client d ON r.seq=d.seq
                WHERE r.session_id=? AND d.seq IS NULL AND r.undone IS NULL ORDER BY r.seq DESC LIMIT 1""",(sid,)).fetchone()
        if row is None:return None
        batch=row["auto_batch"]
        group=list(c.execute("""SELECT r.* FROM selflearn_review r JOIN selflearn_auto_review a ON r.seq=a.seq
            WHERE a.batch=? AND r.undone IS NULL ORDER BY r.seq""",(batch,))) if batch else [row]
        for item in group:
            if c.execute("""SELECT 1 FROM selflearn_review WHERE sha=? AND seq>? AND undone IS NULL AND lo<=? AND hi>=? LIMIT 1""",
                         (item["sha"],item["seq"],item["hi"],item["lo"])).fetchone():
                raise ValueError("A later correction overlaps this answer. Inspect the current dot instead.")
        row=group[0]
        run=latest_run or row["run"]
        if client:
            if _claim(c,sid,client,run,[(row["sha"],row["lo"])]) is None:
                raise ValueError("Another reviewer is using this recording; undo is unavailable until they finish.")
        else:_require_lease(c,sid,None,run,row["sha"])
        c.executemany("UPDATE selflearn_review SET undone=? WHERE seq=?",[(time.time(),item["seq"]) for item in group])
        _cursor(c,sid,run,row["sha"],row["lo"],client)
        _bump(c)
        return dict(run=run,sha=row["sha"],row_index=row["lo"])
