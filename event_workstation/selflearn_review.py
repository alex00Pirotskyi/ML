"""Small persistent correction overlay for the V10 self-learning workflow."""
from __future__ import annotations
from collections import defaultdict
import json
import time
import numpy as np
from . import engine as E, sessions

VISIBLE_SAMPLES=(0,32,64,128,160,256,512,1024,2048)

def save_view(st,sid,visible_samples,show_channels):
    """Store display preferences separately from review cursors and labels."""
    if visible_samples not in VISIBLE_SAMPLES:raise ValueError("Invalid visible sample count")
    view=dict(visible_samples=int(visible_samples),show_channels=bool(show_channels))
    with st.connect() as c:
        if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():
            raise ValueError("Unknown session")
        c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",("selflearn_view:"+sid,json.dumps(view)))
    return view

def list_sessions(st):
    with st.connect() as c:
        return [dict(r) for r in c.execute("""SELECT s.id,s.name,s.updated,
            (SELECT COUNT(*) FROM selflearn_review h WHERE h.session_id=s.id AND h.undone IS NULL) AS reviewed
            FROM named_session s ORDER BY s.updated DESC,s.name_key""")]

def open_session(st,ident=None,name=None):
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
        cursor=c.execute("SELECT run,sha,row_index FROM selflearn_cursor WHERE session_id=?",(ident,)).fetchone()
        count=c.execute("SELECT COUNT(*) FROM selflearn_review WHERE session_id=? AND undone IS NULL",(ident,)).fetchone()[0]
        pref=c.execute("SELECT v FROM meta WHERE k=?",("selflearn_view:"+ident,)).fetchone()
        view=json.loads(pref["v"]) if pref else None
        return dict(row,cursor=dict(cursor) if cursor else None,reviewed=count,view=view)

def _cursor(c,sid,run,sha,index):
    if not c.execute("SELECT 1 FROM named_session WHERE id=?",(sid,)).fetchone():raise ValueError("Unknown session")
    c.execute("INSERT OR REPLACE INTO selflearn_cursor VALUES(?,?,?,?,?)",(sid,run,sha,index,time.time()))
    c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),sid))

def checkpoint(st,sid,run,sha,index):
    with st.connect() as c:_cursor(c,sid,run,sha,index)

def snapshot(st):
    out=defaultdict(list)
    with st.connect() as c:
        c.execute("BEGIN")
        rev=E.counter(c,"selflearn_review_revision")
        for r in c.execute("SELECT * FROM selflearn_review WHERE undone IS NULL ORDER BY seq"):
            z=dict(r);z["positive"]=json.loads(z["positive"]);out[z["sha"]].append(z)
    return rev,out

def apply(y,reviews):
    """Explicit human labels supersede automatic labels, newest answer wins."""
    result=np.asarray(y,np.int8).copy()
    mask=np.zeros(len(result),bool)
    for z in reviews:
        lo,hi=z["lo"],z["hi"]
        if not 0<=lo<=hi<len(result):raise ValueError("Human correction outside recording")
        mask[lo:hi+1]=True
        result[lo:hi+1]=0 if z["decision"]==1 else z["decision"]
        for a,b in z["positive"]:result[a:b+1]=1
    return result,mask

def _bump(c):
    c.execute("INSERT OR REPLACE INTO meta VALUES('selflearn_review_revision',?)",(json.dumps(E.counter(c,"selflearn_review_revision")+1),))
    E.bump(c,fit=False)

def save(st,sid,run,row,n,lo,hi,decision,positive,request):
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
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        existing=c.execute("SELECT * FROM selflearn_review WHERE request=?",(request,)).fetchone()
        if existing:
            expected=(sid,run,row["sha"],lo,hi,decision,json.dumps(spans))
            actual=tuple(existing[k] for k in ("session_id","run","sha","lo","hi","decision","positive"))
            if actual!=expected or existing["undone"] is not None:raise ValueError("Review request already used")
            return
        _cursor(c,sid,run,row["sha"],min(n-1,hi+1))
        c.execute("""INSERT INTO selflearn_review(session_id,run,sha,lo,hi,decision,positive,request,created)
            VALUES(?,?,?,?,?,?,?,?,?)""",(sid,run,row["sha"],lo,hi,decision,json.dumps(spans),request,time.time()))
        _bump(c)

def undo(st,sid):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row=c.execute("SELECT * FROM selflearn_review WHERE session_id=? AND undone IS NULL ORDER BY seq DESC LIMIT 1",(sid,)).fetchone()
        if row is None:return None
        c.execute("UPDATE selflearn_review SET undone=? WHERE seq=?",(time.time(),row["seq"]))
        _cursor(c,sid,row["run"],row["sha"],row["lo"])
        _bump(c)
        return dict(run=row["run"],sha=row["sha"],row_index=row["lo"])
