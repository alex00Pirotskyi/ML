"""Persistent named review workspaces sharing one corpus and teacher."""
from __future__ import annotations
import json
import secrets
import sqlite3
import time
import unicodedata

def normalize_name(name):
    name=unicodedata.normalize("NFKC",name).strip()
    if not name or len(name)>80 or any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("Use a session name of 1–80 visible characters")
    return name,name.casefold()

def migrate(st):
    """Exactly-once, in-place import of the legacy cursor and review history."""
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM meta WHERE k='named_sessions_v1'").fetchone():return
        old=c.execute("SELECT v FROM meta WHERE k='review_session'").fetchone()
        saved=json.loads(old["v"]) if old else None
        n=c.execute("SELECT COUNT(*) FROM review").fetchone()[0]
        if saved or n:
            now=time.time();ident=secrets.token_hex(16)
            name="Recovered session"
            c.execute("INSERT INTO named_session VALUES(?,?,?,?,?,?)",
                (ident,name,name.casefold(),now,now,json.dumps(saved or {})))
            c.execute("INSERT OR IGNORE INTO session_review SELECT seq,? FROM review",(ident,))
            if saved and saved.get("event_id") and (saved.get("seen") or saved.get("show_labels") or saved.get("revealed") or saved.get("inspection")):
                c.execute("INSERT OR IGNORE INTO review_exposure SELECT id FROM event WHERE id=?",(saved["event_id"],))
        # Remember already-exposed reviews across session boundaries and undo.
        c.execute("INSERT OR IGNORE INTO review_exposure SELECT DISTINCT event_id FROM review WHERE evidence=1")
        c.execute("INSERT INTO meta VALUES('named_sessions_v1','true')")

def summaries(st,ident=None):
    with st.connect() as c:
        q="""SELECT s.id,s.name,s.created,s.updated,
            COUNT(CASE WHEN r.quality='checked' AND r.fold IN (1,2,3)
                AND r.kind IN ('TAP','SWIPE') THEN h.seq END) reviewed,
            COALESCE(SUM(CASE WHEN r.quality='checked' AND r.fold IN (1,2,3)
                AND r.kind IN ('TAP','SWIPE') AND h.decision=1 THEN 1 ELSE 0 END),0) tap,
            COALESCE(SUM(CASE WHEN r.quality='checked' AND r.fold IN (1,2,3)
                AND r.kind IN ('TAP','SWIPE') AND h.decision=0 THEN 1 ELSE 0 END),0) not_tap,
            COALESCE(SUM(CASE WHEN r.quality='checked' AND r.fold IN (1,2,3)
                AND r.kind IN ('TAP','SWIPE') AND h.decision=-1 THEN 1 ELSE 0 END),0) unsure
            FROM named_session s LEFT JOIN session_review sr ON sr.session_id=s.id
            LEFT JOIN review h ON h.seq=sr.seq AND h.undone IS NULL
            LEFT JOIN event e ON e.id=h.event_id LEFT JOIN rec r ON r.sha=e.sha"""
        rows=c.execute(q+(" WHERE s.id=?" if ident is not None else "")+
                       " GROUP BY s.id ORDER BY s.updated DESC,s.name_key",
                       (ident,) if ident is not None else ()).fetchall()
    return [dict(r) for r in rows]

def create(st,name,checkpoint):
    name,key=normalize_name(name)
    now=time.time();ident=secrets.token_hex(16)
    try:
        with st.connect() as c:
            c.execute("INSERT INTO named_session VALUES(?,?,?,?,?,?)",
                      (ident,name,key,now,now,json.dumps(checkpoint,allow_nan=False)))
    except sqlite3.IntegrityError as e:
        raise ValueError("A session with that name already exists. Resume it or choose another name.") from e
    return ident

def checkpoint(st,ident):
    with st.connect() as c:
        r=c.execute("SELECT checkpoint FROM named_session WHERE id=?",(ident,)).fetchone()
        if r is None:raise KeyError(ident)
        return json.loads(r["checkpoint"])

def save(st,ident,data):
    data=dict(data,saved_at=time.time())
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        cur=c.execute("UPDATE named_session SET checkpoint=?,updated=? WHERE id=?",
                      (json.dumps(data,allow_nan=False),data["saved_at"],ident))
        if cur.rowcount!=1:raise KeyError(ident)
        if data.get("event_id") and data.get("seen"):
            c.execute("INSERT OR IGNORE INTO review_exposure SELECT id FROM event WHERE id=?",(data["event_id"],))
    return data
