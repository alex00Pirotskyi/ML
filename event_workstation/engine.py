"""Event identity, evidence and development-only recursive teacher.

No production labels, source data or firmware files are modified.
"""
from __future__ import annotations
import contextlib
import gzip
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "claude_labeling"))
import tap_signal as TS
import label_gestures as LG
from fold_split import load_roadmap, FILE_PLAN
from . import active

VERSION = "event-v1.1"
TRUTH_POLICY = "fixed-negative-folders-v1"
IMPACT_POLICY = "pointer-independent-impact-v1"
# Sensitive proposal thresholds, NOT TAP acceptance criteria.
IMPACT_MIN_EXCESS = .08
IMPACT_MIN_PROMINENCE = .06
IMPACT_SEPARATION_MS = 18.
HUMAN_WEIGHT = 8.
DEV = (1, 2, 3)
VALID = 4
FINAL = 0
POS = {"TAP", "SWIPE"}
NEG = {"FINGER", "WRIST", "ARM", "BAND", "NOTHING"}
OFFSETS = np.arange(-240, 401, 40)
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS impact_scan(sha TEXT PRIMARY KEY,policy TEXT NOT NULL,added INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rec(
 sha TEXT PRIMARY KEY,path TEXT NOT NULL,fold INTEGER NOT NULL,kind TEXT NOT NULL,
 subtype TEXT NOT NULL,quality TEXT NOT NULL,duration REAL NOT NULL,detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS event(
 id TEXT PRIMARY KEY,sha TEXT NOT NULL REFERENCES rec(sha),at REAL NOT NULL,
 role TEXT NOT NULL,source TEXT NOT NULL,beat TEXT NOT NULL,anchor INTEGER NOT NULL,
 seed INTEGER NOT NULL,audit INTEGER NOT NULL,feat BLOB NOT NULL,
 a REAL,b REAL,score REAL,auto INTEGER NOT NULL DEFAULT -1);
CREATE INDEX IF NOT EXISTS event_sha ON event(sha);
CREATE INDEX IF NOT EXISTS event_queue ON event(audit,seed,score);
CREATE TABLE IF NOT EXISTS review(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,event_id TEXT NOT NULL REFERENCES event(id),
 decision INTEGER NOT NULL CHECK(decision IN(-1,0,1)),evidence INTEGER NOT NULL,
 at REAL,created REAL NOT NULL,undone REAL,request TEXT NOT NULL UNIQUE);
CREATE UNIQUE INDEX IF NOT EXISTS active_review ON review(event_id) WHERE undone IS NULL;
CREATE TABLE IF NOT EXISTS learning_round(
 round INTEGER PRIMARY KEY, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_prediction(
 round INTEGER NOT NULL, event_id TEXT NOT NULL REFERENCES event(id),
 score REAL NOT NULL, PRIMARY KEY(round,event_id));
CREATE TABLE IF NOT EXISTS review_prediction(
 seq INTEGER PRIMARY KEY REFERENCES review(seq), round INTEGER NOT NULL, score REAL NOT NULL,
 prior INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS review_selection(
 seq INTEGER PRIMARY KEY REFERENCES review(seq), kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pattern(
 event_id TEXT PRIMARY KEY REFERENCES event(id), round INTEGER NOT NULL,
 cluster INTEGER NOT NULL, distance REAL NOT NULL, waveform REAL NOT NULL,
 compact REAL NOT NULL, eligible INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS pattern_cluster ON pattern(cluster);
CREATE INDEX IF NOT EXISTS pattern_eligible ON pattern(eligible);
CREATE TABLE IF NOT EXISTS named_session(
 id TEXT PRIMARY KEY,name TEXT NOT NULL,name_key TEXT UNIQUE NOT NULL,
 created REAL NOT NULL,updated REAL NOT NULL,checkpoint TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS session_review(
 seq INTEGER PRIMARY KEY REFERENCES review(seq),session_id TEXT NOT NULL REFERENCES named_session(id));
CREATE INDEX IF NOT EXISTS session_review_id ON session_review(session_id);
CREATE TABLE IF NOT EXISTS review_exposure(event_id TEXT PRIMARY KEY REFERENCES event(id));
CREATE TABLE IF NOT EXISTS gold_block(
 session_id TEXT NOT NULL REFERENCES named_session(id), block INTEGER NOT NULL,
 target INTEGER NOT NULL, created REAL NOT NULL, PRIMARY KEY(session_id,block));
CREATE TABLE IF NOT EXISTS gold_file(
 id TEXT PRIMARY KEY,session_id TEXT NOT NULL,block INTEGER NOT NULL,
 sha TEXT NOT NULL REFERENCES rec(sha),round INTEGER NOT NULL,
 tasks TEXT NOT NULL,opened REAL NOT NULL,finished REAL,outcome TEXT,
 FOREIGN KEY(session_id,block) REFERENCES gold_block(session_id,block));
CREATE UNIQUE INDEX IF NOT EXISTS gold_active_file ON gold_file(session_id) WHERE finished IS NULL;
CREATE INDEX IF NOT EXISTS gold_file_round ON gold_file(sha,round);
CREATE TABLE IF NOT EXISTS gold_exposure(sha TEXT PRIMARY KEY REFERENCES rec(sha),created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS gold_mining(
 event_id TEXT PRIMARY KEY REFERENCES event(id),student_id TEXT NOT NULL,priority REAL NOT NULL,reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gold_hard_negative(
 sha TEXT NOT NULL REFERENCES rec(sha),at REAL NOT NULL,student_id TEXT NOT NULL,PRIMARY KEY(sha,at));
CREATE TABLE IF NOT EXISTS frozen_audit(
 id TEXT PRIMARY KEY,session_id TEXT NOT NULL REFERENCES named_session(id),
 round INTEGER NOT NULL,revision INTEGER NOT NULL,fit_revision INTEGER NOT NULL,
 created REAL NOT NULL,finished REAL,status TEXT NOT NULL,seed TEXT NOT NULL,
 population TEXT NOT NULL,result TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS only_one_frozen_audit ON frozen_audit(status) WHERE status='active';
CREATE TABLE IF NOT EXISTS frozen_sample(
 run_id TEXT NOT NULL REFERENCES frozen_audit(id),ordinal INTEGER NOT NULL,
 event_id TEXT NOT NULL REFERENCES event(id),sha TEXT NOT NULL REFERENCES rec(sha),
 expected INTEGER NOT NULL,decision INTEGER,request TEXT,answered REAL,
 PRIMARY KEY(run_id,ordinal),UNIQUE(run_id,event_id),UNIQUE(run_id,sha));
CREATE INDEX IF NOT EXISTS frozen_sample_sha ON frozen_sample(sha);
CREATE TABLE IF NOT EXISTS zone_file(
 id TEXT PRIMARY KEY,session_id TEXT NOT NULL REFERENCES named_session(id),
 sha TEXT NOT NULL REFERENCES rec(sha),run TEXT NOT NULL,tasks TEXT NOT NULL,
 opened REAL NOT NULL,finished REAL);
CREATE UNIQUE INDEX IF NOT EXISTS zone_active_session ON zone_file(session_id) WHERE finished IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS zone_active_recording ON zone_file(sha) WHERE finished IS NULL;
CREATE TABLE IF NOT EXISTS zone_review(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,plan_id TEXT NOT NULL REFERENCES zone_file(id),
 sha TEXT NOT NULL REFERENCES rec(sha),task TEXT NOT NULL,
 lo INTEGER NOT NULL,hi INTEGER NOT NULL,decision INTEGER NOT NULL CHECK(decision IN(-1,0,1)),
 positive TEXT NOT NULL,request TEXT NOT NULL UNIQUE,created REAL NOT NULL,undone REAL);
CREATE INDEX IF NOT EXISTS zone_review_sha ON zone_review(sha,undone);
CREATE UNIQUE INDEX IF NOT EXISTS zone_review_active_task ON zone_review(plan_id,task) WHERE undone IS NULL;
CREATE TABLE IF NOT EXISTS selflearn_cursor(
 session_id TEXT PRIMARY KEY REFERENCES named_session(id),run TEXT,sha TEXT,row_index INTEGER NOT NULL DEFAULT 0,
 updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS selflearn_review(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,session_id TEXT NOT NULL REFERENCES named_session(id),
 run TEXT NOT NULL,sha TEXT NOT NULL,lo INTEGER NOT NULL,hi INTEGER NOT NULL,
 decision INTEGER NOT NULL CHECK(decision IN(-1,0,1)),positive TEXT NOT NULL,
 request TEXT NOT NULL UNIQUE,created REAL NOT NULL,undone REAL);
CREATE INDEX IF NOT EXISTS selflearn_review_sha ON selflearn_review(sha,undone,seq);
CREATE TABLE IF NOT EXISTS selflearn_device_cursor(
 session_id TEXT NOT NULL REFERENCES named_session(id),client_id TEXT NOT NULL,
 run TEXT,sha TEXT,row_index INTEGER NOT NULL,updated REAL NOT NULL,
 PRIMARY KEY(session_id,client_id));
CREATE TABLE IF NOT EXISTS selflearn_lease(
 run TEXT NOT NULL,sha TEXT NOT NULL,session_id TEXT NOT NULL REFERENCES named_session(id),
 client_id TEXT NOT NULL,expires REAL NOT NULL,
 PRIMARY KEY(run,sha),UNIQUE(session_id,client_id));
CREATE TABLE IF NOT EXISTS selflearn_review_client(
 seq INTEGER PRIMARY KEY REFERENCES selflearn_review(seq),client_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS selflearn_contact_review(
 seq INTEGER PRIMARY KEY REFERENCES selflearn_review(seq),peak INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS selflearn_contact_split(
 seq INTEGER PRIMARY KEY REFERENCES selflearn_contact_review(seq),proposals TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS selflearn_contact_edge(
 seq INTEGER PRIMARY KEY REFERENCES selflearn_contact_review(seq),anchor INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS selflearn_auto_review(
 seq INTEGER PRIMARY KEY REFERENCES selflearn_review(seq),batch TEXT NOT NULL,
 teacher REAL NOT NULL,selflearn REAL NOT NULL);
CREATE INDEX IF NOT EXISTS selflearn_auto_batch ON selflearn_auto_review(batch);
"""
def digest(b): return hashlib.sha256(b).hexdigest()

def _json_scalar(value):
    """Normalize scientific scalar values, without hiding invalid data."""
    if isinstance(value, np.generic):
        native = value.item()
        if isinstance(native, (bool, int, float, str)) or native is None:
            return native
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # Keep strict non-finite rejection. Do not stringify unknown objects
    # or turn numeric/boolean metrics into strings.
    payload = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=_json_scalar)
    tmp.write_text(payload)
    tmp.replace(path)

def raw(path):
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()

def read_df(path, sha=None):
    data = raw(path)
    if sha is not None and digest(data) != sha:
        raise RuntimeError("Recording changed since scan: " + path.name)
    df = pd.read_csv(io.BytesIO(data), low_memory=False)
    return df, digest(data)

def finite(df, names):
    if not set(names) <= set(df.columns):
        raise ValueError("missing fields: " + ", ".join(sorted(set(names)-set(df.columns))))
    a = df[list(names)].to_numpy(np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a

def subtype(folder,name):
    s=name.lower().replace("_","")
    if folder=="FINGER":
        return "fist" if "fist" in s else "finger"
    if folder=="WRIST" and "taponhand" in s: return "hand"
    if folder=="TAP":
        for a,b in (("double","double"),("240bpm","fast240"),("soft","soft"),("slowpinch","slowpinch")):
            if a in s:return b
        return "normal"
    return folder.lower()

class State:
    def __init__(self,path):
        self.path=Path(path).resolve()
        self.path.mkdir(parents=True,exist_ok=True)
        self.db=self.path/"events.sqlite3"
        with self.connect() as c:
            c.executescript(SCHEMA)
            c.execute("INSERT OR IGNORE INTO meta VALUES('version',?)",(VERSION,))
            if c.execute("SELECT v FROM meta WHERE k='version'").fetchone()[0]!=VERSION:
                raise RuntimeError("Use a new state directory for this event schema")
            # Legacy counters are a conservative baseline. From this point
            # audit-only answers do not advance the fitting revision.
            for new,old,default in (("fit_revision","review_revision","0"),
                    ("teacher_fit_revision","teacher_revision","-1"),
                    ("acceptance_revision","teacher_revision","-1")):
                row=c.execute("SELECT v FROM meta WHERE k=?",(old,)).fetchone()
                c.execute("INSERT OR IGNORE INTO meta VALUES(?,?)",(new,row[0] if row else default))
    @contextlib.contextmanager
    def connect(self):
        c=sqlite3.connect(self.db,timeout=60)
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        try: yield c; c.commit()
        except BaseException: c.rollback(); raise
        finally: c.close()
    def get(self,k,default=None):
        with self.connect() as c:
            r=c.execute("SELECT v FROM meta WHERE k=?",(k,)).fetchone()
            return json.loads(r[0]) if r else default
    def set(self,k,v):
        with self.connect() as c:
            c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",(k,json.dumps(v,allow_nan=False)))

def apply_truth_policy(st):
    """In-place metadata migration under the worker job lock.

    Retain candidate IDs, human TAP/SWIPE decisions and all historical
    review rows. No source rescan and no change to the reserved folds.
    """
    if st.get("final_used") or st.get("truth_policy")==TRUTH_POLICY:return False
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        # Old versions allowed a contradictory manual answer to quarantine
        # a negative file. The protocol now explicitly fixes its identity.
        c.execute("""UPDATE rec SET quality='checked' WHERE quality='conflict'
            AND kind IN ('FINGER','WRIST','ARM','BAND','NOTHING')
            AND EXISTS (SELECT 1 FROM event e JOIN review h ON h.event_id=e.id
                        WHERE e.sha=rec.sha AND h.decision=1 AND h.undone IS NULL)""")
        c.execute("""UPDATE event SET seed=0,audit=0 WHERE sha IN
            (SELECT sha FROM rec WHERE kind IN ('FINGER','WRIST','ARM','BAND','NOTHING'))""")
        c.execute("""UPDATE event SET seed=-1 WHERE seed=0 AND sha IN
            (SELECT sha FROM rec WHERE kind IN ('TAP','SWIPE'))""")
        c.execute("UPDATE event SET auto=-1,score=NULL")
        c.execute("INSERT OR REPLACE INTO meta VALUES('gate','{}')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('teacher_revision','-1')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('teacher_fit_revision','-1')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('acceptance_revision','-1')")
        # Keep prior model artifacts but do not advertise a model fit under
        # the superseded policy as the latest valid student.
        c.execute("DELETE FROM meta WHERE k='latest_student'")
        c.execute("INSERT OR REPLACE INTO meta VALUES('truth_policy',?)",(json.dumps(TRUTH_POLICY),))
    print("TRUTH POLICY: TAP/SWIPE review only; all trusted negative files locked to 0",flush=True)
    return True

def data_path(rel):
    p=(ROOT/"DATA"/rel).resolve()
    base=(ROOT/"DATA"/"DATA_TAP").resolve()
    if not p.is_relative_to(base): raise ValueError("outside DATA_TAP")
    return p

def event_features(s,p,at):
    # Teacher sees complete OFFLINE morphology, not pointer, folder, person,
    # filename, metronome or timestamps. No pointer-conditioned baseline.
    t=s["t"]
    v=np.concatenate([p["exL"].reshape(len(t),18),p["exE"].reshape(len(t),15)/10,
                      p["ex"],np.log1p(s["wl"])/5],axis=1)
    grid=at+OFFSETS
    result=np.stack([np.interp(grid,t,v[:,i]) for i in range(v.shape[1])],axis=1)
    return result.astype("<f4").ravel()

class ContactModel:
    """Same fixed contact ensemble, one thread per prediction for small recordings."""
    def __init__(self):
        self._model=LG.contact_models()
        self.spec=self._model.spec
    def predict(self,X,group):
        return np.mean([m.predict(X,num_threads=1) for m in self._model.m],axis=0),-1

def contact_quality(df,model):
    fields=TS.WL_COLS+[f"p_core->wl_{k}[CH{c}]" for k in ("head","tail") for c in (1,2,3)]
    fields+=TS.EMG_COLS+[f"p_core->emg_psd_mean[CH{c}][{z}]" for c in (1,2,3) for z in range(5)]
    finite(df,fields)
    F,g,_=LG.channel_features(df)
    lab,score=LG.channel_labels(F,model,None)
    if not np.isfinite(score).all(): raise ValueError("contact model nonfinite")
    if np.any((lab==2).sum(axis=1)>=2): return "disconnected"
    return "checked"

def tight_bounds(t,p,k,axis):
    # Use the measured half-power region, not an arbitrary four-row
    # extension. A narrow or poorly sampled event can be untrainable.
    h=float(p["ex"][k,axis])
    v=p["ex"][:,axis]
    if h<0.2:return None,None
    a=b=k
    while a>0 and t[a-1]>=t[k]-10 and v[a-1]>=h-.3:a-=1
    while b+1<len(t) and t[b+1]<=t[k]+40 and v[b+1]>=h-.3:b+=1
    return float(t[a]),float(t[b])

def proposals(df,sha,folder,name):
    finite(df,["Timestamp"]+TS.ACC_COLS+TS.EMG_COLS+TS.WL_COLS)
    s=TS.signals(df)
    t=s["t"]
    if len(t)<20 or np.any(np.diff(t)<0) or t[-1]<=0:
        raise ValueError("bad timestamps or short recording")
    # Existing repaired-pointer roles, but NOT legacy pretrained TAP teacher:
    # that teacher's other folds may include our reserved fold 0 or fold 4.
    _,J,q=TS.label(s,folder,name,opts="legacy")
    p=TS.prepare(s)
    ev=[]
    for r in J.to_dict("records"):
        k=int(r["k"]);at=float(r["t"]);axis=int(r["axis"])
        role=str(r["role"]);beat=str(r.get("beat",""))
        a,b=tight_bounds(t,p,k,axis)
        seed=-1
        if folder in NEG:seed=0
        elif folder in POS:
            # Ultra-tight initial seed. Pointer-aligned contact, a stricter
            # morphology gate, at least one active EMG channel, good file
            # agreement. This is silver evidence, never human gold.
            if (role=="contact" and bool(r.get("strict",False)) and
                max(float(r.get("m"+str(i),0)) for i in (1,2,3))>=2
                and q.get("agreement",0)>=.6 and not q.get("starts_down",False)
                and a is not None and b-a>=1000/225*3):
                seed=1
            # Off-beat, release and unpressed candidates in positive files
            # are not ground-truth negatives. Keep unresolved until reviewed.
        ev.append(dict(at=at,role=role,beat=beat,anchor=int(a is not None),
                       seed=seed,source="jolt",a=a,b=b))
    # Additional independent low-amplitude ACC and EMG candidates.
    # No identity is assumed from either. Distinct events are not merged
    # transitively; preserve existing repaired jolt anchors.
    grid=np.arange(0,t[-1]+.01,5.)
    if len(grid)>3:
        for signal,src,height,prom in ((p["ex"].max(1),"weak_acc",.20,.12),
              (p["exE"].mean(2).max(1),"emg",1.5,1.0)):
            z=np.interp(grid,t,signal)
            ix,_=find_peaks(z,height=height,prominence=prom,distance=8)
            for i in ix:
                at=float(grid[i])
                if any(abs(e["at"]-at)<=25 for e in ev):continue
                k=int(np.argmin(abs(t-at)));axis=int(np.argmax(p["ex"][k]))
                a,b=tight_bounds(t,p,k,axis) if src=="weak_acc" else (None,None)
                ev.append(dict(at=at,role="other",beat="",anchor=int(a is not None),
                    seed=0 if folder in NEG else -1,source=src,a=a,b=b))
    down,up,_=TS.presses(t,s["ptr"])
    delay=float(q.get("delay",20))
    if not math.isfinite(delay):delay=20
    if folder in POS:
        for d in down:
            at=float(np.clip(d+delay,0,t[-1]))
            if not any(abs(e["at"]-at)<=90 for e in ev):
                ev.append(dict(at=at,role="missing_contact",beat="",anchor=0,
                               seed=-1,source="pointer",a=None,b=None))
        lag=q.get("beat_lag",float("nan"));spread=q.get("beat_spread",float("nan"))
        if np.isfinite(lag) and np.isfinite(spread) and spread<=150:
            for beat in TS.beats(t,s["met"]):
                at=float(beat+lag)
                if 0<at<t[-1] and not any(abs(e["at"]-at)<=90 for e in ev):
                    ev.append(dict(at=at,role="missing_contact",beat="on_empty",anchor=0,
                                   seed=-1,source="beat",a=None,b=None))
    out=[]
    for e in sorted(ev,key=lambda x:x["at"]):
        at=e["at"]
        ident=digest(f"{VERSION}:{sha}:{at:.6f}:{e['source']}".encode())
        # Stratified random audit selection is independent of review results.
        audit=int(folder in POS and int(ident[:8],16)%100<15)
        out.append((ident,sha,at,e["role"],e["source"],e["beat"],e["anchor"],
                    e["seed"],audit,event_features(s,p,at).tobytes(),e["a"],e["b"]))
    return out,float(t[-1]),str(q.get("tier","unknown"))

def impact_proposals(df,sha,kind,existing):
    """High-recall discovery over the entire recording, independent of PointerState.

    Each axis contributes local maxima relative to its quiet sensor baseline.
    The low thresholds are proposal-only and must be audited on real data.
    Existing IDs/answers are never replaced or merged.
    """
    s=TS.signals(df);p=TS.prepare(s);t=s["t"];ex=p["ex"]
    if len(t)<3:return []
    quiet=p["quiet"]
    cand=[]
    for axis in range(3):
        v=ex[:,axis]
        noise=1.4826*np.median(np.abs(v[quiet]-np.median(v[quiet])))
        height=max(IMPACT_MIN_EXCESS,2.5*float(noise))
        prominence=max(IMPACT_MIN_PROMINENCE,1.5*float(noise))
        ix,_=find_peaks(v,height=height,prominence=prominence,plateau_size=1)
        cand.extend((float(v[k]),int(k),axis) for k in ix)
    # Collapse only near-identical peaks across axes, keeping the stronger
    # hypothesis. Never collapse distinct existing, reviewed or audit IDs.
    old=np.sort(np.asarray(existing,float))
    chosen=[];out=[]
    for h,k,axis in sorted(cand,key=lambda x:(-x[0],x[1],x[2])):
        at=float(t[k]);i=np.searchsorted(old,at-IMPACT_SEPARATION_MS)
        if i<len(old) and old[i]<=at+IMPACT_SEPARATION_MS:continue
        if any(abs(at-x)<=IMPACT_SEPARATION_MS for x in chosen):continue
        chosen.append(at)
        a,b=TS.top_block(t,ex[:,axis],k,h,max_rows=9)
        ident=digest(f"{VERSION}:{sha}:{at:.6f}:impact_v1".encode())
        audit=int(kind in POS and int(ident[:8],16)%100<15)
        out.append((ident,sha,at,"other","impact_v1","",1,
                    0 if kind in NEG else -1,audit,event_features(s,p,at).tobytes(),
                    float(t[a]),float(t[b])))
    return sorted(out,key=lambda row:row[2])

def expand_impacts(st):
    """Resumable append-only upgrade under the existing worker lock.
    No source writes, no holdout reads, no changes to existing review IDs.
    """
    if st.get("final_used"):raise RuntimeError("Final fold already opened")
    if st.get("impact_policy")==IMPACT_POLICY:return False
    with st.connect() as c:
        rows=[dict(r) for r in c.execute("""SELECT r.* FROM rec r
            LEFT JOIN impact_scan x ON x.sha=r.sha AND x.policy=?
            WHERE r.quality='checked' AND r.fold IN (1,2,3)
            AND x.sha IS NULL ORDER BY r.sha""",(IMPACT_POLICY,))]
    added=0
    for i,r in enumerate(rows,1):
        df,_=read_df(data_path(r["path"]),r["sha"])
        with st.connect() as c:
            old=[v[0] for v in c.execute("SELECT at FROM event WHERE sha=?",(r["sha"],))]
        extra=impact_proposals(df,r["sha"],r["kind"],old)
        with st.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.executemany("INSERT OR IGNORE INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",extra)
            c.execute("INSERT OR REPLACE INTO impact_scan VALUES(?,?,?)",(r["sha"],IMPACT_POLICY,len(extra)))
        added+=len(extra)
        if i%50==0 or i==len(rows):print("IMPACT EXPANSION",i,len(rows),"new candidates",added,flush=True)
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("UPDATE event SET auto=-1,score=NULL")
        c.execute("DELETE FROM pattern")
        c.execute("DELETE FROM gold_mining")
        c.execute("DELETE FROM gold_hard_negative")
        c.execute("INSERT OR REPLACE INTO meta VALUES('teacher_fit_revision','-1')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('acceptance_revision','-1')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('gate','{}')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('impact_policy',?)",(json.dumps(IMPACT_POLICY),))
    print("IMPACT EXPANSION COMPLETE",added,"new candidates; existing reviews preserved",flush=True)
    return True

def scan(st):
    roadmap=ROOT/"DATA"/"fold_roadmap_files.json"
    fingerprint=digest(roadmap.read_bytes())
    old=st.get("roadmap")
    if old is not None and old!=fingerprint:
        raise RuntimeError("File roadmap changed; create new state or migrate explicitly")
    st.set("roadmap",fingerprint)
    client=load_roadmap(roadmap,ROOT/"DATA")
    if client.plan!=FILE_PLAN or client.n_folds!=5:raise RuntimeError("need five gesture-aware file folds")
    client.get_split(FINAL,"DATA_TAP");client.get_split(VALID,"DATA_TAP")
    records=client.get_records("DATA_TAP")
    seen={}
    counts={"files":0,"added":0,"disconnected":0,"errors":0,"final_reserved":0}
    # Check content for all records including final; do not read final signals.
    # Freeze actual decompressed content before creating any review candidates.
    manifest=[]
    for r in records:
        if r.category not in POS|NEG:continue
        path=r.path.resolve()
        if not path.is_file():raise RuntimeError("Missing roadmap recording: "+str(path))
        rel=str(path.relative_to(ROOT/"DATA"))
        sha=digest(raw(path))
        info=client.get_file_info(path,"DATA_TAP")
        if info.organized_content_sha256 and sha!=info.organized_content_sha256:
            raise RuntimeError("Roadmap content hash mismatch: "+path.name)
        if sha in seen:
            if seen[sha]!=(r.fold_id,r.category):raise RuntimeError("Duplicate crosses folds or category")
            continue
        seen[sha]=(r.fold_id,r.category)
        manifest.append((sha,rel,r.fold_id,r.category))
    mf=digest(json.dumps(sorted(manifest)).encode())
    if st.get("manifest") not in (None,mf):raise RuntimeError("Recording inventory changed; use a new state")
    st.set("manifest",mf)
    print('INVENTORY VERIFIED',len(manifest),'unique file hashes',flush=True)
    contact=ContactModel()
    for sha,rel,fold,kind in manifest:
        counts["files"]+=1
        path=data_path(rel)
        with st.connect() as c:
            row=c.execute("SELECT quality FROM rec WHERE sha=?",(sha,)).fetchone()
        if row is not None and row["quality"]!="error":continue
        if fold==FINAL:
            with st.connect() as c:
                c.execute("INSERT OR IGNORE INTO rec VALUES(?,?,?,?,?,?,?,?)",
                          (sha,rel,fold,kind,subtype(kind,path.name),"reserved",0,"final holdout"))
            counts["final_reserved"]+=1
            continue
        try:
            df,_=read_df(path,sha)
            quality=contact_quality(df,contact)
            if quality=="checked":
                ev,dur,detail=proposals(df,sha,kind,path.name)
            else:
                ev=[];dur=0;detail="at least two confidently OFF channels"
                counts["disconnected"]+=1
            with st.connect() as c:
                c.execute("DELETE FROM event WHERE sha=?",(sha,))
                c.execute("INSERT OR REPLACE INTO rec VALUES(?,?,?,?,?,?,?,?)",
                           (sha,rel,fold,kind,subtype(kind,path.name),quality,dur,detail))
                c.executemany("INSERT INTO event(id,sha,at,role,source,beat,anchor,seed,audit,feat,a,b) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",ev)
            counts["added"]+=len(ev)
        except Exception as exc:
            counts["errors"]+=1
            with st.connect() as c:
                c.execute("INSERT OR REPLACE INTO rec VALUES(?,?,?,?,?,?,?,?)",
                          (sha,rel,fold,kind,subtype(kind,path.name),"error",0,str(exc)[:500]))
            print("QUARANTINED",path.name,str(exc),flush=True)
        if counts["files"]%50==0:print("SCAN",counts,flush=True)
    with st.connect() as c:
        stats=[dict(r) for r in c.execute("SELECT fold,quality,COUNT(*) AS files FROM rec GROUP BY fold,quality")]
        n=c.execute("SELECT COUNT(*) FROM event e JOIN rec r ON r.sha=e.sha WHERE r.fold IN(1,2,3) AND r.quality='checked'").fetchone()[0]
    if not n:raise RuntimeError("No eligible development candidates")
    st.set("scan_complete",True)
    print("SCAN COMPLETE",counts,stats,flush=True)

SELECT = """SELECT e.*,r.fold,r.kind,r.subtype,r.path,r.quality,r.detail,
                  h.decision AS human,h.seq AS review_seq,h.evidence AS evidence,h.at AS human_at
             FROM event e JOIN rec r ON r.sha=e.sha
             LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL AND r.kind IN ('TAP','SWIPE')
             WHERE r.quality='checked'"""

LIGHT = SELECT.replace("e.*", "e.id,e.sha,e.at,e.role,e.source,e.beat,e.anchor,e.seed,e.audit,e.a,e.b,e.score,e.auto")

def revision(c):
    row=c.execute("SELECT v FROM meta WHERE k='review_revision'").fetchone()
    return int(json.loads(row[0])) if row else 0

def counter(c,key,default=0):
    r=c.execute("SELECT v FROM meta WHERE k=?",(key,)).fetchone()
    return int(json.loads(r[0])) if r else default

def bump(c,fit=False):
    c.execute("INSERT OR REPLACE INTO meta VALUES('review_revision',?)",(json.dumps(revision(c)+1),))
    if fit:
        c.execute("INSERT OR REPLACE INTO meta VALUES('fit_revision',?)",(json.dumps(counter(c,"fit_revision")+1),))

def decision(r, allow_auto=True):
    if r["kind"] in NEG:return 0
    if r["human"] is not None:return int(r["human"])
    if r["seed"]!=-1:return int(r["seed"])
    return int(r["auto"]) if allow_auto else -1

# Provisional triage for ordinary development events. Scores are not
# calibrated probabilities. Never feed these suggestions back into teacher fit.
REVIEW_AUTO_LOW=0.25
REVIEW_AUTO_HIGH=0.85

def confidence_label(r):
    if r["kind"] not in POS or r["audit"] or r["human"] is not None:return None
    score=r["score"]
    if score is None or not math.isfinite(score):return None
    # Scores alone must not hide new weak/missed impacts or contradictory
    # contact evidence. Keep the old strict verified acceptance separate.
    role=r["role"];beat=r["beat"]
    protected=role in ("contact","weak","second","recovered","missing_contact","verified") or beat=="on_empty"
    if score<REVIEW_AUTO_LOW and not protected and r["seed"]!=1 and role in ("release","inpress"):
        return 0
    if score>REVIEW_AUTO_HIGH and r["seed"]==1 and r["anchor"] and role=="contact" and beat!="off":
        return 1
    return None

def wilson_lower(ok,n):
    if not n:return 0.
    z=1.96;p=ok/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)

def eligible(r,cls):
    if cls==1:
        return r["kind"] in POS and r["anchor"] and (r["role"] in ("contact","weak","second","recovered") or r["beat"]=="on_empty")
    return False  # negative folders are already fixed; no auto-negative promotion in TAP/SWIPE

def learning_snapshot(c,rnd,baseline=False):
    # Called in the same transaction that publishes a teacher, or once to
    # capture the last deployed teacher when upgrading an existing state.
    # Never invent missing historical predictions.
    if c.execute("SELECT 1 FROM learning_round WHERE round=?",(rnd,)).fetchone():return
    row=c.execute("""SELECT COUNT(*) total,
        COALESCE(SUM(h.seq IS NOT NULL),0) reviewed,
        COALESCE(SUM(h.decision IN (0,1)),0) human_binary,
        COALESCE(SUM(h.decision=-1),0) unsure,
        COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=-1),0) unresolved,
        COALESCE(SUM(e.auto>=0 AND h.seq IS NULL),0) promoted,
        COALESCE(SUM(e.auto=1 AND h.seq IS NULL AND e.seed=-1),0) promoted_tap,
        COALESCE(SUM(e.auto=0 AND h.seq IS NULL AND e.seed=-1),0) promoted_not_tap,
        COALESCE(SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.score IS NOT NULL),0) scored_unresolved,
        COALESCE(SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.score>=.98),0) likely_tap,
        COALESCE(SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.score<=.02),0) likely_non_event,
        COALESCE(SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.score BETWEEN .25 AND .75),0) ambiguous
        FROM event e JOIN rec r ON r.sha=e.sha
        LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
        WHERE r.quality='checked' AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE')""").fetchone()
    data=dict(row,round=rnd,baseline=bool(baseline),recorded_at=time.time(),review_revision=revision(c))
    # Known negative files are an event-level diagnostic, not firmware FP/min.
    neg=c.execute("""SELECT COUNT(e.score) n,COALESCE(SUM(e.score>=.85),0) high
        FROM event e JOIN rec r ON r.sha=e.sha WHERE r.quality='checked'
        AND r.fold IN (1,2,3) AND r.kind IN ('FINGER','WRIST','ARM','BAND','NOTHING')""").fetchone()
    data.update(negative_scored=neg["n"],negative_high=neg["high"])
    c.execute("INSERT INTO learning_round VALUES(?,?)",(rnd,json.dumps(data,allow_nan=False)))
    c.execute("""INSERT INTO audit_prediction(round,event_id,score)
        SELECT ?,e.id,e.score FROM event e JOIN rec r ON r.sha=e.sha
        WHERE e.audit=1 AND e.score IS NOT NULL AND r.quality='checked'
        AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE')""",(rnd,))

def learning_baseline(st):
    # An existing completed teacher predates the dashboard. Only its current
    # scores are recoverable; earlier rounds are explicitly not reconstructed.
    with st.connect() as c:
        row=c.execute("SELECT v FROM meta WHERE k='round'").fetchone()
        if not row:return
        rnd=int(json.loads(row[0]))
        if rnd<=0:return
        if c.execute("SELECT 1 FROM learning_round WHERE round=?",(rnd,)).fetchone():return
        if c.execute("SELECT 1 FROM event WHERE score IS NOT NULL LIMIT 1").fetchone():
            learning_snapshot(c,rnd,baseline=True)

def teacher_quality(st):
    """Current published out-of-fold scores, compared with active human labels.

    Selected assisted reviews are diagnostic, not independent accuracy.
    Blind monitoring is reported separately; neither includes the final fold.
    Committee metrics concern unreviewed normal candidates, not physical taps.
    """
    with st.connect() as c:
        c.execute("BEGIN")
        rnd=counter(c,"round");rev=revision(c)
        scope="r.quality='checked' AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE')"
        reviewed=""" FROM review h JOIN event e ON e.id=h.event_id
            JOIN rec r ON r.sha=e.sha WHERE h.undone IS NULL
            AND h.decision IN (0,1) AND e.score IS NOT NULL AND """+scope
        def agreement(extra=""):
            row=c.execute("""SELECT COUNT(*) n,
                COALESCE(SUM(h.decision=1 AND e.score>=.5),0) tp,
                COALESCE(SUM(h.decision=0 AND e.score<.5),0) tn,
                COALESCE(SUM(h.decision=1 AND e.score<.5),0) fn,
                COALESCE(SUM(h.decision=0 AND e.score>=.5),0) fp
                """+reviewed+extra).fetchone()
            d=dict(row);pos=d["tp"]+d["fn"];neg=d["tn"]+d["fp"]
            d["correct"]=d["tp"]+d["tn"]
            d["agreement"]=d["correct"]/d["n"] if d["n"] else None
            d["tap_recall"]=d["tp"]/pos if pos else None
            d["not_tap_recall"]=d["tn"]/neg if neg else None
            d["balanced"]=(d["tap_recall"]+d["not_tap_recall"])/2 if pos and neg else None
            return d
        human=agreement()
        blind=agreement(" AND e.audit=1 AND h.evidence=0 AND substr(e.id,9,1) IN ('8','9','a','b','c','d','e','f')")
        committee=dict(c.execute("""SELECT COUNT(*) n,
            COALESCE(SUM((p.waveform>=.5)!=(p.compact>=.5)),0) disagree,
            COALESCE(SUM(ABS(p.waveform-p.compact)>=.15),0) score_gap,
            COALESCE(SUM(e.score BETWEEN .25 AND .75),0) uncertain
            FROM pattern p JOIN event e ON e.id=p.event_id JOIN rec r ON r.sha=e.sha
            LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
            WHERE p.round=? AND e.score IS NOT NULL AND h.seq IS NULL AND e.audit=0 AND """+scope,(rnd,)).fetchone())
        accepted=dict(c.execute("""SELECT COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=1),0) tap,
            COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=0),0) not_tap,
            COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=-1),0) unknown
            FROM event e JOIN rec r ON r.sha=e.sha
            LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL WHERE """+scope).fetchone())
        return {"round":rnd,"review_revision":rev,"fit_revision":counter(c,"fit_revision"),
                "teacher_fit_revision":counter(c,"teacher_fit_revision",-1),
                "acceptance_revision":counter(c,"acceptance_revision",-1),
                "human":human,"blind":blind,"committee":committee,"accepted":accepted,
                "threshold":.5}

def learning_history(st,limit=10):
    # Same currently active, binary, evidence-hidden audits for every
    # displayed round; compare only candidates scored in ALL these rounds.
    # They are withheld from all teacher fitting but also used by the
    # promotion gate, so this is development feedback, not a final test.
    with st.connect() as c:
        records=list(c.execute("SELECT round,report FROM learning_round ORDER BY round DESC LIMIT ?",(limit,)))[::-1]
        history=[json.loads(r["report"]) for r in records]
        if not history:return {"rounds":[],"cohort":{"n":0,"tap":0,"not_tap":0},"reviewed_predictions":[]}
        ids=[r["round"] for r in records];marks=",".join("?" for _ in ids)
        pairs=list(c.execute(f"""SELECT a.round,a.event_id,a.score,h.decision
            FROM audit_prediction a JOIN review h ON h.event_id=a.event_id
            JOIN event e ON e.id=a.event_id JOIN rec r ON r.sha=e.sha
            WHERE a.round IN ({marks}) AND h.undone IS NULL AND h.evidence=0
            AND h.decision IN (0,1) AND e.audit=1 AND substr(e.id,9,1) IN ('8','9','a','b','c','d','e','f') AND r.quality='checked'
            AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE')""",ids))
        samples={}
        for r in pairs:
            samples.setdefault(r["event_id"],{})[r["round"]]=(float(r["score"]),int(r["decision"]))
        common=[v for v in samples.values() if all(i in v for i in ids)]
        n=len(common);pos=sum(v[ids[0]][1] for v in common);neg=n-pos
        for out in history:
            vals=[v[out["round"]] for v in common]
            tp=sum(s>=.5 and y==1 for s,y in vals);tn=sum(s<.5 and y==0 for s,y in vals)
            out["audit"]={"n":n,"correct":tp+tn,"agreement":(tp+tn)/n if n else None,
                "balanced":.5*(tp/pos+tn/neg) if pos and neg else None,
                "tap_recall":tp/pos if pos else None,"not_tap_recall":tn/neg if neg else None,
                "brier":sum((s-y)**2 for s,y in vals)/n if n else None}
        interaction=list(c.execute(f"""SELECT p.round,COUNT(*) AS n,
            SUM((p.score>=.5)=h.decision) AS correct,
            SUM(h.evidence=0 AND e.audit=1) AS blind
            FROM review_prediction p JOIN review h ON h.seq=p.seq
            JOIN event e ON e.id=h.event_id JOIN rec r ON r.sha=e.sha
            WHERE p.round IN ({marks}) AND h.undone IS NULL AND h.decision IN (0,1)
            AND r.quality='checked' AND r.kind IN ('TAP','SWIPE') AND r.fold IN (1,2,3)
            GROUP BY p.round ORDER BY p.round""",ids))
        discovery=list(c.execute(f"""SELECT p.round,COUNT(*) n,
            SUM(h.decision=1) tap,SUM(h.decision=0) not_tap,SUM(h.decision=-1) unsure
            FROM review_prediction p JOIN review_selection q ON q.seq=p.seq
            JOIN review h ON h.seq=p.seq JOIN event e ON e.id=h.event_id JOIN rec r ON r.sha=e.sha
            WHERE p.round IN ({marks}) AND q.kind='discovery' AND h.undone IS NULL
            AND r.quality='checked' AND r.kind IN ('TAP','SWIPE') AND r.fold IN (1,2,3)
            GROUP BY p.round ORDER BY p.round""",ids))
        recent=list(c.execute("""SELECT h.decision FROM review_selection q
            JOIN review h ON h.seq=q.seq JOIN event e ON e.id=h.event_id JOIN rec r ON r.sha=e.sha
            WHERE q.kind='discovery' AND h.undone IS NULL AND r.quality='checked'
            AND r.kind IN ('TAP','SWIPE') AND r.fold IN (1,2,3)
            ORDER BY h.seq DESC LIMIT 10"""))
        recent_counts={"n":len(recent),"tap":sum(r["decision"]==1 for r in recent),
            "not_tap":sum(r["decision"]==0 for r in recent),"unsure":sum(r["decision"]==-1 for r in recent)}
    return {"rounds":history,"cohort":{"n":n,"tap":pos,"not_tap":neg},
            "reviewed_predictions":[dict(r) for r in interaction],
            "discovery":[dict(r) for r in discovery],"recent_discovery":recent_counts}

def teacher(st):
    import lightgbm as lgb
    from joblib import dump
    learning_baseline(st)
    with st.connect() as c:
        c.execute("BEGIN")
        rows=list(c.execute(SELECT+" AND r.fold IN(1,2,3) ORDER BY e.id"))
        snapshot_revision=revision(c);snapshot_fit=counter(c,"fit_revision")
    if not rows:raise RuntimeError("Scan first")
    X=np.stack([np.frombuffer(r["feat"],dtype="<f4") for r in rows])
    # A corrected human TAP center must also center the training features.
    # Do not alter the stored original feature or review identity.
    shifted={}
    for i,r in enumerate(rows):
        if r["audit"] or r["human"]!=1 or r["human_at"] is None or abs(r["human_at"]-r["at"])<1e-6:continue
        if r["sha"] not in shifted:
            df,_=read_df(data_path(r["path"]),r["sha"])
            s=TS.signals(df);shifted[r["sha"]]=(s,TS.prepare(s))
        s,p=shifted[r["sha"]]
        X[i]=event_features(s,p,r["human_at"])
    compact=active.compact_view(X)
    clusters,distances=active.patterns(st,rows,X)
    folds=np.array([r["fold"] for r in rows])
    y=np.array([decision(r,False) for r in rows])
    audit=np.array([r["audit"] and r["kind"] in POS for r in rows],bool)
    human=np.array([r["human"] is not None for r in rows],bool)
    waveform=np.full(len(rows),np.nan)
    morphology=np.full(len(rows),np.nan)
    rnd=int(st.get("round",0))+1
    folder=st.path/"teacher"/f"round-{rnd:03d}"
    folder.mkdir(parents=True,exist_ok=True)
    threads=max(1,int(len(os.sched_getaffinity(0))*.8)) if hasattr(os,"sched_getaffinity") else max(1,int((os.cpu_count() or 1)*.8))
    for fold in DEV:
        tr=(folds!=fold)&~audit&(y>=0)
        va=folds==fold
        if len(set(y[tr]))!=2 or not va.any():raise RuntimeError("Both classes required in every teacher split")
        # Do not feed previous teacher predictions back into teacher fitting:
        # that would leak the target fold recursively through other folds.
        w=np.where(human[tr],HUMAN_WEIGHT,1.)
        print("TEACHER SUPERVISION",rnd,"fold",fold,
              "human TAP",int(np.sum(human[tr]&(y[tr]==1))),
              "human NOT TAP",int(np.sum(human[tr]&(y[tr]==0))),
              "seed TAP",int(np.sum(~human[tr]&(y[tr]==1))),
              "seed NOT TAP",int(np.sum(~human[tr]&(y[tr]==0))),
              "human weight",HUMAN_WEIGHT,flush=True)
        p=lgb.LGBMClassifier(n_estimators=200,num_leaves=31,max_depth=6,
                  learning_rate=.05,min_child_samples=30,n_jobs=threads,verbosity=-1,random_state=20261203)
        p.fit(X[tr],y[tr],sample_weight=w)
        waveform[va]=p.predict_proba(X[va])[:,1]
        dump(p,folder/f"fold-{fold}.joblib")
        q=lgb.LGBMClassifier(n_estimators=120,num_leaves=15,max_depth=5,
                  learning_rate=.07,min_child_samples=30,n_jobs=threads,verbosity=-1,random_state=20261204)
        q.fit(compact[tr],y[tr],sample_weight=w)
        morphology[va]=q.predict_proba(compact[va])[:,1]
        dump(q,folder/f"compact-fold-{fold}.joblib")
        print("TEACHER COMMITTEE",rnd,"fold",fold,"train",int(tr.sum()),"scored",int(va.sum()),flush=True)
    score=(waveform+morphology)/2
    if not np.isfinite(score).all():raise RuntimeError("Incomplete OOF predictions")
    # Publish scores from the immutable fit snapshot. A human may have
    # answered or added an event during the fit. Never publish decisions
    # calculated against stale review state.
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("DELETE FROM pattern")
        c.executemany("INSERT INTO pattern VALUES(?,?,?,?,?,?,?)",
            [(r["id"],rnd,int(k),float(d),float(a),float(b),-1) for r,k,d,a,b in zip(rows,clusters,distances,waveform,morphology)])
        c.execute("UPDATE event SET auto=-1")
        c.executemany("UPDATE event SET score=? WHERE id=?",[(float(s),r["id"]) for s,r in zip(score,rows)])
        c.execute("INSERT OR REPLACE INTO meta VALUES('active_policy',?)",(json.dumps(active.POLICY),))
        c.execute("INSERT OR REPLACE INTO meta VALUES('round',?)",(json.dumps(rnd),))
        c.execute("INSERT OR REPLACE INTO meta VALUES('teacher_revision',?)",(json.dumps(snapshot_revision),))
        c.execute("INSERT OR REPLACE INTO meta VALUES('teacher_fit_revision',?)",(json.dumps(snapshot_fit),))
        gate=acceptance_in_transaction(c)
        learning_snapshot(c,rnd)
    atomic_json(folder/"report.json",{"round":rnd,"gate":gate,"scored":len(rows),
                  "promoted":sum(v.get("promoted",0) for v in gate.values()),
                  "fit_revision":snapshot_fit,"review_revision":snapshot_revision,
                  "training":"two-view committee; seed + reviewed non-audit only",
                  "human_weight":HUMAN_WEIGHT,"impact_policy":st.get("impact_policy")})
    print("TEACHER COMPLETE",gate,"snapshot fit revision",snapshot_fit,flush=True)

def acceptance_in_transaction(c):
    # A gate-only update does not fit any ML model. Recompute the temporal
    # guard with the latest human answers, using the published score version.
    q=LIGHT.replace("LEFT JOIN review","LEFT JOIN pattern p ON p.event_id=e.id LEFT JOIN review")
    q=q.replace("SELECT e.id,","SELECT p.waveform,p.compact,e.id,",1)
    rows=list(c.execute(q+" AND r.fold IN(1,2,3) ORDER BY e.id"))
    a=np.array([np.nan if r["waveform"] is None else r["waveform"] for r in rows],float)
    b=np.array([np.nan if r["compact"] is None else r["compact"] for r in rows],float)
    audit=np.array([r["audit"] and r["kind"] in POS for r in rows],bool)
    y=np.array([decision(r,False) for r in rows])
    candidate=active.temporal_candidates(rows,a,b)
    verified={r[0] for r in c.execute("""SELECT h.event_id FROM review h
        JOIN review_selection q ON q.seq=h.seq WHERE h.undone IS NULL AND q.kind='verification' AND h.evidence=0""")}
    certificate=c.execute("SELECT v FROM meta WHERE k='frozen_certificate'").fetchone()
    cert=json.loads(certificate[0]) if certificate else {}
    passed=set(cert.get("passed_classes",[])) if (
        cert.get("round")==counter(c,"round") and cert.get("revision")==revision(c)
    ) else set()
    auto,gate=active.gate_classes(rows,candidate,audit,y,wilson_lower,verified,(a+b)/2,frozen_pass=passed)
    c.execute("UPDATE event SET auto=-1 WHERE auto>=0")
    c.executemany("UPDATE event SET auto=? WHERE id=?",[(int(v),r["id"]) for v,r in zip(auto,rows) if v>=0])
    c.executemany("UPDATE pattern SET eligible=? WHERE event_id=?",[(int(v),r["id"]) for v,r in zip(candidate,rows)])
    c.execute("INSERT OR REPLACE INTO meta VALUES('gate',?)",(json.dumps(gate),))
    c.execute("INSERT OR REPLACE INTO meta VALUES('acceptance_revision',?)",(json.dumps(revision(c)),))
    return gate

def refresh_acceptance(st):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        gate=acceptance_in_transaction(c)
    print("VERIFICATION UPDATED",gate,flush=True)


def stats(st):
    # SQL aggregation avoids materializing feature blobs or the entire queue
    # on every browser poll.
    with st.connect() as c:
        row=c.execute("""SELECT COUNT(*) total,
            COALESCE(SUM(h.seq IS NOT NULL),0) reviewed,
            COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=1),0) tap,
            COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=0),0) not_tap,
            COALESCE(SUM(COALESCE(h.decision,NULLIF(e.seed,-1),e.auto)=-1),0) unknown,
            COALESCE(SUM(e.auto>=0),0) auto,
            COALESCE(SUM(e.audit=1 AND h.seq IS NULL),0) audit_remaining,
            COALESCE(SUM(e.seed=1),0) seed_tap,
            COALESCE(SUM(e.seed=0),0) seed_negative
            FROM event e JOIN rec r ON r.sha=e.sha
            LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
            WHERE r.quality='checked' AND r.fold IN(1,2,3) AND r.kind IN ('TAP','SWIPE')""").fetchone()
        counts=dict(row)
        locked=c.execute("""SELECT COUNT(*) AS events, COUNT(DISTINCT r.sha) AS files
            FROM event e JOIN rec r ON r.sha=e.sha
            WHERE r.quality='checked' AND r.fold IN(1,2,3)
            AND r.kind IN ('FINGER','WRIST','ARM','BAND','NOTHING')""").fetchone()
        counts["locked_negative_events"]=locked["events"]
        counts["locked_negative_files"]=locked["files"]
        files=[dict(r) for r in c.execute("SELECT fold,quality,COUNT(*) files FROM rec GROUP BY fold,quality")]
    return dict(counts,files=files,round=st.get("round",0),gate=st.get("gate",{}),
                scan_complete=st.get("scan_complete",False),
                review_revision=st.get("review_revision",0),teacher_revision=st.get("teacher_revision",0),
                fit_revision=st.get("fit_revision",0),teacher_fit_revision=st.get("teacher_fit_revision",-1),
                acceptance_revision=st.get("acceptance_revision",-1),zone_revision=st.get("zone_revision",0))

def next_event(st,mode="smart",with_reason=False):
    def result(row,reason):
        return (row,reason) if with_reason else row
    base=LIGHT+" AND r.fold IN(1,2,3) AND r.kind IN ('TAP','SWIPE') AND h.seq IS NULL"
    with st.connect() as c:
        reviewed=c.execute("""SELECT COUNT(*) FROM review h JOIN event e ON e.id=h.event_id JOIN rec r ON r.sha=e.sha WHERE h.undone IS NULL AND r.kind IN ('TAP','SWIPE')""").fetchone()[0]
        slot=reviewed%10
        # New policy only after a complete committee round is published.
        # Existing state and old queued sessions remain readable.
        if c.execute("SELECT 1 FROM pattern LIMIT 1").fetchone() and mode in ("smart","audit"):
            joined=base.replace("LEFT JOIN review", "JOIN pattern p ON p.event_id=e.id LEFT JOIN review")
            blind=" AND NOT EXISTS (SELECT 1 FROM gold_exposure gx WHERE gx.sha=e.sha) AND NOT EXISTS (SELECT 1 FROM review_exposure rx WHERE rx.event_id=e.id) AND NOT EXISTS (SELECT 1 FROM frozen_sample fs WHERE fs.sha=e.sha)"
            monitor=base+blind+" AND e.audit=1 AND substr(e.id,9,1) IN ('8','9','a','b','c','d','e','f')"
            if mode=="audit" or slot==8:
                # Target verification at both eligible classes, alternating
                # classes by the number of already collected checks.
                verified_counts={r[0]:r[1] for r in c.execute("""SELECT p.eligible,COUNT(DISTINCT e.sha)
                   FROM review h JOIN review_selection q ON q.seq=h.seq
                   JOIN event e ON e.id=h.event_id JOIN pattern p ON p.event_id=e.id
                   WHERE h.undone IS NULL AND h.evidence=0 AND q.kind='verification'
                   AND e.seed=-1 AND p.eligible IN (0,1) GROUP BY p.eligible""")}
                for target in sorted((0,1),key=lambda k:verified_counts.get(k,0)):
                    row=c.execute(joined+blind+""" AND e.audit=1 AND substr(e.id,9,1) IN ('0','1','2','3','4','5','6','7')
                      AND e.seed=-1 AND p.eligible=? AND NOT EXISTS (SELECT 1 FROM review h2 JOIN event e2 ON e2.id=h2.event_id
                        JOIN review_selection q2 ON q2.seq=h2.seq
                        WHERE h2.undone IS NULL AND h2.evidence=0 AND q2.kind='verification' AND e2.sha=e.sha)
                      ORDER BY e.id LIMIT 1""",(target,)).fetchone()
                    if row is not None:return result(row,"verification")
                if mode=="audit":
                    return result(c.execute(monitor+" ORDER BY e.id LIMIT 1").fetchone(),"audit")
            if slot==9:
                row=c.execute(monitor+" ORDER BY e.id LIMIT 1").fetchone()
                if row is not None:return result(row,"audit")
            pool=joined+" AND e.audit=0 AND COALESCE(NULLIF(e.seed,-1),e.auto)=-1"
            if slot<4:
                # Largest under-reviewed cluster. A center-near sample
                # reduces repetitive questions without propagating a label.
                groups=c.execute("""SELECT p.cluster,
                  SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.audit=0) AS remaining,
                  SUM(h.seq IS NOT NULL AND e.audit=0) AS reviewed
                  FROM pattern p JOIN event e ON p.event_id=e.id JOIN rec r ON r.sha=e.sha
                  LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
                  WHERE p.cluster>=0 AND r.quality='checked' AND r.kind IN ('TAP','SWIPE')
                  AND r.fold IN (1,2,3) GROUP BY p.cluster HAVING remaining>0""").fetchall()
                if groups:
                    k=max(groups,key=lambda r:math.sqrt(r["remaining"])/(1+r["reviewed"]))["cluster"]
                    row=c.execute(pool+" AND p.cluster=? ORDER BY p.distance,e.id LIMIT 1",(k,)).fetchone()
                    if row is not None:return result(row,"representative")
            if slot in (6,7):
                row=c.execute(pool+""" AND e.role IN ('weak','second','recovered','missing_contact')
                    ORDER BY ABS(p.waveform-p.compact)+1-ABS(e.score-.5)*2 DESC,e.id LIMIT 1""").fetchone()
                if row is not None:return result(row,"rare")
            row=c.execute(pool+""" ORDER BY 2*ABS(p.waveform-p.compact)+1-ABS(e.score-.5)*2 DESC,e.id LIMIT 1""").fetchone()
            if row is not None:return result(row,"challenge")
            # Fall back to legacy seed-conflict review if unresolved pool empty.

        if mode=="audit" or (mode=="smart" and slot==9):
            r=c.execute(base+" AND e.audit=1 AND NOT EXISTS (SELECT 1 FROM gold_exposure gx WHERE gx.sha=e.sha) AND NOT EXISTS (SELECT 1 FROM review_exposure rx WHERE rx.event_id=e.id) AND NOT EXISTS (SELECT 1 FROM frozen_sample fs WHERE fs.sha=e.sha) ORDER BY e.id LIMIT 1").fetchone()
            if r is not None or mode=="audit":return result(r,"audit")
        q=base+" AND e.audit=0"
        if mode=="smart" and slot<8:
            # Focus on new likely taps, not already accepted seeds or promotions.
            # Low score is triage only, never an automatic negative label.
            recent_files=list(dict.fromkeys(r[0] for r in c.execute("""SELECT e.sha
                FROM review h JOIN event e ON e.id=h.event_id
                WHERE h.undone IS NULL ORDER BY h.seq DESC LIMIT 3""")))
            penalty=("-0.08*(e.sha IN ("+",".join("?" for _ in recent_files)+"))") if recent_files else ""
            row=c.execute(q+""" AND e.seed=-1 AND e.auto=-1 AND e.score>=.5
                ORDER BY (e.score+0.025*(e.role IN ('weak','second','recovered','missing_contact'))
                """+penalty+""") DESC,e.id DESC LIMIT 1""",recent_files).fetchone()
            if row is not None:return result(row,"discovery")
            # No likely tap remains: fall back to a challenge.
        if mode=="unknown":q+=" AND COALESCE(NULLIF(e.seed,-1),e.auto)=-1"
        if mode=="hard":q+=" AND (e.beat='off' OR e.role IN ('release','inpress'))"
        # In smart mode, spend human attention on genuine model uncertainty
        # or seed disagreement instead of repeatedly selecting easy off-beat
        # peaks. A soft recent-file penalty encourages diverse recordings;
        # it never makes a candidate ineligible.
        recent=[r[0] for r in c.execute("""SELECT e.sha FROM review h JOIN event e ON e.id=h.event_id
            JOIN rec r ON r.sha=e.sha WHERE h.undone IS NULL AND r.kind IN ('TAP','SWIPE')
            ORDER BY h.seq DESC LIMIT 3""")]
        recent=list(dict.fromkeys(recent))
        diversity=("-2*(e.sha IN ("+",".join("?" for _ in recent)+"))") if recent and mode=="smart" else ""
        row=c.execute(q+""" ORDER BY (
          7*((e.seed=0 AND COALESCE(e.score,.5)>=.5) OR (e.seed=1 AND COALESCE(e.score,.5)<.5))
          +2*(e.beat='off' OR e.role IN ('release','inpress'))
          +2*(e.role IN ('weak','second','recovered','missing_contact'))
          +4*(COALESCE(NULLIF(e.seed,-1),e.auto)=-1)
          +6*(1-ABS(COALESCE(e.score,.5)-.5)*2)
          """+diversity+""") DESC,e.id DESC LIMIT 1""",recent if diversity else []).fetchone()
        return result(row,"challenge" if mode=="smart" else "other")

def event_annotation(r,origin=0.,confidence=False):
    """Effective event decision and provenance, not a final row-level target."""
    suggested=confidence_label(r) if confidence else None
    v=decision(r) if suggested is None else suggested
    if r["kind"] in NEG:source="locked"
    elif r["human"] is not None:source="human"
    elif suggested is not None:source="teacher"
    elif r["seed"]>=0:source="seed"
    elif r["auto"]>=0:source="teacher"
    else:source="unresolved"
    at=float(r["human_at"] if r["human_at"] is not None else r["at"])
    # The stored bounds belong to the original proposed anchor. Do not
    # display them as the final measured bounds if a human moved the peak.
    bounds=None
    if r["a"] is not None and r["b"] is not None and r["human_at"] is None:
        bounds=[float(r["a"]-origin),float(r["b"]-origin)]
    return dict(id=r["id"],t=at-origin,original_t=float(r["at"]-origin),
                label=v,source=source,reviewed=r["human"] is not None,
                role=r["role"],proposal=r["source"],teacher=r["score"],
                audit=bool(r["audit"]),bounds=bounds,confidence_auto=suggested is not None)

def recording_annotations(st,sha,origin=0.):
    # Same eligible-file restriction as the review queue; never return
    # recording-level annotations for validation or final folds.
    with st.connect() as c:
        rows=list(c.execute(LIGHT+" AND e.sha=? AND r.kind IN ('TAP','SWIPE') AND r.fold IN(1,2,3) ORDER BY e.at,e.id",(sha,)))
    return [event_annotation(r,origin) for r in rows]

def overview_series(t,acc,emg,max_bins=1600):
    """Peak-preserving decimation: no narrow high-impact peak is averaged away."""
    n=len(t)
    if not n:return dict(t=[],acc=[],emg=[])
    starts=np.arange(0,n,max(1,math.ceil(n/max_bins)))
    ends=np.r_[starts[1:],n]
    centers=(starts+ends-1)//2
    return dict(t=np.round(t[centers],3).tolist(),
                acc=np.round(np.maximum.reduceat(acc,starts),4).tolist(),
                emg=np.round(np.maximum.reduceat(emg,starts),4).tolist())

def inspect_event(st,ident):
    with st.connect() as c:
        return c.execute(LIGHT+" AND e.id=? AND r.kind IN ('TAP','SWIPE') AND r.fold IN(1,2,3)",(ident,)).fetchone()

@lru_cache(maxsize=5)
def _prepared_recording(path,sha,mtime,size):
    df,_=read_df(Path(path),sha)
    signals=TS.signals(df)
    return signals,TS.prepare(signals)

def prepared_recording(r):
    path=data_path(r["path"]);stat=path.stat()
    # Content hash is verified on each cache miss. Changed file metadata
    # invalidates the cache; never cache labels or teacher predictions here.
    return _prepared_recording(str(path),r["sha"],stat.st_mtime_ns,stat.st_size)

def clip(st,r):
    s,p=prepared_recording(r)
    t=s["t"];a=r["at"]
    mask=np.flatnonzero((t>=a-3000)&(t<=a+3000))
    # For detailed +/-1s view keep raw samples; decimate only outside.
    ix=mask[((abs(t[mask]-a)<=1000)|(np.arange(len(mask))%4==0))]
    if len(ix)>3500:ix=ix[::2]
    annotations=recording_annotations(st,r["sha"],a)
    overview=overview_series(t-a,p["ex"].max(1),p["exE"].mean(2).max(1))
    counts={"tap":0,"not_tap":0,"unknown":0,"reviewed":0,"seed":0,"teacher":0}
    for e in annotations:
        counts[{1:"tap",0:"not_tap",-1:"unknown"}[e["label"]]]+=1
        counts["reviewed"]+=int(e["reviewed"])
        if e["source"] in ("seed","teacher"):counts[e["source"]]+=1
    with st.connect() as c:
        q=c.execute("SELECT * FROM pattern WHERE event_id=?",(r["id"],)).fetchone()
        group=None
        if q is not None and q["cluster"]>=0:
            group=dict(c.execute("""SELECT COUNT(*) size,
              SUM(h.seq IS NULL AND e.seed=-1 AND e.auto=-1 AND e.audit=0) remaining
              FROM pattern p JOIN event e ON e.id=p.event_id JOIN rec r ON r.sha=e.sha
              LEFT JOIN review h ON h.event_id=e.id AND h.undone IS NULL
              WHERE p.cluster=? AND r.quality='checked'""",(q["cluster"],)).fetchone())
            group["id"]=q["cluster"]
    # Avoid disclosing unreviewed verification/monitor labels through
    # neighboring plots; those candidates remain available in blind mode.
    annotations=[v for v in annotations if not v["audit"] or v["reviewed"] or v["id"]==r["id"]]
    return {"id":r["id"],"filename":Path(r["path"]).name,"folder":r["kind"],
            "committee":dict(waveform=q["waveform"],compact=q["compact"],eligible=q["eligible"]) if q is not None else None,
            "pattern":group,
            "file_sha":r["sha"],"event_at_ms":float(a),"duration_ms":float(t[-1]),
            "annotation":event_annotation(r,a),"annotations":annotations,
            "recording_counts":counts,"overview":overview,
            "t":np.round(t[ix]-a,3).tolist(),
            "acc":np.round(p["ex"][ix],4).T.tolist(),
            "emg":np.round(p["exE"][ix].mean(2),4).T.tolist(),
            "pointer":s["ptr"][ix].tolist(),"beat":s["met"][ix].tolist(),
            "source":r["source"],"role":r["role"],"rhythm":r["beat"],
            "kind":r["subtype"],"teacher":r["score"],"seed":r["seed"],
            "auto":r["auto"],"audit":bool(r["audit"]),"anchor":bool(r["anchor"]),
            "bounds":[r["a"]-a,r["b"]-a] if r["a"] is not None else None}

def answer(st,ident,label,evidence,shift,request,queue_reason='other',session_id=None,connection=None):
    if label not in (-1,0,1):raise ValueError("invalid label")
    with (st.connect() if connection is None else contextlib.nullcontext(connection)) as c:
        if connection is None:c.execute("BEGIN IMMEDIATE")
        if session_id is not None and not c.execute("SELECT 1 FROM named_session WHERE id=?",(session_id,)).fetchone():
            raise ValueError("Unknown review session")
        if session_id is None and c.execute("SELECT 1 FROM named_session LIMIT 1").fetchone():
            raise ValueError("Select a named session first")
        kind=c.execute("SELECT r.kind FROM event e JOIN rec r ON r.sha=e.sha WHERE e.id=?",(ident,)).fetchone()
        if kind is None or kind["kind"] not in POS:raise ValueError("Only TAP/SWIPE events can be reviewed; negative folders are immutable")
        old=c.execute("SELECT * FROM review WHERE request=?",(request,)).fetchone()
        if old:
            link=c.execute("SELECT session_id FROM session_review WHERE seq=?",(old["seq"],)).fetchone()
            owner=link["session_id"] if link else None
            if old["event_id"]!=ident or old["decision"]!=label or old["undone"] is not None or owner!=session_id:
                raise ValueError("request already used")
            return
        r=c.execute(SELECT+" AND e.id=? AND r.fold IN(1,2,3)",(ident,)).fetchone()
        if r is None or r["human"] is not None:raise ValueError("candidate already reviewed or reserved")
        if shift is not None and (not math.isfinite(shift) or abs(shift)>100):raise ValueError("peak adjustment limited to +/-100 ms")
        at=float(r["at"]+shift) if shift is not None else None
        # An exposed audit cannot become blind merely by switching sessions.
        evidence=bool(evidence or c.execute("SELECT 1 FROM review_exposure WHERE event_id=?",(ident,)).fetchone()
            or (r["audit"] and c.execute("SELECT 1 FROM gold_exposure WHERE sha=?",(r["sha"],)).fetchone()))
        if evidence:c.execute("INSERT OR IGNORE INTO review_exposure VALUES(?)",(ident,))
        cur=c.execute("INSERT INTO review(event_id,decision,evidence,at,created,request) VALUES(?,?,?,?,?,?)",
                  (ident,label,int(evidence),at,time.time(),request))
        if session_id is not None:
            c.execute("INSERT INTO session_review VALUES(?,?)",(cur.lastrowid,session_id))
            c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),session_id))
        reason=queue_reason if queue_reason in ("discovery","challenge","audit","inspection","other","representative","rare","verification") else "other"
        if reason=="discovery" and (r["audit"] or decision(r)!=-1 or r["score"] is None or r["score"]<.5):
            reason="other"
        if reason=="audit" and not r["audit"]:reason="other"
        if reason=="verification" and (not r["audit"] or active.audit_partition(r["id"])!="verification"):
            reason="other"
        c.execute("INSERT INTO review_selection VALUES(?,?)",(cur.lastrowid,reason))
        rnd=c.execute("SELECT v FROM meta WHERE k='round'").fetchone()
        if rnd and r["score"] is not None:
            c.execute("INSERT INTO review_prediction VALUES(?,?,?,?)",
                      (cur.lastrowid,int(json.loads(rnd[0])),float(r["score"]),decision(r)))
        bump(c,fit=not r["audit"] and (label>=0 or r["seed"]>=0))

def undo(st,session_id=None,file_sha=None):
    with st.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if session_id is not None:
            if not c.execute("SELECT 1 FROM named_session WHERE id=?",(session_id,)).fetchone():
                raise ValueError("Unknown review session")
            owned=" AND EXISTS (SELECT 1 FROM session_review sr WHERE sr.seq=h.seq AND sr.session_id=?)"
            args=(session_id,)
        else:
            if c.execute("SELECT 1 FROM named_session LIMIT 1").fetchone():raise ValueError("Select a named session first")
            owned="";args=()
        if file_sha is not None:
            owned+=" AND e.sha=?";args=(*args,file_sha)
        r=c.execute("SELECT h.seq,h.event_id,e.sha,h.decision,e.audit,e.seed FROM review h JOIN event e ON e.id=h.event_id JOIN rec r ON r.sha=e.sha WHERE h.undone IS NULL AND r.kind IN ('TAP','SWIPE')"+owned+" ORDER BY h.seq DESC LIMIT 1",args).fetchone()
        if r:
            c.execute("UPDATE review SET undone=? WHERE seq=?",(time.time(),r["seq"]))
            if session_id is not None:c.execute("UPDATE named_session SET updated=? WHERE id=?",(time.time(),session_id))
            bump(c,fit=not r["audit"] and (r["decision"]>=0 or r["seed"]>=0))
        return r["event_id"] if r else None
