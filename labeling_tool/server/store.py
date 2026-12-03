"""Persistent append-only answers and a read-only inventory."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .core import (VERSION, POS, NEG, HELD_OUT, digest, fold_for, read_bytes,
                   load_recording, contact_status, candidates, priority, trace_window)

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
 sha TEXT PRIMARY KEY, path TEXT NOT NULL, kind TEXT NOT NULL, fold INTEGER NOT NULL,
 quality TEXT NOT NULL, duration_ms REAL NOT NULL, version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidates (
 id TEXT PRIMARY KEY, sha TEXT NOT NULL REFERENCES recordings(sha), t_ms REAL NOT NULL,
 sources TEXT NOT NULL, priority INTEGER NOT NULL, audit INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS candidate_queue ON candidates(audit, priority DESC, id);
CREATE TABLE IF NOT EXISTS answers (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL UNIQUE,
 candidate_id TEXT NOT NULL REFERENCES candidates(id), session TEXT NOT NULL,
 answer TEXT NOT NULL CHECK(answer IN ('tap','not_tap','unsure')),
 evidence_shown INTEGER NOT NULL, created REAL NOT NULL, undone REAL);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_answer ON answers(candidate_id) WHERE undone IS NULL;
CREATE TABLE IF NOT EXISTS skips (
 session TEXT NOT NULL, candidate_id TEXT NOT NULL, PRIMARY KEY(session,candidate_id));
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, state):
        self.state = Path(state).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        self.cache = self.state / "traces"
        self.cache.mkdir(exist_ok=True)
        self.db = self.state / "labels.sqlite3"
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('candidate_version',?)", (VERSION,))
            if db.execute("SELECT value FROM metadata WHERE key='candidate_version'").fetchone()[0] != VERSION:
                raise ValueError("candidate version changed: migrate explicitly or use a new state directory")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def scan(self, root, labels_root=None, limit=0):
        root = Path(root).resolve()
        labels_root = Path(labels_root).resolve() if labels_root else None
        if not root.is_dir():
            raise ValueError(f"missing data directory: {root}")
        counts = dict(files=0, added=0, duplicate=0, excluded=0, held_out=0, errors=0)
        for folder in sorted(POS | NEG):
            paths = sorted(set((root / folder).rglob("*.csv.gz")) | set((root / folder).rglob("*.csv")))
            for path in paths[:limit or None]:
                counts["files"] += 1
                try:
                    data = read_bytes(path)
                    sha = digest(data)
                    fold = fold_for(sha, folder)
                    with self.connect() as db:
                        old = db.execute("SELECT * FROM recordings WHERE sha=?", (sha,)).fetchone()
                        if old and (old["kind"] != folder or old["quality"] == "conflict"):
                            db.execute("UPDATE recordings SET quality='conflict' WHERE sha=?", (sha,))
                            counts["excluded"] += 1
                            continue
                        # Recheck quality on rescan in case a trusted sidecar
                        # was added; keep previous answers but quarantine them.
                        t, sig, optional, ts, raw_off = load_recording(data)
                        quality = contact_status(path, root, labels_root, ts, raw_off)
                        if old and old["quality"] == "disconnected":
                            quality = "disconnected"
                        db.execute("""INSERT INTO recordings VALUES (?,?,?,?,?,?,?)
                            ON CONFLICT(sha) DO UPDATE SET path=excluded.path,quality=excluded.quality""",
                            (sha, str(path), folder, fold, quality, float(t[-1]), VERSION))
                        if quality == "disconnected":
                            counts["excluded"] += 1
                            continue
                        if fold == HELD_OUT:
                            counts["held_out"] += 1
                            continue
                        cache = self.cache / (sha + ".npz")
                        if old and cache.exists() and db.execute("SELECT 1 FROM candidates WHERE sha=? LIMIT 1", (sha,)).fetchone():
                            counts["duplicate"] += 1
                            continue
                        temp = cache.with_suffix(".tmp.npz")
                        np.savez_compressed(temp, t=t, traces=sig, **optional)
                        temp.replace(cache)
                        rows = []
                        for g in candidates(t, sig, optional):
                            when = g["t_ms"]
                            ident = digest(f"{sha}:{VERSION}:{when:.6f}:{sorted(g['sources'].items())}".encode())
                            rows.append((ident, sha, when, json.dumps(g["sources"], sort_keys=True),
                                         priority(folder, g["sources"]), int(int(ident[:8],16) % 100 < 15)))
                        db.executemany("INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?,?)", rows)
                        counts["added"] += len(rows)
                except Exception as exc:
                    counts["errors"] += 1
                    print(f"SCAN ERROR {path}: {exc}", flush=True)
                if counts["files"] % 100 == 0:
                    print("SCAN", counts, flush=True)
        print("SCAN COMPLETE", counts, flush=True)
        return counts

    def progress(self):
        with self.connect() as db:
            total, answered, tap, not_tap, unsure, unchecked = db.execute("""
                SELECT COUNT(*), COUNT(a.seq),
                 COALESCE(SUM(a.answer='tap'),0), COALESCE(SUM(a.answer='not_tap'),0),
                 COALESCE(SUM(a.answer='unsure'),0), COALESCE(SUM(r.quality='unverified'),0)
                FROM candidates c JOIN recordings r ON r.sha=c.sha
                LEFT JOIN answers a ON a.candidate_id=c.id AND a.undone IS NULL
                WHERE r.fold<>? AND r.quality NOT IN ('conflict','disconnected')""", (HELD_OUT,)).fetchone()
            inventory = [dict(r) for r in db.execute(
                "SELECT kind,fold,quality,COUNT(*) AS files FROM recordings GROUP BY kind,fold,quality")]
        return dict(total=total, answered=answered, remaining=total-answered, tap=tap,
                    not_tap=not_tap, unsure=unsure, contact_unverified=unchecked, inventory=inventory)

    def next(self, session, exclude=None):
        with self.connect() as db:
            count = db.execute("SELECT COUNT(*) FROM answers WHERE session=? AND undone IS NULL",
                               (session,)).fetchone()[0]
            audit_first = int(count % 7 == 6)
            row = db.execute("""SELECT c.*, r.kind,r.quality
                FROM candidates c JOIN recordings r ON r.sha=c.sha
                WHERE r.fold<>? AND r.quality NOT IN ('conflict','disconnected')
                AND c.id<>? AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.candidate_id=c.id AND a.undone IS NULL)
                AND NOT EXISTS (SELECT 1 FROM skips s WHERE s.session=? AND s.candidate_id=c.id)
                ORDER BY CASE WHEN c.audit=? THEN 0 ELSE 1 END,
                 CASE WHEN c.audit=0 THEN c.priority ELSE 0 END DESC,c.id LIMIT 1""",
                (HELD_OUT, exclude or "", session, audit_first)).fetchone()
        if row is None:
            return None
        with np.load(self.cache / (row["sha"]+".npz"), allow_pickle=False) as z:
            optional = {k: z[k] for k in z.files if k not in {"t","traces"}}
            trace = trace_window(z["t"],z["traces"],optional,row["t_ms"])
        return dict(id=row["id"], t_ms=row["t_ms"], quality=row["quality"],
                    kind=row["kind"], sources=json.loads(row["sources"]),
                    reason="random audit" if row["audit"] else "disagreement / hard-negative heuristic",
                    trace=trace)

    def answer(self, candidate_id, session, request_id, answer, evidence_shown):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT * FROM answers WHERE request_id=?", (request_id,)).fetchone()
            if old:
                if (old["candidate_id"],old["session"],old["answer"],old["evidence_shown"]) != (candidate_id,session,answer,int(evidence_shown)):
                    raise ValueError("request id already used for another answer")
                if old["undone"] is not None:
                    raise ValueError("request was undone")
                return old["seq"]
            row = db.execute("""SELECT r.fold,r.quality FROM candidates c
                JOIN recordings r ON r.sha=c.sha WHERE c.id=?""", (candidate_id,)).fetchone()
            if not row or row["fold"] == HELD_OUT or row["quality"] in ("conflict","disconnected"):
                raise ValueError("candidate is unavailable or held out")
            if db.execute("SELECT 1 FROM answers WHERE candidate_id=? AND undone IS NULL", (candidate_id,)).fetchone():
                raise ValueError("candidate already answered")
            return db.execute("""INSERT INTO answers(request_id,candidate_id,session,answer,evidence_shown,created)
                VALUES (?,?,?,?,?,?)""",(request_id,candidate_id,session,answer,int(evidence_shown),time.time())).lastrowid

    def undo(self, session):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT seq,candidate_id FROM answers WHERE session=? AND undone IS NULL ORDER BY seq DESC LIMIT 1",
                             (session,)).fetchone()
            if row:
                db.execute("UPDATE answers SET undone=? WHERE seq=?", (time.time(),row["seq"]))
            return row["candidate_id"] if row else None

    def skip(self, session, candidate_id):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO skips VALUES (?,?)", (session,candidate_id))

    def export(self):
        # Event decisions only; no guessed row-level onset or training labels.
        with self.connect() as db:
            rows = [dict(r) for r in db.execute("""SELECT c.sha AS sha256,c.t_ms,c.id AS candidate_id,
                c.sources,r.kind,r.fold,r.quality AS contact_quality,a.answer,a.evidence_shown,a.seq
                FROM answers a JOIN candidates c ON a.candidate_id=c.id
                JOIN recordings r ON r.sha=c.sha
                WHERE a.undone IS NULL AND r.fold<>? AND r.quality NOT IN ('conflict','disconnected')
                ORDER BY c.sha,c.t_ms,c.id""",(HELD_OUT,))]
        for r in rows:
            r["sources"] = json.loads(r["sources"])
            r["event_label"] = {"tap":1,"not_tap":0,"unsure":-1}[r["answer"]]
        payload = "".join(json.dumps(r,sort_keys=True)+"\n" for r in rows).encode()
        sha = digest(payload)
        version = VERSION + "-" + sha[:16]
        out = self.state / "exports" / version
        out.mkdir(parents=True,exist_ok=True)
        manifest = dict(version=version, candidate_version=VERSION, held_out_fold=HELD_OUT,
                        fold_scheme="file-fold-v1", sha256=sha, count=len(rows),
                        contact_unverified=sum(r["contact_quality"]=="unverified" for r in rows),
                        format="event-decisions-jsonl; NOT row-level training labels")
        for name, data in (("answers.jsonl",payload),("manifest.json",json.dumps(manifest,indent=2,sort_keys=True).encode())):
            p=out/name
            if p.exists() and p.read_bytes()!=data:
                raise RuntimeError("immutable export collision")
            if not p.exists():
                tmp=p.with_suffix(p.suffix+".tmp")
                tmp.write_bytes(data)
                tmp.replace(p)
        return manifest
