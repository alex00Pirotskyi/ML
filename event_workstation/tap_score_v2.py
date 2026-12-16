"""TAP SCORE V2: cross-fitted candidate scores and peak-anchor review.

SWIPE is a mixed TAP source, not a negative class. A review decision is stored
against one exact peak anchor. Temporal regression consumes that anchor and
measures the nearby ACC event core, builds a target-1.0 plateau with tapered
onset/offset readiness, and leaves disputed boundaries unknown. The UI never
asks the operator to draw event boundaries.

The review-priority models are continuous LightGBM regressors fitted to
V10's original regression profiles plus human event annotations.
Each fold is scored only by a model trained on the other two development
folds. Fold 4 remains untouched during scoring and is later used only for
temporal-regression model selection. Fold 0 is never opened.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import dump

from . import engine as E, selflearn as M, selflearn_review as H
from . import binary_f1 as BF
from . import continuous_tap as CT, tap_queue

POLICY = "tap-score-v2-human-exact-interval-v2"
ROOT_NAME = "tap_score_v2"
RUN_RE = re.compile(r"^\d{8}-\d{6}-[a-f0-9]{12}$")
SESSION_RE = re.compile(r"^[a-f0-9]{32}$")
DECISIONS = (-1, 0, 1)
REASONS = {"TAP", "MOTION_ONLY", "SLOW_PINCH", "FINGER", "FIST", "ARM", "OTHER", "UNCERTAIN"}

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS session(
 id TEXT PRIMARY KEY,
 name TEXT NOT NULL,
 name_key TEXT NOT NULL UNIQUE,
 created REAL NOT NULL,
 updated REAL NOT NULL,
 cursor_run TEXT,
 cursor_sha TEXT,
 cursor_lo INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS review(
 seq INTEGER PRIMARY KEY AUTOINCREMENT,
 session_id TEXT NOT NULL REFERENCES session(id),
 run TEXT NOT NULL,
 sha TEXT NOT NULL,
 lo INTEGER NOT NULL,
 hi INTEGER NOT NULL,
 decision INTEGER NOT NULL CHECK(decision IN(-1,0,1)),
 positive TEXT NOT NULL,
 reason TEXT NOT NULL DEFAULT 'OTHER',
 request TEXT NOT NULL UNIQUE,
 created REAL NOT NULL,
 undone REAL
);
CREATE INDEX IF NOT EXISTS tap_score_v2_review_session_sha
 ON review(session_id,sha,undone,seq);
CREATE TABLE IF NOT EXISTS review_evidence(
 seq INTEGER PRIMARY KEY REFERENCES review(seq),
 mode TEXT NOT NULL,
 seed_id INTEGER NOT NULL,
 causal REAL NOT NULL,
 context REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS review_resolution(
 seq INTEGER PRIMARY KEY REFERENCES review(seq),
 previous INTEGER NOT NULL REFERENCES review(seq)
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
"""


def root(st):
    path = st.path / ROOT_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def connect(st):
    db = root(st) / "reviews.sqlite3"
    fresh = not db.exists()
    c = sqlite3.connect(db, timeout=60)
    c.row_factory = sqlite3.Row
    if fresh:
        c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript(SCHEMA)
    columns = {r["name"] for r in c.execute("PRAGMA table_info(review)")}
    if "reason" not in columns:
        c.execute("ALTER TABLE review ADD COLUMN reason TEXT NOT NULL DEFAULT 'OTHER'")
    return c


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _norm_name(name):
    if not isinstance(name, str):
        raise ValueError("Enter a review-session name")
    name = " ".join(name.strip().split())
    if not name or len(name) > 80:
        raise ValueError("Session name must contain 1–80 characters")
    return name, name.casefold()


def create_session(st, name):
    name, key = _norm_name(name)
    now = time.time()
    with connect(st) as c:
        old = c.execute("SELECT * FROM session WHERE name_key=?", (key,)).fetchone()
        if old:
            c.execute("UPDATE session SET updated=? WHERE id=?", (now, old["id"]))
            return dict(old)
        ident = uuid.uuid4().hex
        c.execute(
            "INSERT INTO session(id,name,name_key,created,updated) VALUES(?,?,?,?,?)",
            (ident, name, key, now, now),
        )
        return dict(
            id=ident, name=name, created=now, updated=now,
            cursor_run=None, cursor_sha=None, cursor_lo=0,
        )


def list_sessions(st):
    with connect(st) as c:
        rows = c.execute(
            """SELECT s.*,
              (SELECT COUNT(*) FROM review r
               WHERE r.session_id=s.id AND r.undone IS NULL) AS decisions
              FROM session s ORDER BY s.updated DESC,s.name_key"""
        ).fetchall()
        return [dict(r) for r in rows]


def _session(c, sid):
    if not isinstance(sid, str) or not SESSION_RE.fullmatch(sid):
        raise ValueError("Invalid review session")
    row = c.execute("SELECT * FROM session WHERE id=?", (sid,)).fetchone()
    if not row:
        raise ValueError("Unknown review session")
    return dict(row)


def _bump(c, sid):
    key = "review_revision:" + sid
    row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    revision = (int(row["value"]) if row else 0) + 1
    c.execute(
        "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
        (key, str(revision)),
    )
    return revision


def review_revision(st, sid):
    with connect(st) as c:
        _session(c, sid)
        row = c.execute(
            "SELECT value FROM meta WHERE key=?", ("review_revision:" + sid,)
        ).fetchone()
        return int(row["value"]) if row else 0


def _all_reviews(st, sid, sha=None):
    with connect(st) as c:
        _session(c, sid)
        if sha is None:
            rows = c.execute(
                """SELECT * FROM review WHERE session_id=? AND undone IS NULL
                   ORDER BY seq""", (sid,)
            ).fetchall()
        else:
            rows = c.execute(
                """SELECT * FROM review WHERE session_id=? AND sha=? AND undone IS NULL
                   ORDER BY seq""", (sid, sha)
            ).fetchall()
    return [dict(r, positive=json.loads(r["positive"])) for r in rows]


def _latest(st):
    return read_json(root(st) / "latest.json")


def _run_folder(st, run):
    if not isinstance(run, str) or not RUN_RE.fullmatch(run):
        raise ValueError("Invalid TAP SCORE V2 run ID")
    folder = root(st) / "runs" / run
    if not folder.is_dir():
        raise ValueError("Unknown TAP SCORE V2 score run")
    return folder


def manifest(st, run=None):
    latest = _latest(st)
    run = run or (latest or {}).get("run")
    if not run:
        return None
    folder = _run_folder(st, run)
    data = read_json(folder / "manifest.json")
    if not data or data.get("policy") != POLICY or data.get("run") != run:
        raise ValueError("Incompatible TAP SCORE V2 manifest")
    return data


def apply_reviews(st, sid, sha, baseline):
    reviews = _all_reviews(st, sid, sha)
    if not reviews:
        return np.asarray(baseline, np.int8).copy(), np.zeros(len(baseline), bool), reviews
    state, human = H.apply(np.asarray(baseline, np.int8), reviews)
    return state, human, reviews


def save_review(st, sid, run, sha, n, lo, hi, decision, positive, request, reason="OTHER", mode="browse",
                resolves=None):
    if isinstance(decision, bool) or decision not in DECISIONS:
        raise ValueError("Decision must be TAP, NOT TAP or UNCERTAIN")
    if reason not in REASONS:
        raise ValueError("Unknown review reason")
    if mode not in {"guided","audit","browse","manual","recheck"}:
        raise ValueError("Unknown review mode")
    if (mode=="recheck") != (resolves is not None) or (mode=="recheck" and decision==-1):
        raise ValueError("A second review must resolve one specific unsure decision")
    if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi < n):
        raise ValueError("Selected interval is outside the recording")
    if not isinstance(request, str) or not 8 <= len(request) <= 128:
        raise ValueError("Invalid review request ID")

    data = manifest(st, run)
    if data.get("session_id") != sid:
        raise ValueError("Score run belongs to a different review session")
    row = next(
        (r for r in data["recordings"]
         if r["sha"] == sha and r["fold"] in E.DEV and r["kind"] in E.POS),
        None,
    )
    if row is None:
        raise ValueError("Only development TAP/SWIPE recordings can be reviewed")
    if hi >= int(row["rows"]):
        raise ValueError("Selected interval is outside the recording")
    ids = None
    if data.get("score_target_policy") == CT.POLICY:
        if lo != hi:
            raise ValueError("Continuous TAP review requires one exact sample")
        with np.load(_run_folder(st, run) / "scores" / (sha + ".npz"), allow_pickle=False) as z:
            if z["t"][lo] < CT.WARMUP:
                raise ValueError("Reviews must be after the 1,100 ms feature warmup")
            ids = z["tap_id"]
            causal, context = float(z["score"][lo]), float(z["context"][lo])

    if decision == 1:
        reason = "TAP"
        if positive is None:
            positive = [lo, hi]
        if (not isinstance(positive, (list, tuple)) or len(positive) != 2
                or any(not isinstance(x, int) for x in positive)
                or list(positive) != [lo, hi]):
            raise ValueError("For TAP, label only the exact selected contact interval")
        spans = [[lo, hi]]
    else:
        if positive not in (None, [], ()):
            raise ValueError("Only a TAP decision can contain a positive interval")
        spans = []
        if decision == -1:
            reason = "UNCERTAIN"
        elif row["kind"] == "SWIPE" and reason == "TAP":
            raise ValueError("A motion-only negative cannot use the TAP reason")

    now = time.time()
    payload = json.dumps(spans, separators=(",", ":"))
    with connect(st) as c:
        c.execute("BEGIN IMMEDIATE")
        _session(c, sid)
        current = _latest(st)
        if not current or run != current.get("run"):
            raise ValueError("Score run changed; refresh the page")
        existing = c.execute("SELECT * FROM review WHERE request=?", (request,)).fetchone()
        if existing:
            expected = (sid, run, sha, lo, hi, decision, payload, reason)
            actual = tuple(existing[k] for k in (
                "session_id", "run", "sha", "lo", "hi", "decision", "positive", "reason"
            ))
            if actual != expected or existing["undone"] is not None:
                raise ValueError("Review request was already used")
            rev = c.execute(
                "SELECT value FROM meta WHERE key=?", ("review_revision:" + sid,)
            ).fetchone()
            return dict(saved=True, revision=int(rev["value"]) if rev else 0)

        if resolves is not None:
            # Compare-and-swap within this transaction. Failed validation
            # rolls back the retirement as well as the replacement.
            retired=c.execute("""UPDATE review SET undone=? WHERE seq=? AND session_id=?
                               AND sha=? AND lo=? AND hi=? AND decision=-1 AND undone IS NULL""",
                              (now,resolves,sid,sha,lo,hi))
            if retired.rowcount!=1:
                raise ValueError("This unsure decision has already changed. Refresh the queue.")
        overlap = c.execute(
            """SELECT 1 FROM review WHERE session_id=? AND sha=? AND undone IS NULL
               AND lo<=? AND hi>=? LIMIT 1""",
            (sid, sha, hi, lo),
        ).fetchone()
        if overlap:
            raise ValueError("This interval overlaps an existing decision. Undo it before changing it.")
        if ids is not None:
            touched=set(ids[lo:hi+1])-{0}
            if touched:
                previous=c.execute("SELECT lo,hi FROM review WHERE session_id=? AND sha=? AND undone IS NULL",
                                   (sid,sha))
                if any(touched.intersection(ids[r["lo"]:r["hi"]+1]) for r in previous):
                    raise ValueError("This seed event has already been reviewed. Undo its decision first.")
        saved = c.execute(
            """INSERT INTO review(session_id,run,sha,lo,hi,decision,positive,reason,request,created)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (sid, run, sha, lo, hi, decision, payload, reason, request, now),
        )
        if ids is not None:
            c.execute("INSERT INTO review_evidence VALUES(?,?,?,?,?)",
                      (saved.lastrowid,mode,int(ids[lo]),causal,context))
        if resolves is not None:
            c.execute("INSERT INTO review_resolution VALUES(?,?)",(saved.lastrowid,resolves))
        c.execute(
            """UPDATE session SET updated=?,cursor_run=?,cursor_sha=?,cursor_lo=?
               WHERE id=?""",
            (now, run, sha, min(n - 1, hi + 1), sid),
        )
        revision = _bump(c, sid)
    return dict(saved=True, revision=revision)


def undo(st, sid, expected_revision=None):
    with connect(st) as c:
        c.execute("BEGIN IMMEDIATE")
        _session(c, sid)
        if expected_revision is not None:
            current=c.execute("SELECT value FROM meta WHERE key=?",("review_revision:"+sid,)).fetchone()
            if expected_revision != (int(current[0]) if current else 0):
                raise ValueError("Reviews changed in another window. Refresh before undoing.")
        row = c.execute(
            """SELECT * FROM review WHERE session_id=? AND undone IS NULL
               ORDER BY seq DESC LIMIT 1""", (sid,)
        ).fetchone()
        if row is None:
            current = c.execute(
                "SELECT value FROM meta WHERE key=?", ("review_revision:" + sid,)
            ).fetchone()
            return dict(
                undone=False, cursor=None,
                revision=int(current["value"]) if current else 0,
            )
        now = time.time()
        c.execute("UPDATE review SET undone=? WHERE seq=?", (now, row["seq"]))
        c.execute("""UPDATE review SET undone=NULL WHERE session_id=? AND seq=(
                  SELECT previous FROM review_resolution WHERE seq=?)""",(sid,row["seq"]))
        c.execute(
            """UPDATE session SET updated=?,cursor_run=?,cursor_sha=?,cursor_lo=?
               WHERE id=?""",
            (now, row["run"], row["sha"], row["lo"], sid),
        )
        revision = _bump(c, sid)
        return dict(
            undone=True,
            cursor=dict(run=row["run"], sha=row["sha"], lo=row["lo"]),
            revision=revision,
        )


def _extract_signals(df):
    sig = E.TS.signals(df)
    acc = np.log1p(np.maximum(sig["acc"][:, :, 1:6].sum(2), 0)).T.astype(np.float32)
    emg = np.log1p(np.abs(sig["emg"]).sum(2)).T.astype(np.float32)
    timestamp = pd.to_numeric(df["Timestamp"], errors="raise").to_numpy(np.int64)
    t = (timestamp - timestamp[0]).astype(np.float64)
    return acc, emg, t, timestamp


def _write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def generate(st, sid):
    """Create exactly one OOF score per development recording; never read fold 4."""
    if st.get("final_used"):
        raise RuntimeError("Final fold already opened")
    with connect(st) as c:
        _session(c, sid)

    from . import tap_inventory
    rows = tap_inventory.records(st, root(st) / "progress.json")
    if {r["fold"] for r in rows} != {1, 2, 3, 4}:
        raise RuntimeError("Checked inventory must contain development folds 1–3 and validation fold 4")
    if any(r["fold"] == E.FINAL for r in rows):
        raise RuntimeError("Reserved final fold must never be opened")

    names = [
        n for n in BF.B.F.legacy_model_inputs()
        if not BF.B.F.is_wl_derived(n)
    ]
    names.extend(n for n in BF.B.F.LITE_COLUMNS if n not in names)
    BF.B.F.assert_no_wl(names)
    if not names:
        raise RuntimeError("No standard WL-free score features are available")

    dev_rows = [r for r in rows if r["fold"] in E.DEV]
    holdout_rows = [r for r in rows if r["fold"] == E.VALID]
    run = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:12]
    folder = root(st) / "runs" / run
    (folder / "scores").mkdir(parents=True)
    (folder / "models").mkdir()
    cache = root(st) / "cache"
    cache.mkdir(exist_ok=True)
    revision = review_revision(st, sid)
    by_sha = defaultdict(list)
    for review in _all_reviews(st, sid):
        by_sha[review["sha"]].append(review)
    if set(by_sha) - {r["sha"] for r in dev_rows if r["kind"] in E.POS}:
        raise RuntimeError("Review session contains records outside this development inventory")
    items = {fold: [] for fold in E.DEV}
    records = []
    started = time.time()
    E.atomic_json(root(st) / "progress.json", dict(
        status="running", run=run, stage="prepare", current=0, total=len(dev_rows)
    ))

    try:
        from . import student as S
        for i, row in enumerate(dev_rows, 1):
            path=E.data_path(row["path"])
            df, _ = E.read_df(path, row["sha"])
            item = CT.prepare(df,path,row,names,S.RAW,cache)
            item["human"] = by_sha[row["sha"]]
            items[row["fold"]].append(item)
            records.append(dict(**row, rows=len(item["seed"]), score_available=True,
                                validation_original=False))
            acc, emg, t, timestamp = _extract_signals(df)
            if not np.array_equal(t, item["t"]) or not np.array_equal(timestamp, item["ts"]):
                raise RuntimeError("Signal timestamps differ from prepared features: " + row["path"])
            _write_npz(
                folder / "scores" / (row["sha"] + ".npz"),
                t=t.astype(np.float32), timestamp=timestamp, baseline=item["seed"].astype(np.float32),
                tap_id=item["ids"].astype(np.int64),
                acc=acc, emg=emg, score=np.full(len(t), np.nan, np.float32),
            )
            E.atomic_json(root(st) / "progress.json", dict(
                status="running", run=run, stage="prepare", current=i,
                total=len(dev_rows), file=row["path"],
            ))

        # Fold 4 is metadata-only here: no CSV read, feature extraction,
        # label generation, score generation or use in model selection.
        records.extend(dict(**row, score_available=False, validation_original=True)
                       for row in holdout_rows)

        score_models = []
        queue = []
        score_count = 0
        for fold in E.DEV:
            training = [item for other in E.DEV if other != fold for item in items[other]]
            training_folds = sorted({item["row"]["fold"] for item in training})
            if fold in training_folds or len(training_folds) != 2:
                raise RuntimeError("Cross-fit fold isolation failed")
            E.atomic_json(root(st) / "progress.json", dict(
                status="running", run=run, stage="fit_regressors", fold=fold, current=fold-1, total=3))
            model, training_rows = CT.fit(training, S.threads())
            dump(model, folder / "models" / f"fold-{fold}.joblib", compress=3)
            offline, context_rows = CT.fit(training, S.threads(), contextual=True)
            dump(offline, folder / "models" / f"context-{fold}.joblib", compress=3)
            score_models.append(dict(
                fold=fold, training_folds=training_folds,
                training_rows=int(training_rows), context_rows=int(context_rows), objective="regression",
            ))
            for j, item in enumerate(items[fold], 1):
                with np.load(item["feature"], allow_pickle=False) as z:
                    score = CT.predict(model, z["x"])
                    context = CT.predict(offline, z["context"])
                if context.shape != score.shape or not np.isfinite(context).all():
                    raise RuntimeError("Invalid offline TAP context score")
                if (score.shape != item["seed"].shape or not np.isfinite(score).all()
                        or np.any((score < 0) | (score > 1))):
                    raise RuntimeError("Invalid cross-fitted TAP score: " + item["row"]["path"])
                path = folder / "scores" / (item["row"]["sha"] + ".npz")
                with np.load(path, allow_pickle=False) as z:
                    arrays = {k: z[k].copy() for k in z.files}
                arrays["score"] = score.astype(np.float32)
                arrays["context"] = context.astype(np.float32)
                arrays["evidence"] = item["evidence"]
                if item["row"]["kind"] in E.POS:
                    queue.extend(tap_queue.candidates(item["row"], arrays))
                _write_npz(path, **arrays)
                score_count += 1
                if j % 25 == 0 or j == len(items[fold]):
                    E.atomic_json(root(st) / "progress.json", dict(
                        status="running", run=run, stage="score", fold=fold,
                        current=j, total=len(items[fold]), scored_recordings=score_count,
                    ))

        if revision != review_revision(st, sid):
            raise RuntimeError("Reviews changed during scoring. Run scoring again.")
        queue_summary = tap_queue.publish(folder, queue)
        report = dict(
            policy=POLICY, score_target_policy=CT.POLICY, run=run, session_id=sid, review_revision=revision,
            created=time.time(), duration_s=time.time() - started,
            recordings=records, development_recordings=len(dev_rows),
            validation_recordings=len(holdout_rows), score_recordings=score_count,
            score_models=score_models, feature_count=len(names), queue=queue_summary,
            feature_policy="V10 firmware inputs plus 15 relative cload_lite fields; absolute/direct WL excluded.",
            score_policy="Two LightGBM regressors per development fold learn reviewed continuous profiles. Offline ACC/EMG context is excluded from firmware features.",
            teacher_augmentation_policy="Original plus placement-augmented feature views; sample weights 1.0 and 0.7, matching the final student.",
            swipe_policy="SWIPE contains real taps with motion. Human annotations correct continuous event profiles; unreviewed V10 profiles retain their original values.",
            fold_policy="Only folds 1–3 are opened for score generation. Fold 4 is metadata-only and fold 0 is never opened.",
        )
        E.atomic_json(folder / "manifest.json", report)
        E.atomic_json(root(st) / "latest.json", dict(
            policy=POLICY, run=run, session_id=sid,
            review_revision=revision, recordings=len(records),
            score_recordings=score_count,
        ))
        E.atomic_json(root(st) / "progress.json", dict(
            status="complete", run=run, stage="complete",
            current=len(dev_rows), total=len(dev_rows), scored_recordings=score_count,
        ))
        print("TAP SCORE V2 COMPLETE", json.dumps({
            k: report[k] for k in ("run", "score_recordings", "feature_count", "score_models")
        }), flush=True)
        return report
    except BaseException as exc:
        E.atomic_json(root(st) / "progress.json", dict(
            status="failed", run=run, error=f"{type(exc).__name__}: {exc}"
        ))
        raise


def plot(st, sid, run, sha):
    data = manifest(st, run)
    if data["session_id"] != sid:
        raise ValueError("Open the review session used to generate these scores")
    row = next(
        (r for r in data["recordings"] if r["sha"] == sha
         and r["fold"] in E.DEV and r["kind"] in E.POS),
        None,
    )
    if row is None:
        raise ValueError("Recording is not available for review")
    path = _run_folder(st, run) / "scores" / (sha + ".npz")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    n = int(row["rows"])
    if arrays["score"].shape != (n,) or arrays["baseline"].shape != (n,):
        raise ValueError("Invalid TAP score arrays")
    continuous=CT.is_continuous_policy(data.get("score_target_policy"))
    if continuous:
        reviews=_all_reviews(st,sid,sha)
        state,_,_,_=CT.build(arrays["t"],arrays["baseline"],arrays["tap_id"],reviews,row["kind"],arrays["score"],
                             context=arrays.get("context"),evidence=arrays.get("evidence"))
        human=np.zeros(n,bool)
        for review in reviews:human[int(review["lo"]):int(review["hi"])+1]=True
    else:
        state, human, reviews = apply_reviews(st, sid, sha, arrays["baseline"])

    def series(value):
        a = np.asarray(value)
        if a.ndim == 1:
            return np.round(np.nan_to_num(a, nan=0., posinf=0., neginf=0.), 5).tolist()
        return [series(v) for v in a]

    return dict(
        record=row, t=series(arrays["t"]), timestamp=series(arrays["timestamp"]),
        score=series(arrays["score"]), baseline=series(arrays["baseline"]),
        context=series(arrays["context"]) if "context" in arrays else None,
        state=series(state), human=series(human.astype(np.int8)),
        tap_id=series(arrays.get("tap_id",np.zeros(n,np.int64))) if continuous else None,
        continuous=continuous,
        acc=series(arrays["acc"]), emg=series(arrays["emg"]),
        reviews=[dict(
            lo=r["lo"], hi=r["hi"], decision=r["decision"],
            positive=r["positive"], reason=r["reason"],
        ) for r in reviews],
        review_count=len(reviews), revision=review_revision(st, sid),
    )


def recordings(st, run):
    data = manifest(st, run)
    rows = [
        dict(r) for r in data["recordings"]
        if r["fold"] in E.DEV and r["kind"] in E.POS
    ]
    with connect(st) as c:
        for row in rows:
            row["reviews"] = c.execute(
                """SELECT COUNT(*) FROM review WHERE session_id=? AND sha=?
                   AND undone IS NULL""",
                (data["session_id"], row["sha"]),
            ).fetchone()[0]
    # SWIPE files are first, but remain mixed-label sources, never hard negatives.
    rows.sort(key=lambda r: (r["kind"] != "SWIPE", r["subtype"], r["path"]))
    return rows


def training_gate(st, sid):
    data = manifest(st)
    if data is None:
        raise RuntimeError("Generate cross-fitted TAP scores before training")
    if data["session_id"] != sid:
        raise RuntimeError("Generate scores for the selected review session first")
    revision = review_revision(st, sid)
    if revision != int(data.get("review_revision", 0)):
        raise RuntimeError("Human labels changed after scoring. Generate fresh cross-fitted scores before training.")

    rows = {r["sha"]: r for r in data["recordings"] if r["fold"] in E.DEV}
    reviews = _all_reviews(st, sid)
    counts = Counter()
    reviewed_rows = 0
    for review in reviews:
        row = rows.get(review["sha"])
        if row is None:
            continue
        kind = row["kind"]
        decision = int(review["decision"])
        counts[(kind, decision, review["reason"])] += 1
        reviewed_rows += int(review["hi"]) - int(review["lo"]) + 1

    tap_decisions = sum(v for (kind, decision, reason), v in counts.items() if decision == 1)
    not_tap_decisions = sum(v for (kind, decision, reason), v in counts.items() if decision == 0)
    swipe_taps = counts[("SWIPE", 1, "TAP")]
    swipe_motion_only = counts[("SWIPE", 0, "MOTION_ONLY")]
    if not tap_decisions or not not_tap_decisions or not swipe_taps:
        raise RuntimeError(
            "Before training, manually confirm a real TAP in a SWIPE recording "
            "and at least one NOT TAP interval. SWIPE recordings contain real "
            "TAPs with motion artifacts; do not invent a motion-only negative "
            "inside a SWIPE recording or reject the whole recording. "
            f"Current review counts: TAP={tap_decisions}, NOT_TAP={not_tap_decisions}, "
            f"SWIPE_TAP={swipe_taps}, OPTIONAL_SWIPE_MOTION_ONLY={swipe_motion_only}."
        )
    return dict(
        run=data["run"], session_id=sid, revision=revision,
        decisions=len(reviews), reviewed_rows=reviewed_rows,
        tap_decisions=tap_decisions, not_tap_decisions=not_tap_decisions,
        swipe_tap_decisions=swipe_taps,
        swipe_motion_only_negatives=swipe_motion_only,
    )


def review_evidence(st, sid):
    """Scores at decision time remain fixed across all later score rounds."""
    with connect(st) as c:
        _session(c, sid)
        rows=c.execute("""SELECT e.*,r.decision FROM review_evidence e
                          JOIN review r ON r.seq=e.seq
                          WHERE r.session_id=? AND r.undone IS NULL""",(sid,))
        return {r["seq"]:dict(r) for r in rows}


def impact_counts(evidence):
    values=list(evidence.values())
    return dict(off_seed_taps=sum(r["decision"]==1 and not r["seed_id"] for r in values),
                vetoed_seeds=sum(r["decision"]==0 and bool(r["seed_id"]) for r in values),
                blind_checks=sum(r["mode"]=="audit" for r in values))


def review_diagnostics(st, sid, require_continuous=False):
    """Expose session/category counts even when the score run is stale.

    This is deliberately separate from the training gate so the UI can tell
    the operator exactly what is missing without hiding saved decisions.
    """
    data = manifest(st)
    if data is None:
        return dict(error="No TAP SCORE V2 score run exists yet.")
    if data.get("session_id") != sid:
        return dict(error="The selected review session does not match the latest score run.")

    dev = [r for r in data["recordings"] if r["fold"] in E.DEV]
    rows = {r["sha"]: r for r in dev}
    reviews = _all_reviews(st, sid)
    counts = Counter()
    for review in reviews:
        row = rows.get(review["sha"])
        if row is not None:
            counts[(row["kind"], int(review["decision"]))] += 1

    by_kind = {}
    for kind in sorted({row["kind"] for row in dev}):
        by_kind[kind] = {
            "yes": int(counts[(kind, 1)]),
            "no": int(counts[(kind, 0)]),
            "uncertain": int(counts[(kind, -1)]),
        }

    revision = review_revision(st, sid)
    scored_revision = int(data.get("review_revision", 0))
    hard_negative_kinds = sorted({r["kind"] for r in dev if r["kind"] in E.NEG})
    tap_yes = int(counts[("TAP", 1)])
    swipe_yes = int(counts[("SWIPE", 1)])
    blockers = []
    old_scores=require_continuous and data.get("score_target_policy")!=CT.POLICY
    if old_scores:
        blockers.append("Scores are stale: upgrade to continuous V10 regression scores. Regenerate once; saved reviews are preserved.")
    if revision != scored_revision:
        blockers.append("Scores are stale. Regenerate cross-fitted scores after the latest decisions.")
    if not tap_yes:
        blockers.append("Need at least one YES on a TAP recording.")
    if not swipe_yes:
        blockers.append("Need at least one YES on a SWIPE recording.")
    if not hard_negative_kinds:
        blockers.append("No locked negative categories were found in the development inventory.")

    return dict(
        run=data["run"], session_id=sid,
        decisions=sum(sum(v.values()) for v in by_kind.values()),
        tap_yes=tap_yes, swipe_yes=swipe_yes,
        tap_no=int(counts[("TAP", 0)]), swipe_no=int(counts[("SWIPE", 0)]),
        tap_uncertain=int(counts[("TAP", -1)]),
        swipe_uncertain=int(counts[("SWIPE", -1)]),
        revision=revision, scored_revision=scored_revision,
        scores_stale=bool(old_scores or revision != scored_revision),
        hard_negative_kinds=hard_negative_kinds,
        by_kind=by_kind, blockers=blockers,
        impact=impact_counts(review_evidence(st,sid)),
        ready=not blockers,
    )


def regression_training_gate(st, sid, require_continuous=False):
    """Gate temporal-regression training on real TAP anchors, not manual negatives.

    FINGER/WRIST/ARM/BAND/NOTHING recordings are immutable hard negatives.
    A manual NOT TAP inside TAP/SWIPE is useful when a clear non-event exists,
    but it is not required to start regression training.
    """
    data = manifest(st)
    if data is None:
        raise RuntimeError("Generate cross-fitted TAP scores before training")
    if data["session_id"] != sid:
        raise RuntimeError("Generate scores for the selected review session first")
    if require_continuous and data.get("score_target_policy")!=CT.POLICY:
        raise RuntimeError("Regenerate continuous V10 regression scores once. Saved reviews remain valid.")
    revision = review_revision(st, sid)
    if revision != int(data.get("review_revision", 0)):
        raise RuntimeError("Human labels changed after scoring. Generate fresh cross-fitted scores before training.")

    dev = [r for r in data["recordings"] if r["fold"] in E.DEV]
    rows = {r["sha"]: r for r in dev}
    reviews = _all_reviews(st, sid)
    counts = Counter()
    reviewed_rows = 0
    for review in reviews:
        row = rows.get(review["sha"])
        if row is None:
            continue
        kind = row["kind"]
        decision = int(review["decision"])
        counts[(kind, decision)] += 1
        reviewed_rows += int(review["hi"]) - int(review["lo"]) + 1

    tap_decisions = sum(v for (kind, decision), v in counts.items() if decision == 1)
    tap_source_decisions = counts[("TAP", 1)]
    swipe_taps = counts[("SWIPE", 1)]
    not_tap_decisions = sum(v for (kind, decision), v in counts.items() if decision == 0)
    uncertain_decisions = sum(v for (kind, decision), v in counts.items() if decision == -1)
    hard_negative_kinds = sorted({r["kind"] for r in dev if r["kind"] in E.NEG})
    if not tap_source_decisions or not swipe_taps or not hard_negative_kinds:
        raise RuntimeError(
            "For temporal TAP regression, confirm at least one real TAP in TAP, "
            "one real TAP in SWIPE, and keep the locked hard-negative recordings "
            "in the inventory. A manual NOT TAP or motion-only SWIPE example is "
            "optional; the negative gesture folders already supply NOT TAP data. "
            f"Current counts: TAP={tap_source_decisions}, SWIPE_TAP={swipe_taps}, "
            f"manual_NOT_TAP={not_tap_decisions}, hard_negative_categories={hard_negative_kinds}."
        )
    return dict(
        run=data["run"], session_id=sid, revision=revision,
        decisions=len(reviews), reviewed_rows=reviewed_rows,
        tap_decisions=tap_decisions, tap_source_decisions=tap_source_decisions,
        swipe_tap_decisions=swipe_taps, not_tap_decisions=not_tap_decisions,
        uncertain_decisions=uncertain_decisions,
        hard_negative_kinds=hard_negative_kinds,
        manual_not_tap_required=False,
    )


def training_records(st, sid):
    gate = training_gate(st, sid)
    data = manifest(st, gate["run"])
    rows = M._records(st)
    expected = {r["sha"]: r for r in data["recordings"]}
    if {r["sha"] for r in rows} != set(expected):
        raise RuntimeError("Checked recording inventory changed; regenerate TAP SCORE V2")

    root_data = E.ROOT / "DATA"
    client = E.load_roadmap(root_data / "fold_roadmap_files.json", root_data)
    if client.plan != E.FILE_PLAN or client.n_folds != 5:
        raise RuntimeError("Expected canonical five-fold gesture-aware roadmap")
    lookup = {
        BF.B._rel(rec): rec for rec in client.get_records("DATA_TAP")
        if rec.fold_id in (1, 2, 3, 4)
    }
    result = []
    for row in rows:
        saved = expected[row["sha"]]
        if any(saved.get(k) != row.get(k) for k in ("path", "fold", "kind", "source_kind")):
            raise RuntimeError("Recording metadata changed: " + row["path"])
        rec = lookup.get(row["path"].removesuffix(".gz"))
        if (rec is None or rec.fold_id != row["fold"]
                or rec.category != row.get("source_kind", row["kind"])):
            raise RuntimeError("Recording no longer matches the canonical roadmap: " + row["path"])
        result.append((rec, row))
    return client, result, {}


def copy_labels(st, records, label_dir, sid):
    gate = training_gate(st, sid)
    data = manifest(st, gate["run"])
    if data.get("score_target_policy")==CT.POLICY:
        raise RuntimeError("Continuous TAP scores cannot be cast into binary training labels. Use temporal regression.")
    lookup = {r["sha"]: r for r in data["recordings"]}
    summaries = []
    for rec, row in records:
        saved = lookup.get(row["sha"])
        if saved is None or any(saved.get(k) != row.get(k) for k in ("path", "fold", "kind")):
            raise RuntimeError("Training inventory changed")
        source = E.data_path(row["path"])
        if E.digest(E.raw(source)) != row["sha"]:
            raise RuntimeError("Source recording changed: " + row["path"])

        if row["fold"] == E.VALID:
            # The holdout is first opened here, only because the standard
            # final binary trainer needs its untouched V10 validation labels.
            df, _ = E.read_df(source, row["sha"])
            y, _ = BF.B.labels(df, row["kind"], Path(row["path"]).name, "v10", source)
            baseline = np.asarray(y, np.int8).copy()
            human = np.zeros(len(y), bool)
        else:
            score_path = _run_folder(st, gate["run"]) / "scores" / (row["sha"] + ".npz")
            with np.load(score_path, allow_pickle=False) as z:
                baseline = z["baseline"].astype(np.int8)
            y, human, _ = apply_reviews(st, sid, row["sha"], baseline)

        if not np.isin(y, (-1, 0, 1)).all():
            raise RuntimeError("Invalid reviewed labels: " + row["path"])
        if row["kind"] in E.NEG and np.any(y != 0):
            raise RuntimeError("A locked hard-negative recording contains a TAP label: " + row["path"])
        expected_rows = int(saved.get("rows") or len(y))
        if len(y) != expected_rows:
            raise RuntimeError("Label/source row count mismatch: " + row["path"])

        rel = BF.B._rel(rec)
        path = Path(label_dir) / rec.category / (Path(rel).name + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, y, allow_pickle=False)
        zone = human & (y >= 0)
        if zone.any():
            np.save(path.with_suffix(".zone.npy"), zone, allow_pickle=False)
        summaries.append(dict(
            rel=rel, sha=row["sha"], path=row["path"], fold=row["fold"],
            kind=row["kind"], rows=len(y), tap=int((y == 1).sum()),
            not_tap=int((y == 0).sum()), uncertain=int((y < 0).sum()),
            human_resolved=int(zone.sum()), boundary_ignored=0,
            boundary_promoted=0, validation_original=row["fold"] == E.VALID,
        ))

    dev = [r for r in summaries if r["fold"] in E.DEV]
    by_fold = {}
    for fold in (1, 2, 3, 4):
        group = [r for r in summaries if r["fold"] == fold]
        by_fold[str(fold)] = {
            key: sum(int(v[key]) for v in group)
            for key in ("rows", "tap", "not_tap", "uncertain", "human_resolved",
                        "boundary_ignored", "boundary_promoted")
        }
    snapshot = dict(
        policy=POLICY, run=gate["run"], label_revision=gate["revision"],
        session_id=sid, decisions=gate["decisions"], reviewed_rows=gate["reviewed_rows"],
        tap_decisions=gate["tap_decisions"], not_tap_decisions=gate["not_tap_decisions"],
        swipe_tap_decisions=gate["swipe_tap_decisions"],
        swipe_motion_only_negatives=gate["swipe_motion_only_negatives"],
        development_rows=sum(int(v["rows"]) for v in dev),
        excluded_uncertain_rows=sum(int(v["uncertain"]) for v in dev),
        resolved_tap_rows=sum(int(v["tap"]) for v in dev),
        resolved_not_tap_rows=sum(int(v["not_tap"]) for v in dev),
        human_resolved_rows=sum(int(v["human_resolved"]) for v in dev),
        boundary_ignored_rows=0, boundary_promoted_rows=0, by_fold=by_fold,
    )
    return snapshot, summaries
