"""Train the workstation's three-channel relative muscle-activity estimator."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from . import activity_labels as teacher

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"DATA"/"DATA_LONG_PRESS"
MAX_BYTES=20*1024
TRIALS=int(os.environ.get("LP_ACTIVITY_TRIALS","40"))
MAX_TRIALS=100000
LABEL_VERSION=2
PIPELINE="lp-activity-v2"
MIN_CHANNEL_CONFIDENCE=.25
SAMPLE_BIN_MS=100.
MAX_ROWS_PER_RECORDING=512
OUTPUT_NAMES=("CH1_ACTIVITY","CH2_ACTIVITY","CH3_ACTIVITY")
KINDS=("CONNECTED","DISCONNECTED","LOOSE","NOTHING","TABLE",
       "MID_LONG_PRESS","SOFT_LONG_PRESS","STRONG_LONG_PRESS","LONG_PRESS",
       "DRAG_AND_DROP","TAP","SWIPE")
ARTIFACTS=("LP_ACTIVITY.h","report.json","model.pkl","model_info.json",
           "feature_schema.json","rfe_report.json")


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(tmp,path)


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def run_id():
    return time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:12]


def source_files(data=DATA):
    for kind in KINDS:
        folder=Path(data)/kind
        if folder.is_dir():
            for path in sorted(folder.rglob("*.csv.gz")):
                if path.is_file():yield kind,path


def source_bytes(path):
    raw=Path(path).read_bytes()
    return gzip.decompress(raw) if str(path).endswith(".gz") else raw


def _time_ms(df):
    if "Timestamp" in df:
        t=pd.to_numeric(df["Timestamp"],errors="coerce").to_numpy(np.float64)
    elif "MonotonicTimeUs" in df:
        t=pd.to_numeric(df["MonotonicTimeUs"],errors="coerce").to_numpy(np.float64)*.001
    else:
        raise ValueError("Recording has no Timestamp or MonotonicTimeUs")
    if len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid or non-monotonic recording timestamps")
    return t


def sample_indices(t, bin_ms=SAMPLE_BIN_MS):
    """One middle observation per time bin, capped without target-based selection."""
    t=np.asarray(t,np.float64)
    if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid sampling timestamps")
    bins=np.floor((t-t[0])/bin_ms).astype(np.int64)
    starts=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1]
    ends=np.r_[starts[1:],len(t)]
    idx=starts+(ends-starts)//2
    if len(idx)>MAX_ROWS_PER_RECORDING:
        idx=idx[np.linspace(0,len(idx)-1,MAX_ROWS_PER_RECORDING,dtype=np.int64)]
    return idx.astype(np.int64)


def features(df,rel):
    """Use the standard base extractor and recompute the firmware Lean-lite history."""
    import tap_f1_features as F
    from research.gesture import generate_lean8_features as G
    raw = [c for c in df if c.startswith("p_core->") and c not in F.LITE_COLUMNS]
    required = set(G.PSD_NOW) | {f"p_core->{kind}[CH{ch}]" for ch in (1, 2, 3)
                                 for kind in ("wl", "wl_head", "wl_tail")}
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"{rel}: missing WL or EMG PSD fields: {missing[:6]}")
    # Same nominal frame detection as base_fields(..., lite=True), without
    # changing TAP_F1_COMPUTE_FRAMES in a long-lived process.
    frames = np.zeros(len(df), np.int64)
    frames[G.frame_rows(df[G.PSD_NOW].to_numpy(np.int64), df[G.WL].to_numpy(np.float64))] = 1
    base = df[raw].to_numpy(np.float32)
    x = np.hstack([base, F.lite_rows(base, raw, np.cumsum(frames))])
    cols = raw + F.LITE_COLUMNS
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite standard firmware feature")
    return x, cols


def activity_targets(labels):
    """Legacy V1 conversion for callers inspecting older V3 teacher labels.

    activity = ACTIVE / (ACTIVE + REST)
    weight = ACTIVE + REST
    OFF / UNKNOWN never become a fabricated zero-activity target.
    """
    names=lambda kind:[f"lp_{kind}_ch{ch}" for ch in (1,2,3)]
    rest=labels[names("resting")].to_numpy(np.float32)
    active=labels[names("high_activity")].to_numpy(np.float32)
    off=labels[names("disconnection")].to_numpy(np.float32)
    unknown=labels[names("unknown")].to_numpy(np.float32)
    if not (rest.shape==active.shape==off.shape==unknown.shape) or rest.ndim!=2 or rest.shape[1]!=3:
        raise ValueError("Expected three per-channel REST/ACTIVE/OFF/UNKNOWN targets")
    if not all(np.isfinite(x).all() for x in (rest,active,off,unknown)):
        raise ValueError("Nonfinite LP teacher output")
    rest=np.clip(rest,0,1);active=np.clip(active,0,1)
    confidence=np.clip(rest+active,0,1)
    known=(confidence>=MIN_CHANNEL_CONFIDENCE)&(off<.75)&(unknown<.75)
    y=np.full(confidence.shape,-1,np.float32)
    y[known]=active[known]/np.maximum(confidence[known],1e-6)
    w=np.where(known,confidence,0).astype(np.float32)
    return np.clip(y, -1, 1),w,confidence


def assign_subject_folds(records):
    """Prefer the research split. Small custom datasets still need five groups."""
    users = sorted({r["user"] for r in records})
    if len(users) < 5:
        raise ValueError(f"Need at least five identifiable participants; found {len(users)}")
    folds = {u: teacher.participant_fold(u) for u in users}
    if set(folds.values()) != set(range(5)):
        # Never move a known development group into the contact teacher's holdout.
        known = teacher.contact_spec()["person_group_fold"]
        missing = sorted(set(range(5)) - {folds[u] for u in users if u in known})
        new = [u for u in users if u not in known]
        if len(new) < len(missing):
            raise ValueError("Missing research participant folds. Include the complete DATA_LONG_PRESS directory.")
        folds.update(zip(new, missing))
    for r in records:
        r["fold"] = folds[r["user"]]
    return records


def _label_file(kind, src, folder):
    """Return only metadata to the coordinator, keeping feature matrices on disk."""
    try:
        raw = source_bytes(src)
        sha = hashlib.sha256(raw).hexdigest()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        if "psd_mean_applied" in df and not pd.to_numeric(df["psd_mean_applied"], errors="coerce").eq(0).all():
            raise ValueError("Expected original log PSD codes. Restore the raw recording before labeling.")
        t = _time_ms(df)
        if t[-1] - t[0] > max(60000., len(t) * 100.):
            raise ValueError("Invalid recording duration for the 10 ms label grid")
        if "Timestamp" not in df:
            df["Timestamp"] = t
        x, cols = features(df, Path("DATA_LONG_PRESS") / kind / src.name)
        # A strict whitelist is applied again by the channel feature builder.
        keep = [j for j, n in enumerate(cols) if n.startswith(
            ("p_core->cload_lite.", "p_core->wl", "p_core->emg_psd["))]
        cols = [cols[j] for j in keep]
        y, w, floors = teacher.label_recording(df)
        if kind == "TABLE":
            # No wearer. Even a false good-contact score cannot represent EMG.
            y.fill(-1)
            w.fill(0)
            floors = [None] * 3
        ix = sample_indices(t, 40. if kind not in ("TAP", "SWIPE") else SAMPLE_BIN_MS)
        y, w = y[ix], w[ix]
        row = dict(sha=sha, kind=kind, user=teacher.participant(src), rows=len(t), samples=len(ix),
                   floor_db=floors, coverage=(y >= 0).mean(0).tolist(),
                   labeled_samples=int(np.any(y >= 0, axis=1).sum()),
                   complete_samples=int(np.all(y >= 0, axis=1).sum()),
                   complete_fraction=float(np.mean(np.all(y >= 0, axis=1))),
                   mean_activity=[float(y[y[:, c] >= 0, c].mean()) if np.any(y[:, c] >= 0) else None
                                  for c in range(3)])
        # Identical sources may be processed concurrently. Only complete files
        # can become visible, and conflicting copies never enter the manifest.
        tmp = folder / (sha + "." + uuid.uuid4().hex + ".npz")
        np.savez_compressed(tmp, x=x[np.ix_(ix, keep)], cols=np.asarray(cols, dtype=str),
                            y=y, w=w, t=(t[ix]-t[0]).astype(np.float32))
        os.replace(tmp, folder / (sha + ".npz"))
        return row
    except (ValueError, KeyError, EOFError, gzip.BadGzipFile, pd.errors.ParserError) as exc:
        return dict(error=f"{type(exc).__name__}: {exc}"[:300])


def auto_label(state, data=DATA, progress=lambda **kw: None):
    """Prepare one versioned cache with deduplicated, masked channel targets."""
    state, data, run = Path(state), Path(data), run_id()
    folder = state / "labels" / run
    folder.mkdir(parents=True, exist_ok=True)
    files = list(source_files(data))
    if not files:
        raise ValueError("No DATA_LONG_PRESS recordings found")
    entries, duplicates, conflicts, failed, seen = [], [], [], [], {}
    workers = min(len(files), max(1, int(os.environ.get("LP_ACTIVITY_WORKERS", min(8, os.cpu_count() or 1)))))
    progress(stage="Estimate resting levels and activity", current=0, total=len(files))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, return_as="generator")(
            delayed(_label_file)(kind, src, folder) for kind, src in files)
        for i, ((kind, src), row) in enumerate(zip(files, results), 1):
            row["path"] = str(src.relative_to(data))
            if "error" in row:
                failed.append(row)
                print("LP_ACTIVITY_SKIP", row, flush=True)
            elif row["sha"] in seen:
                previous = seen[row["sha"]]
                if previous["kind"] != kind:
                    previous["conflict"] = True
                    conflicts.append(dict(sha=row["sha"], first=previous["path"], second=row["path"],
                                          groups=[previous["kind"], kind]))
                else:
                    duplicates.append(dict(path=row["path"], same_as=previous["path"]))
            else:
                entries.append(row)
                seen[row["sha"]] = row
            if i % 10 == 0 or i == len(files):
                progress(stage="Estimate resting levels and activity", current=i, total=len(files),
                         labeled=len(entries), failed=len(failed))
    entries = [r for r in entries if not r.get("conflict")]
    if not any(r["labeled_samples"] for r in entries):
        raise ValueError("No usable muscle activity labels. Check contact, timestamps and raw firmware fields.")
    assign_subject_folds(entries)
    groups={}
    for kind in KINDS:
        rows=[r for r in entries if r["kind"]==kind]
        if rows:
            groups[kind]=dict(recordings=len(rows),complete_fraction=float(np.mean([r["complete_fraction"] for r in rows])),
                channel_coverage=[float(np.mean([r["coverage"][c] for r in rows])) for c in range(3)])
    fold_summary={}
    for fold in range(5):
        rows=[r for r in entries if r["fold"]==fold]
        fold_summary[str(fold)]=dict(recordings=len(rows),participants=len(set(r["user"] for r in rows)),
                                     complete_samples=sum(r["complete_samples"] for r in rows))
    manifest=dict(version=LABEL_VERSION,pipeline=PIPELINE,run=run,teacher_version=teacher.VERSION,
        source_files=len(files),recordings=entries,duplicates=duplicates,conflicts=conflicts,failed=failed,
        groups=groups,folds=fold_summary,participants=len(set(r["user"] for r in entries)),
        labeled_samples=sum(r["labeled_samples"] for r in entries),
        complete_samples=sum(r["complete_samples"] for r in entries),
        contact_teacher="contact_fold0.txt",db_knots=teacher.DB_KNOTS,levels=teacher.LEVELS,
        sampling_ms={"TAP_SWIPE":SAMPLE_BIN_MS,"other":40.},max_rows_per_recording=MAX_ROWS_PER_RECORDING,
        note="Relative WL level over a good-contact 5th percentile baseline. Silver labels only.")
    atomic_json(folder/"manifest.json",manifest)
    atomic_json(state/"latest_labels.json",manifest)
    progress(stage="Estimate resting levels and activity",current=len(files),total=len(files),labeled=len(entries))
    return manifest


def dataset(state,manifest):
    if manifest.get("version")!=LABEL_VERSION or manifest.get("pipeline")!=PIPELINE:
        raise ValueError("Run activity Auto-label again; incompatible label manifest")
    folder=Path(state)/"labels"/manifest["run"];records=manifest["recordings"]
    schemas=[]
    for r in records:
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:schemas.append(z["cols"].tolist())
    common=set(schemas[0]).intersection(*(set(x) for x in schemas[1:]))
    cols=[n for n in schemas[0] if n in common]
    if not cols:raise ValueError("No common standard firmware feature columns")
    xx=[];yy=[];ww=[];ff=[];rr=[]
    for i,r in enumerate(records):
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:
            x,y,w=(z[k] for k in ("x","y","w"))
        known=np.any((y>=0)&(w>0),axis=1)
        ix=np.flatnonzero(known)
        if not len(ix):continue
        mapping={n:j for j,n in enumerate(schemas[i])}
        xx.append(x[ix][:,[mapping[n] for n in cols]])
        yy.append(y[ix]);ww.append(w[ix])
        ff.append(np.full(len(ix),r["fold"],np.int8))
        rr.append(np.full(len(ix),i,np.int32))
    if not xx:raise ValueError("No confident channel activity targets")
    X,Y,W,FOLD,REC=[np.concatenate(v) for v in (xx,yy,ww,ff,rr)]
    if len(set(FOLD[FOLD!=0].tolist()))<2:
        raise ValueError("Not enough labeled participant folds for development")
    if not np.any(FOLD==0):raise ValueError("No reserved subject-held-out fold 0")
    return X,Y,W,FOLD,REC,cols


def train(state,trials=TRIALS,progress=lambda **kw:None):
    from .activity_training import train_activity
    if isinstance(trials,bool) or not isinstance(trials,int) or not 1<=trials<=MAX_TRIALS:
        raise ValueError(f"Trials must be 1..{MAX_TRIALS}")
    state=Path(state);manifest=read_json(state/"latest_labels.json")
    if not manifest:raise ValueError("Run Auto-label first")
    x,y,w,fold,record,cols=dataset(state,manifest)
    run=run_id();out=state/"models"/run
    report = train_activity(x, y, w, fold, record, cols, manifest["recordings"], out,
                            OUTPUT_NAMES, MAX_BYTES, trials, progress)
    header = out / "LP_ACTIVITY.h"
    complete=np.all((y>=0)&(w>0),axis=1)
    report.update(run=run,label_run=manifest["run"],label_version=LABEL_VERSION,
        teacher_version=manifest["teacher_version"],pipeline=PIPELINE,output_names=list(OUTPUT_NAMES),folder=str(out),
        model_bytes=int(report["model_bytes"]),budget_bytes=MAX_BYTES,
        trials=trials,training_rows=int(report["training_rows"]),
        header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
        complete_development_rows=int(np.sum(complete&(fold!=0))),
        partial_development_rows=int(np.sum((fold!=0)&~complete)),
        fold_policy="LP research participant groups, fold 0 reserved for final evaluation",
        feature_policy="Per-channel Lean-lite history, WL, PSD and within-channel contrasts. Fold-local RFE.",
        targets="Smoothed dB above each good-contact resting floor, mapped to a continuous 0..1 index",
        db_knots=teacher.DB_KNOTS,levels=teacher.LEVELS,
        note="Agreement with offline EMG estimates. No force sensor or independent muscle-strength labels.")
    atomic_json(out/"report.json",report)
    atomic_json(state/"latest_model.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("action",choices=("label","train","run"))
    p.add_argument("--lock-fd",type=int,required=True)
    p.add_argument("--trials",type=int,default=TRIALS)
    a=p.parse_args();started=time.time();status=a.state/"job.json"
    def progress(**kw):atomic_json(status,dict(status="running",action=a.action,started=started,**kw))
    try:
        progress(stage="Starting",current=0,total=1)
        if a.action in ("label", "run"):
            auto_label(a.state, progress=progress)
        if a.action in ("train", "run"):
            progress(stage="Load activity labels", current=0, total=1)
            train(a.state, trials=a.trials, progress=progress)
        atomic_json(status,dict(status="complete",action=a.action,started=started,finished=time.time()))
    except BaseException as exc:
        atomic_json(status,dict(status="failed",action=a.action,error=f"{type(exc).__name__}: {exc}",started=started,finished=time.time()))
        raise
    finally:
        os.close(a.lock_fd)


if __name__=="__main__":main()
