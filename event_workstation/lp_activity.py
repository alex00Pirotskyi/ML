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

from . import activity_labels as teacher, activity_psd as psd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"DATA"/"DATA_LONG_PRESS"
MAX_BYTES=20*1024
TRIALS=int(os.environ.get("LP_ACTIVITY_TRIALS","40"))
MAX_TRIALS=100000
LABEL_VERSION=3
PIPELINE="lp-activity-v3"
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


def validate_detection_header(folder):
    """A V8 score must never be served as a V3–V7 intensity model."""
    from .activity_v8 import SCHEMA, TEACHER, FEATURES
    from .activity_v8.encoder import NAMES
    folder = Path(folder)
    report = read_json(folder / "report.json", {})
    path = folder / "LP_ACTIVITY.h"
    header = path.read_bytes()
    parity = report.get("parity", {})
    size = parity.get("hardware", {}).get("linked_bytes")
    fields = report.get("selected_features", [])
    if ((report.get("schema"), report.get("teacher"), report.get("features"), report.get("runtime"))
            != (SCHEMA, TEACHER, FEATURES, 8)
            or report.get("snapshot", {}).get("schema") != SCHEMA
            or not fields or not set(fields).issubset(NAMES)
            or parity.get("percent_mismatches") != 0 or parity.get("event_mismatches") != 0
            or not 0 < parity.get("frames", 0) or parity.get("max_error", 1) > 1e-5
            or (size is not None and not 0 < size <= MAX_BYTES)
            or hashlib.sha256(header).hexdigest() != parity.get("sha256")
            or b"#define LP_ACTIVITY_RUNTIME_VERSION 8" not in header.splitlines()
            or b"#define LP_ACTIVITY_LOCAL_DETECTION 1" not in header.splitlines()
            or b"lp_activity_v8_reset(" not in header or b"lp_activity_v8_update(" not in header
            or b"lp_activity_v8_predict(" not in header):
        raise ValueError("Incompatible detection model or incomplete stream verification")
    return path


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


def features(df, rel):
    """Build electrode-local activity features with the embedded spectral kernel."""
    try:
        values = psd.extract(df)
    except ValueError as exc:
        raise ValueError(f"{rel}: {exc}") from exc
    return values.reshape(len(df), -1), psd.COLUMNS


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
        # Never move a known development group into the original study holdout.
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
        fields = set(psd.RAW) | {"Timestamp", "MonotonicTimeUs", "psd_mean_applied"}
        df = pd.read_csv(io.BytesIO(raw), usecols=fields.__contains__, low_memory=False)
        if "psd_mean_applied" in df and not pd.to_numeric(df["psd_mean_applied"], errors="coerce").eq(0).all():
            raise ValueError("Expected original log PSD codes. Restore the raw recording before labeling.")
        t = _time_ms(df)
        if t[-1] - t[0] > max(60000., len(t) * 100.):
            raise ValueError("Invalid recording duration")
        if "Timestamp" not in df:
            df["Timestamp"] = t
        x, cols = features(df, Path("DATA_LONG_PRESS") / kind / src.name)
        y, w, floors = teacher.label_recording(df)
        if kind in teacher.EXCLUDED:
            # These protocols cannot reliably attribute contact to an electrode.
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
        np.savez_compressed(tmp, x=x[ix], cols=np.asarray(cols, dtype=str),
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
        excluded_protocols=teacher.EXCLUDED,floor_range_db=teacher.FLOOR_RANGE,db_knots=teacher.DB_KNOTS,levels=teacher.LEVELS,
        sampling_ms={"TAP_SWIPE":SAMPLE_BIN_MS,"other":40.},max_rows_per_recording=MAX_ROWS_PER_RECORDING,
        note="Relative PSD level above the 5th percentile of each usable channel. Automatic estimates.")
    atomic_json(folder/"manifest.json",manifest)
    atomic_json(state/"latest_labels.json",manifest)
    progress(stage="Estimate resting levels and activity",current=len(files),total=len(files),labeled=len(entries))
    return manifest


def dataset(state,manifest,*,with_times=False):
    if manifest.get("version")!=LABEL_VERSION or manifest.get("pipeline")!=PIPELINE or manifest.get("teacher_version")!=teacher.VERSION:
        raise ValueError("Run activity Auto-label again; incompatible label manifest")
    folder=Path(state)/"labels"/manifest["run"];records=manifest["recordings"]
    schemas=[]
    for r in records:
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:schemas.append(z["cols"].tolist())
    common=set(schemas[0]).intersection(*(set(x) for x in schemas[1:]))
    cols=[n for n in schemas[0] if n in common]
    if not cols:raise ValueError("No common standard firmware feature columns")
    xx=[];yy=[];ww=[];ff=[];rr=[];times=[]
    for i,r in enumerate(records):
        with np.load(folder/(r["sha"]+".npz"),allow_pickle=False) as z:
            x,y,w=(z[k] for k in ("x","y","w"))
            if with_times:
                # No temporal targets for an older custom cache without timestamps.
                t=z["t"] if "t" in z else np.full(len(x),np.nan)
                if t.shape!=(len(x),):raise ValueError("Invalid PSD label timestamps")
        known=np.any((y>=0)&(w>0),axis=1)
        ix=np.flatnonzero(known)
        if not len(ix):continue
        mapping={n:j for j,n in enumerate(schemas[i])}
        if with_times:times.append(t[ix])
        xx.append(x[ix][:,[mapping[n] for n in cols]])
        yy.append(y[ix]);ww.append(w[ix])
        ff.append(np.full(len(ix),r["fold"],np.int8))
        rr.append(np.full(len(ix),i,np.int32))
    if not xx:raise ValueError("No confident channel activity targets")
    X,Y,W,FOLD,REC=[np.concatenate(v) for v in (xx,yy,ww,ff,rr)]
    if len(set(FOLD[FOLD!=0].tolist()))<2:
        raise ValueError("Not enough labeled participant folds for development")
    if not np.any(FOLD==0):raise ValueError("No reserved subject-held-out fold 0")
    result=X,Y,W,FOLD,REC,cols
    return result+(np.concatenate(times),) if with_times else result


def train(state,trials=TRIALS,progress=lambda **kw:None,*,replay_data=None):
    from .activity_training import train_activity
    if isinstance(trials,bool) or not isinstance(trials,int) or not 1<=trials<=MAX_TRIALS:
        raise ValueError(f"Trials must be 1..{MAX_TRIALS}")
    state=Path(state);manifest=read_json(state/"latest_labels.json")
    if not manifest:raise ValueError("Run Auto-label first")
    x,y,w,fold,record,cols,t=dataset(state,manifest,with_times=True)
    run=run_id();out=state/"models"/run
    report = train_activity(x, y, w, fold, record, cols, manifest["recordings"], out,
                            OUTPUT_NAMES, MAX_BYTES, trials, progress, times=t)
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
        feature_policy="PSD only. Per-channel causal dB changes and relative levels. Fold-local RFE.",
        targets="Smoothed PSD dB over each channel floor, mapped to a continuous 0..1 index",
        db_knots=teacher.DB_KNOTS,levels=teacher.LEVELS,
        note="Sample metrics compare the base model with offline PSD estimates. Streaming replay includes contact checks and sustained level calibration. No force reference.")
    if replay_data is not None:
        from .activity_replay import evaluate
        from .activity_contact_replay import evaluate_contact
        progress(stage="Replay compiled firmware on held-out recordings", current=0, total=1)
        report["replay"] = evaluate(header, replay_data, records=manifest["recordings"], stress=True)
        # Contact protocols are optional in small custom training sets.
        if all(manifest["groups"].get(k) for k in ("CONNECTED", "DISCONNECTED")):
            progress(stage="Check simulated loss of contact", current=0, total=1)
            report["contact_replay"] = evaluate_contact(header, replay_data)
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
    def progress(**kw):atomic_json(status,dict(pipeline=PIPELINE,status="running",action=a.action,started=started,**kw))
    try:
        progress(stage="Starting",current=0,total=1)
        if a.action in ("label", "run"):
            auto_label(a.state, progress=progress)
        if a.action in ("train", "run"):
            progress(stage="Load activity labels", current=0, total=1)
            train(a.state, trials=a.trials, progress=progress, replay_data=DATA)
        atomic_json(status,dict(pipeline=PIPELINE,status="complete",action=a.action,started=started,finished=time.time()))
    except BaseException as exc:
        atomic_json(status,dict(pipeline=PIPELINE,status="failed",action=a.action,error=f"{type(exc).__name__}: {exc}",started=started,finished=time.time()))
        raise
    finally:
        os.close(a.lock_fd)


if __name__=="__main__":main()
