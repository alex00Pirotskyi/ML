"""FIT CHECK teacher labels and adapter to the shared standard regression trainer.

Only the four dedicated contact-protocol folders are used. Teacher scores are
silver electrical-contact targets, not independently calibrated probabilities.
All rows from a recording stay together; duplicate decompressed contents are
excluded. Fold 0 is reserved from feature/model selection.
"""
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DATA" / "DATA_LONG_PRESS"
KINDS = ("CONNECTED", "DISCONNECTED", "LOOSE", "TABLE")
TEACHER = ROOT / "claude_research_lp" / "models"
MAX_BYTES = 4096
TRIALS = int(os.environ.get("FIT_CHECK_TRIALS", "1300"))
LABEL_VERSION = 2


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def run_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:12]


def features(df):
    """Use the standard feature extraction, including its exact Lean-lite emulator."""
    import build_tap_f1_dataset as B
    import tap_f1_features as F
    import generate_lean8_features as G
    raw=[c for c in df.columns if c.startswith("p_core->")]
    if not raw:
        raise ValueError("No firmware feature columns")
    # Standard base_fields can compute the existing firmware frame counter on
    # the fly for this data root, rather than looking for DATA_TAP_LEAN8.
    lite=not any(c in raw for c in F.LITE_COLUMNS) and set(G.PSD_NOW+G.WL).issubset(raw)
    previous=os.environ.get("TAP_F1_COMPUTE_FRAMES")
    try:
        os.environ["TAP_F1_COMPUTE_FRAMES"]="1"
        x,cols=B.base_fields(df,"FIT_CHECK",lite,aug=False)
    finally:
        if previous is None:
            os.environ.pop("TAP_F1_COMPUTE_FRAMES",None)
        else:
            os.environ["TAP_F1_COMPUTE_FRAMES"]=previous
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite firmware input")
    return x,cols


def regression_targets(labels, off_score, lw, kind, dead=2.2):
    """Conservative continuous silver labels. -1 means exclude, never negative.

    Teacher REST/OFF states require its existing causal evidence and persistence.
    ACTIVE and unknown are masked. The protocol is a consistency check, not a
    shortcut that assigns all three channels in a mixed-contact recording.
    """
    labels, off_score, lw = map(np.asarray, (labels, off_score, lw))
    if labels.shape != off_score.shape or labels.shape != lw.shape:
        raise ValueError("Teacher shape mismatch")
    if not np.isfinite(off_score).all():
        raise ValueError("Nonfinite teacher score")
    score = np.clip(off_score, 0, 1)
    on = labels == 0
    off = labels == 2
    quiet_off = off & (lw < dead)
    on &= lw >= dead
    if kind == "CONNECTED":
        off[:] = False  # contradictory recording evidence
    elif kind == "TABLE":
        on[:] = False
    # A quiet amplifier floor is independent evidence of no useful contact.
    y = np.full(labels.shape, -1, dtype=np.float32)
    y[on | off] = (1-score)[on | off]
    y[quiet_off & off] = 0
    # Teacher probabilities are not calibrated contact fractions. Retain their
    # continuous variation, with slightly lower weight near ambiguous contact.
    w = np.where(y >= 0, np.maximum(.25, 2*np.abs(y-.5)), 0).astype(np.float32)
    return y, w


def assign_folds(records):
    """Deterministic condition-stratified recording folds; never row splits."""
    for kind in KINDS:
        group = sorted((r for r in records if r["kind"] == kind), key=lambda r: r["sha"])
        for i, record in enumerate(group):
            record["fold"] = i % 5
    return records


def source_files(data):
    for kind in KINDS:
        folder = Path(data) / kind
        for p in sorted(folder.rglob("*")):
            if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")):
                yield kind, p


def source_bytes(path):
    return gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()


def teacher_for_fit():
    from claude_research_lp import label_long_press as lp

    class ContactTeacher(lp.ContactModel):
        def score(self, X, name):
            k = self.fold_of.get(self.group(name))
            if k is not None:
                return self.models[k].predict(X, num_threads=1), k
            return np.mean([m.predict(X, num_threads=1) for m in self.models], 0), -1

    return lp, ContactTeacher(TEACHER)


def auto_label(state, data=DATA, progress=lambda **kw: None):
    state = Path(state)
    run = run_id()
    folder = state / "labels" / run
    folder.mkdir(parents=True)
    lp, cm = teacher_for_fit()
    files = list(source_files(data))
    if not files:
        raise ValueError("No FIT CHECK files in CONNECTED/DISCONNECTED/LOOSE/TABLE")
    entries, duplicates, failed, seen = [], [], [], {}
    for i, (kind, path) in enumerate(files, 1):
        progress(stage="Auto-label", current=i-1, total=len(files), file=path.name)
        try:
            raw = source_bytes(path)
            sha = hashlib.sha256(raw).hexdigest()
            if sha in seen:
                duplicates.append({"file": str(path.relative_to(data)), "same_as": seen[sha]["path"],
                                   "conflicting_condition": kind != seen[sha]["kind"]})
                if kind != seen[sha]["kind"]:
                    seen[sha]["conflict"] = True
                continue
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            x, cols = features(df)
            t = df["Timestamp"].to_numpy(np.float64)
            if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
                raise ValueError("Invalid timestamps")
            f, grid, relative = lp.channel_features(df)
            lab, score, tfold = lp.channel_labels(f, cm, str(path))
            y, w = regression_targets(lab, score, f["lw"], kind, lp.LW_DEAD)
            # Existing LP teacher's 1s warmup is already masked.
            row = np.clip(np.searchsorted(grid, relative, side="right")-1, 0, len(grid)-1)
            y, w = y[row], w[row]
            # Pointer press is not a valid relaxed-hand observation.
            if "PointerState" in df:
                bad = df["PointerState"].to_numpy() != 0
                y[bad], w[bad] = -1, 0
            coverage = (y >= 0).mean(axis=0)
            means = [float(y[y[:, c] >= 0, c].mean()) if coverage[c] else None for c in range(3)]
            np.savez_compressed(folder / (sha + ".npz"), x=x, cols=np.asarray(cols,dtype=str), y=y, w=w, t=relative)
            record = dict(sha=sha, path=str(path.relative_to(data)), kind=kind,
                          rows=len(t), teacher_fold=int(tfold), coverage=coverage.tolist(),
                          quality=means, labeled=int((y >= 0).sum()))
            entries.append(record)
            seen[sha] = record
        except Exception as e:
            failed.append(dict(path=str(path.relative_to(data)), error=str(e)))
            print("Skipped", path, str(e), flush=True)
    entries = [r for r in entries if not r.get("conflict")]
    assign_folds(entries)
    if not entries or not any(r["labeled"] for r in entries):
        raise ValueError("No usable labels; check input/teacher files and columns")
    report = dict(version=LABEL_VERSION, run=run, source_files=len(files), recordings=entries, duplicates=duplicates,
                  failed=failed, labeled=sum(r["labeled"] for r in entries),
                  rows=sum(r["rows"] for r in entries), folder=str(folder),
                  note="Silver teacher scores; not measured per-channel contact truth.")
    atomic_json(folder / "manifest.json", report)
    atomic_json(state / "latest_labels.json", report)
    progress(stage="Auto-label", current=len(files), total=len(files))
    return report


def dataset(state, manifest):
    """Aligned standard base fields and three continuous targets.

    The feature schema is the intersection of firmware fields available in
    every accepted recording (including the reserved fold). This is schema
    inspection only, never target-based feature selection. Unknown channels
    remain -1, and partial rows are useful for held-out per-channel metrics.
    """
    if manifest.get("version")!=LABEL_VERSION:
        raise ValueError("Run Auto-label again: old custom-feature labels are not compatible with the standard pipeline")
    folder=Path(state)/"labels"/manifest["run"]
    records=manifest["recordings"]
    schemas=[]
    for rec in records:
        with np.load(folder/(rec["sha"]+".npz"),allow_pickle=False) as z:
            schemas.append(z["cols"].tolist())
    common=set(schemas[0]).intersection(*(set(c) for c in schemas[1:]))
    cols=[c for c in schemas[0] if c in common]
    if not cols:
        raise ValueError("No common standard firmware columns")
    xx,yy,ww,ff,rr=[],[],[],[],[]
    for i,rec in enumerate(records):
        with np.load(folder/(rec["sha"]+".npz"),allow_pickle=False) as z:
            x,y,w,t=(z[k] for k in ("x","y","w","t"))
        mapping={n:j for j,n in enumerate(schemas[i])}
        ix=[]
        known=np.any(y>=0,axis=1);complete=np.all(y>=0,axis=1)
        rows=np.flatnonzero(known)
        if not len(rows):
            continue
        # At most 10 samples/sec and 512 rows per recording. Prefer a fully
        # labeled observation within each bin; no invented labels.
        bins=np.floor(t[rows]/100).astype(np.int64)
        for group in np.split(rows,np.flatnonzero(np.diff(bins))+1):
            good=group[complete[group]]
            ix.append(int(good[0] if len(good) else group[0]))
        ix=np.asarray(ix)
        if len(ix)>512:
            ix=ix[np.linspace(0,len(ix)-1,512,dtype=int)]
        weight=w[ix].copy()
        weight/=np.maximum(1,(y[ix]>=0).sum(axis=0))[None,:]
        xx.append(x[ix][:,[mapping[n] for n in cols]])
        yy.append(y[ix]);ww.append(weight)
        ff.append(np.full(len(ix),rec["fold"],dtype=np.int8))
        rr.append(np.full(len(ix),i,dtype=np.int32))
    if not xx:
        raise ValueError("No labeled samples")
    return (*[np.concatenate(v) for v in (xx,yy,ww,ff,rr)],cols)


def train(state, trials=TRIALS, progress=lambda **kw: None):
    from train_regression import train_regression
    state=Path(state)
    manifest=read_json(state/"latest_labels.json")
    if not manifest:
        raise ValueError("Run Auto-label first")
    x,y,w,fold,record,cols=dataset(state,manifest)
    run=run_id()
    out=state/"models"/run
    report=train_regression(x,y,w,fold,record,cols,out,group="fit_3ch",
                            output_names=("CH1","CH2","CH3"),budget=MAX_BYTES,
                            trials=trials,progress=progress)
    report.update(run=run,label_run=manifest["run"],folder=str(out),
                  label_version=LABEL_VERSION,
                  note="Agreement with silver teacher only. Model budget is the standard export_plus static-array estimate, not linked Cortex-M4 flash. Validation is recording-level, not person-independent.")
    atomic_json(out/"report.json",report)
    atomic_json(state/"latest_model.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state",type=Path,required=True)
    parser.add_argument("action",choices=["label","train"])
    parser.add_argument("--lock-fd",type=int,required=True)
    parser.add_argument("--trials",type=int,default=TRIALS)
    args = parser.parse_args()
    status = args.state/"job.json"
    started = time.time()
    def progress(**kw):
        atomic_json(status,dict(status="running",action=args.action,started=started,**kw))
    try:
        progress(stage="Starting",current=0,total=1)
        if args.action=="label":
            auto_label(args.state,progress=progress)
        else:
            train(args.state,trials=args.trials,progress=progress)
        atomic_json(status,dict(status="complete",action=args.action,started=started,finished=time.time()))
    except BaseException as e:
        atomic_json(status,dict(status="failed",action=args.action,error=str(e),started=started,finished=time.time()))
        raise
    finally:
        os.close(args.lock_fd)

if __name__ == "__main__":
    main()
