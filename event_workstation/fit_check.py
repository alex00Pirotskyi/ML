"""Independent relaxed-hand FIT CHECK: teacher labels, compact regression, C export.

Only the four dedicated contact-protocol folders are used. Teacher scores are
silver electrical-contact targets, not independently calibrated probabilities.
All rows from a recording stay together; duplicate decompressed contents are
excluded. Fold 0 is reserved from feature/model selection.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DATA" / "DATA_LONG_PRESS"
KINDS = ("CONNECTED", "DISCONNECTED", "LOOSE", "TABLE")
TEACHER = ROOT / "claude_research_lp" / "models"
MAX_BYTES = 4096
TARGET_BYTES = 2048
TRIALS = 100
# Raw firmware fields only; no PSD mean, history, person, folder, timestamp
# or other-channel evidence in the deployed model.
FEATURES = ("wl", "wl_head", "wl_tail", "psd0", "psd1", "psd2", "psd3", "psd4",
            "head_tail", "psd01", "psd21", "psd43")
FEATURE_SETS = ((0, 1, 2, 3, 4, 5, 6, 7),
                (0, 1, 2, 3, 4, 7),
                (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
                (0, 3, 4, 5, 6, 7, 8, 9))
# Explicit, firmware-native expressions with float32 arithmetic.
C_EXPR = ("(float)p_core->wl[ch]", "(float)p_core->wl_head[ch]",
          "(float)p_core->wl_tail[ch]",
          *("(float)p_core->emg_psd[0][ch][%d]" % z for z in range(5)),
          "((float)p_core->wl_head[ch] / (1.0f + (float)p_core->wl_tail[ch]))",
          "((float)p_core->emg_psd[0][ch][0] - (float)p_core->emg_psd[0][ch][1])",
          "((float)p_core->emg_psd[0][ch][2] - (float)p_core->emg_psd[0][ch][1])",
          "((float)p_core->emg_psd[0][ch][4] - (float)p_core->emg_psd[0][ch][3])")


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
    """Return (source rows, channel, feature) in exact C feature order."""
    def col(fmt):
        return np.stack([df[fmt.format(c=c)].to_numpy(np.float32) for c in (1, 2, 3)], axis=1)
    wl, head, tail = (col("p_core->" + name + "[CH{c}]") for name in FEATURES[:3])
    psd = [col("p_core->emg_psd[0][CH{c}][" + str(z) + "]") for z in range(5)]
    raw = np.stack([wl, head, tail, *psd], axis=-1)
    if not np.isfinite(raw).all() or np.any(raw[..., :3] < 0):
        raise ValueError("Invalid/nonfinite firmware input")
    return np.stack([wl, head, tail, *psd, head / (np.float32(1) + tail),
                     psd[0]-psd[1], psd[2]-psd[1], psd[4]-psd[3]], axis=-1)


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
            x = features(df)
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
            np.savez_compressed(folder / (sha + ".npz"), x=x, y=y, w=w, t=relative)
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
    report = dict(run=run, source_files=len(files), recordings=entries, duplicates=duplicates,
                  failed=failed, labeled=sum(r["labeled"] for r in entries),
                  rows=sum(r["rows"] for r in entries), folder=str(folder),
                  note="Silver teacher scores; not measured per-channel contact truth.")
    atomic_json(folder / "manifest.json", report)
    atomic_json(state / "latest_labels.json", report)
    progress(stage="Auto-label", current=len(files), total=len(files))
    return report


def dataset(state, manifest):
    """Sample existing rows at most every 100ms, max 512 per channel/recording.
    Equalize recording-channel weight so long recordings do not dominate."""
    xx, yy, ww, ff, rr, cc = [], [], [], [], [], []
    folder = Path(state) / "labels" / manifest["run"]
    for i, rec in enumerate(manifest["recordings"]):
        with np.load(folder / (rec["sha"] + ".npz"), allow_pickle=False) as z:
            x, y, w, t = (z[k] for k in ("x", "y", "w", "t"))
        _, take = np.unique(np.floor(t/100).astype(np.int64), return_index=True)
        for c in range(3):
            # Select a labeled row within each time bin, not an unknown row.
            valid = np.flatnonzero(y[:, c] >= 0)
            if not len(valid):
                continue
            _, first = np.unique(np.floor(t[valid]/100).astype(np.int64), return_index=True)
            ix = valid[first]
            if len(ix) > 512:
                ix = ix[np.linspace(0, len(ix)-1, 512, dtype=int)]
            weight = w[ix, c]
            xx.append(x[ix, c]); yy.append(y[ix, c])
            ww.append(weight/max(1, len(ix)))
            ff.append(np.full(len(ix), rec["fold"], dtype=np.int8))
            rr.append(np.full(len(ix), i, dtype=np.int32))
            cc.append(np.full(len(ix), c, dtype=np.int8))
    if not xx:
        raise ValueError("No labeled samples")
    return tuple(np.concatenate(a) for a in (xx, yy, ww, ff, rr, cc))


def clip(p):
    return np.clip(p, 0, 1)


def metrics(y, p, w):
    d = clip(p) - y
    return dict(mae=float(np.average(np.abs(d), weights=w)),
                rmse=float(np.sqrt(np.average(d*d, weights=w))), samples=int(len(y)))


def pack_model(model):
    """7 bytes per node (float value, uint16 right index, uint8 feature),
    plus 2 bytes per root. Left child is the next preorder node."""
    values, right, feature, roots = [], [], [], []
    def add(node):
        i = len(values)
        values.append(0.); right.append(0); feature.append(255)
        if "leaf_value" in node:
            values[i] = float(np.float32(node["leaf_value"]))
        else:
            if node["decision_type"] != "<=":
                raise ValueError("Unexpected categorical/non-numeric tree")
            f = int(node["split_feature"])
            threshold = float(node["threshold"])
            v = np.float32(threshold)
            # Preserve <= for all representable float32 inputs.
            if float(v) > threshold:
                v = np.nextafter(v, np.float32(-np.inf))
            values[i] = float(v); feature[i] = f
            add(node["left_child"])
            right[i] = add(node["right_child"])
        return i
    for t in model.dump_model()["tree_info"]:
        roots.append(add(t["tree_structure"]))
    if len(values) >= 65536:
        raise ValueError("Tree index overflow")
    return dict(values=values, right=right, feature=feature, roots=roots,
                model_bytes=7*len(values)+2*len(roots))


def c_float(v):
    s = format(float(v), ".9g")
    if "." not in s and "e" not in s:
        s += ".0"
    return s + "f"


def export_header(model, selected, path):
    pack = pack_model(model)
    if pack["model_bytes"] > MAX_BYTES:
        raise ValueError("Model constant budget exceeded")
    def arr(ctype, name, data, fmt=str):
        return "static const %s %s[] = {%s};" % (ctype, name, ", ".join(map(fmt, data)))
    lines = ["/* Auto-generated FIT CHECK silver-label regression. Include after t_core. */",
             "#ifndef FIT_3CH_H", "#define FIT_3CH_H", "#include <stdint.h>",
             "#ifndef FIT_3CH_FORCE_INLINE",
             "#if defined(__STATIC_FORCEINLINE)", "#define FIT_3CH_FORCE_INLINE __STATIC_FORCEINLINE",
             "#elif defined(__GNUC__)", "#define FIT_3CH_FORCE_INLINE static inline __attribute__((always_inline))",
             "#else", "#define FIT_3CH_FORCE_INLINE static inline", "#endif", "#endif",
             "#define FIT_3CH_NUM_OUTPUTS 3",
             "#define FIT_3CH_MODEL_DATA_BYTES %du" % pack["model_bytes"],
             arr("float", "fit_3ch_values", pack["values"], c_float),
             arr("uint16_t", "fit_3ch_right", pack["right"]),
             arr("uint8_t", "fit_3ch_features", pack["feature"]),
             arr("uint16_t", "fit_3ch_roots", pack["roots"]),
             "FIT_3CH_FORCE_INLINE float fit_3ch_predict_channel(const t_core* p_core, uint8_t ch) {",
             "    const float x[] = {" + ", ".join(C_EXPR[i] for i in selected) + "};",
             "    float sum = 0.0f;",
             "    for (uint16_t t = 0; t < %du; ++t) {" % len(pack["roots"]),
             "        uint16_t n = fit_3ch_roots[t];",
             "        while (fit_3ch_features[n] != 255u) {",
             "            n = x[fit_3ch_features[n]] <= fit_3ch_values[n] ? (uint16_t)(n+1u) : fit_3ch_right[n];",
             "        }", "        sum += fit_3ch_values[n];", "    }",
             "    return sum < 0.0f ? 0.0f : (sum > 1.0f ? 1.0f : sum);", "}",
             "FIT_3CH_FORCE_INLINE void fit_3ch_predict_probabilities(const t_core* p_core, float probabilities[FIT_3CH_NUM_OUTPUTS]) {",
             "    probabilities[0] = fit_3ch_predict_channel(p_core, CH1);",
             "    probabilities[1] = fit_3ch_predict_channel(p_core, CH2);",
             "    probabilities[2] = fit_3ch_predict_channel(p_core, CH3);",
             "}", "#endif", ""]
    Path(path).write_text("\n".join(lines))
    return pack["model_bytes"]


def check_c(model, selected, x, header):
    """Compile the actual generated header and check all three outputs.
    Host C validates numerical parity, not Cortex-M4 flash or ABI."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return dict(status="not_run", reason="No host C compiler")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        shutil.copyfile(header, p/"FIT_3CH.h")
        (p/"check.c").write_text("""
#include <stdint.h>
enum { CH1, CH2, CH3 };
typedef struct { float wl[3], wl_head[3], wl_tail[3], emg_psd[1][3][5]; } t_core;
#include "FIT_3CH.h"
void check(const float *raw, float *out) {
    t_core core = {0};
    for (int c=0;c<3;++c) {
        core.wl[c]=raw[8*c]; core.wl_head[c]=raw[8*c+1]; core.wl_tail[c]=raw[8*c+2];
        for (int z=0;z<5;++z) core.emg_psd[0][c][z]=raw[8*c+3+z];
    }
    fit_3ch_predict_probabilities(&core,out);
}
""")
        subprocess.run([cc,"-std=c99","-O2","-shared","-fPIC",str(p/"check.c"),"-o",str(p/"check.so")],
                       check=True, capture_output=True, text=True)
        lib = ctypes.CDLL(str(p/"check.so"))
        fn = lib.check
        ptr = ctypes.POINTER(ctypes.c_float)
        fn.argtypes = [ptr, ptr]; fn.restype = None
        x = np.ascontiguousarray(x[:min(3000,len(x))], dtype=np.float32)
        n = len(x)//3*3
        x = x[:n]
        if not n:
            raise ValueError("Insufficient rows for C parity")
        raw = np.ascontiguousarray(x[:,:8])
        out = np.empty(n, np.float32)
        for i in range(0,n,3):
            fn(raw[i:i+3].ctypes.data_as(ptr), out[i:i+3].ctypes.data_as(ptr))
        expected = clip(model.predict(x[:,selected], num_threads=1))
        error = float(np.max(np.abs(expected-out)))
        if error > 2e-5:
            raise ValueError("Python/C mismatch: max error %g" % error)
        return dict(status="passed", max_abs_error=error, samples=n)


def fit_model(x,y,w,selected,params):
    import lightgbm as lgb
    return lgb.LGBMRegressor(objective="regression", verbosity=-1, n_jobs=2,
                             random_state=42, deterministic=True, force_col_wise=True,
                             **params).fit(x[:,selected], y, sample_weight=w).booster_


def train(state, trials=TRIALS, progress=lambda **kw: None):
    import optuna
    state = Path(state)
    manifest = read_json(state/"latest_labels.json")
    if not manifest:
        raise ValueError("Run Auto-label first")
    x,y,w,fold,record,channel = dataset(state,manifest)
    dev = fold != 0
    test = fold == 0
    folds = sorted(set(fold[dev].tolist()))
    if len(folds)<2 or not test.any() or not dev.any():
        raise ValueError("Not enough separate recording folds")
    # No fold-0 row is used for fitting or selecting.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    def objective(trial):
        selected = FEATURE_SETS[trial.suggest_int("features",0,len(FEATURE_SETS)-1)]
        depth = trial.suggest_int("max_depth",2,3)
        params = dict(max_depth=depth, num_leaves=2**depth,
                      n_estimators=trial.suggest_int("n_estimators",8,32),
                      min_child_samples=trial.suggest_int("min_child_samples",16,96),
                      learning_rate=trial.suggest_float("learning_rate",.05,.25,log=True))
        scores, sizes = [], []
        for f in folds:
            a,b = dev & (fold!=f), fold==f
            m = fit_model(x[a],y[a],w[a],selected,params)
            size = pack_model(m)["model_bytes"]
            sizes.append(size)
            if size > MAX_BYTES:
                raise optuna.TrialPruned()
            p = clip(m.predict(x[b][:,selected],num_threads=1))
            scores.append(float(np.average((p-y[b])**2,weights=w[b])))
        trial.set_user_attr("size_bytes",max(sizes))
        return float(np.mean(scores))
    def callback(study,trial):
        progress(stage="Optuna",current=trial.number+1,total=trials)
        if (trial.number+1)%10==0:
            print("FIT CHECK trials",trial.number+1,"/",trials,flush=True)
    study.optimize(objective,n_trials=trials,callbacks=[callback],gc_after_trial=True)
    complete = [t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise ValueError("No trial within model budget")
    # Prefer a small model within 0.01 RMSE of best CV result.
    best_rmse = min(t.value**.5 for t in complete)
    near = [t for t in complete if t.value**.5 <= best_rmse+.01]
    ordered = sorted(near,key=lambda t:(t.user_attrs["size_bytes"]>TARGET_BYTES,
                                       t.user_attrs["size_bytes"],t.value))
    ordered += sorted([t for t in complete if t not in near],key=lambda t:t.value)
    for choice in ordered:
        params = dict(choice.params)
        selected = FEATURE_SETS[params.pop("features")]
        params["num_leaves"] = 2**params["max_depth"]
        model = fit_model(x[dev],y[dev],w[dev],selected,params)
        if pack_model(model)["model_bytes"] <= MAX_BYTES:
            break
    else:
        raise ValueError("No final model within budget")
    run = run_id()
    out = state/"models"/run
    out.mkdir(parents=True)
    model.save_model(str(out/"model.txt"))
    size = export_header(model,selected,out/"FIT_3CH.h")
    progress(stage="C parity and held-out evaluation",current=trials,total=trials)
    parity = check_c(model,selected,x[dev],out/"FIT_3CH.h")
    pred = clip(model.predict(x[test][:,selected],num_threads=1))
    # Deterministic reference: development-only weighted mean of teacher targets
    # and a simple WL range rule fitted from confident rest/connected samples.
    baseline = float(np.average(y[dev],weights=w[dev]))
    known = dev & (y>=.8)
    if known.any():
        lo,hi = np.quantile(x[known,0],[.01,.99])
        rule = ((x[test,0]>=lo)&(x[test,0]<=hi)).astype(float)
        rule_metrics = metrics(y[test],rule,w[test])
    else:
        rule_metrics = None
    report = dict(run=run, label_run=manifest["run"], folder=str(out), model_bytes=size,
                  budget_bytes=MAX_BYTES, target_bytes=TARGET_BYTES, features=[FEATURES[i] for i in selected],
                  feature_indices=list(selected), parameters=params, trials=trials,
                  cv_rmse=choice.value**.5, best_cv_rmse=best_rmse,
                  holdout=metrics(y[test],pred,w[test]),
                  constant_baseline=metrics(y[test],np.full(test.sum(),baseline),w[test]),
                  wl_baseline=rule_metrics, c_parity=parity,
                  development_recordings=int(len(set(record[dev]))), heldout_recordings=int(len(set(record[test]))),
                  heldout_by_channel={str(c+1):metrics(y[test][channel[test]==c],pred[channel[test]==c],w[test][channel[test]==c])
                                      for c in range(3) if (channel[test]==c).any()},
                  note="Agreement with silver teacher only. Model bytes are C constant arrays, not linked Cortex-M4 flash.")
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
