#!/usr/bin/env python3
"""Which metric should pick the TAP model? Row metrics (F1 at 0.85, ROC AUC, PR AUC, log loss, ...) against what the
firmware does with the model (taps per press, false taps per minute), on recordings no model was trained on.

A population of models (the trainer's top candidates + XGBoost / LightGBM of varied size, learning rate, class
weight, regularization) is trained on the training folds. The held-out fold 0 (every recording, from the raw files)
is split by file into two gesture-balanced halves A and B. Every metric is computed on one half; the outcome is the
back test on the other half: the firmware's tap rule (nearest-0.05 Q20, 1.1 s warm-up, HID clicks), U = taps (%) -
2 x false taps per minute (mean over the movement kinds, fist and finger twice) at the model's best FIRE, and the
taps at 1 false tap per minute. A good metric ranks the models like the outcome and its pick loses little U.

    python research/gesture/tap_metric_study.py prepare  TRAIN_FOLDER [--work W]   # fold 0 from raw -> cache
    python research/gesture/tap_metric_study.py train    TRAIN_FOLDER --data DATA_TAP_F1 [--n 40]
    python research/gesture/tap_metric_study.py evaluate TRAIN_FOLDER
    python research/gesture/tap_metric_study.py report   TRAIN_FOLDER [--out research/gesture/TAP_METRICS.md]

TRAIN_FOLDER: a make train output (TAP_feature_schema.json, the trainer's models); --data: its DATA_TAP_F1.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture")]

GUARD_MS = (-200.0, 300.0)           # rows this close to a labelled tap top count neither way in the *_guard metrics
BUDGET_PM = 1.0                      # taps at this many false taps per minute (weighted mean over the kinds)
FOLDERS = ("TAP", "SWIPE", "FINGER", "WRIST", "ARM", "BAND", "NOTHING")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================ prepare
def fold_files(fold, roadmap=ROOT / "DATA" / "fold_roadmap_files.json"):
    rec = json.loads(Path(roadmap).read_text())["files"]
    out = []
    for f in rec:
        d = f["destinations"][0]
        if f["fold_id"] == fold and d["dataset"] == "DATA_TAP" and d["category"] in FOLDERS \
                and not f.get("exclude_from_training"):
            out.append(dict(rel=d["relative_csv_path"], folder=d["category"], gesture=f["gesture"], file_id=f["file_id"],
                            class_id=d["class_id"]))
    return sorted(out, key=lambda r: r["rel"])


def halves(files):
    """file-level, gesture-balanced halves: inside every (folder, gesture) the files alternate A / B, the alternation
    running on across the groups so that odd-sized groups do not all start in A"""
    by = {}
    for r in files:
        by.setdefault((r["folder"], r["gesture"]), []).append(r)
    k = 0
    for _, rs in sorted(by.items()):
        for r in sorted(rs, key=lambda r: r["file_id"]):
            r["half"] = "AB"[k % 2]
            k += 1
    return files


def _prep_one(job):
    rec, names = job
    import build_tap_f1_dataset as BUILD
    import tap_f1_features as F
    src = BUILD._source(rec["rel"])
    df = pd.read_csv(src, low_memory=False)
    y, _ = BUILD.labels(df, rec["folder"], src.name, "legacy", src)
    y = np.asarray(y, np.int8)
    if int((y >= 0).sum()) < BUILD.MIN_ROWS:
        return None
    B, cols = BUILD.base_fields(df, rec["rel"], True)
    X = F.FeatureMaker(cols, names)(B).astype(np.float32)
    cid = df["class_id"].to_numpy() if "class_id" in df else np.full(len(df), rec["class_id"])
    target = np.where(y < 0, -1, ((y > 0) & (cid == 1)).astype(np.int8)).astype(np.int8)
    t = df["Timestamp"].to_numpy(np.float64)
    return dict(X=X, y=target, t=t - t[0], ptr=(df["PointerState"].to_numpy() != 0), **rec)


def prepare(train_folder, work):
    names = json.loads((Path(train_folder) / "TAP_feature_schema.json").read_text())["feature_names"]
    files = halves(fold_files(0))
    log(f"prepare: {len(files)} held-out recordings (fold 0), {len(names)} inputs")
    out = []
    with ProcessPoolExecutor(2) as ex:
        for i, r in enumerate(ex.map(_prep_one, [(f, names) for f in files], chunksize=4), 1):
            if r is not None:
                out.append(r)
            if i % 100 == 0:
                log(f"  {i}/{len(files)}")
    meta = [{k: r[k] for k in ("rel", "folder", "gesture", "file_id", "half")} | dict(rows=len(r["y"])) for r in out]
    np.savez(work / "eval.npz", X=np.concatenate([r["X"] for r in out]), y=np.concatenate([r["y"] for r in out]),
             t=np.concatenate([r["t"] for r in out]), ptr=np.concatenate([r["ptr"] for r in out]),
             fid=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(out)]))
    (work / "eval_meta.json").write_text(json.dumps(dict(names=names, files=meta), indent=0))
    log(f"prepare: {len(out)} recordings, {sum(m['rows'] for m in meta):,} rows -> {work}/eval.npz")


# ================================================================================================ train
def training_rows(data, names, roadmap=ROOT / "DATA" / "fold_roadmap_files.json"):
    rec = json.loads(Path(roadmap).read_text())["files"]
    fold = {Path(f["destinations"][0]["relative_csv_path"]).name: f["fold_id"] for f in rec}
    Xs, ys = [], []
    for p in sorted(Path(data).glob("*/*.csv")):
        if p.parent.name.startswith("_") or fold.get(p.name, 0) == 0:
            continue
        d = pd.read_csv(p, low_memory=False)
        keep = d["state"].to_numpy() >= 0
        Xs.append(d.loc[keep, names].to_numpy(np.float32))
        ys.append(((d.loc[keep, "state"].to_numpy() > 0) & (d.loc[keep, "class_id"].to_numpy() == 1)).astype(np.int8))
    return np.concatenate(Xs), np.concatenate(ys)


def configs(n, seed=20261129):
    rng = np.random.default_rng(seed)
    pick = lambda v: v[int(rng.integers(len(v)))]
    out = []
    for i in range(n):
        common = dict(n_estimators=pick([30, 60, 120, 250, 400]), learning_rate=pick([0.03, 0.06, 0.1, 0.2, 0.3]),
                      subsample=pick([0.6, 0.8, 1.0]), colsample_bytree=pick([0.5, 0.8, 1.0]),
                      reg_lambda=pick([0.0, 1.0, 10.0]), scale_pos_weight=pick([1.0, 3.0, 10.0]))
        if i % 2 == 0:
            out.append(dict(kind="xgb", max_depth=pick([2, 3, 4, 5, 6, 8]), min_child_weight=pick([1, 5, 20, 50]),
                            **common))
        else:
            out.append(dict(kind="lgbm", num_leaves=pick([4, 8, 16, 31, 63]), min_child_samples=pick([10, 50, 200]),
                            **common))
    return out


def train(train_folder, data, work, n):
    import joblib
    import lightgbm as lgb
    import xgboost as xgb
    names = json.loads((work / "eval_meta.json").read_text())["names"]
    X, y = training_rows(data, names)
    log(f"train: {len(y):,} rows ({int(y.sum()):,} tap rows) from the training folds; {n} models")
    (work / "models").mkdir(exist_ok=True)
    for i, c in enumerate(configs(n)):
        path = work / "models" / f"pop{i:02d}_{c['kind']}.joblib"
        if path.exists():
            continue
        t0 = time.time()
        p = {k: v for k, v in c.items() if k != "kind"}
        if c["kind"] == "xgb":
            m = xgb.XGBClassifier(tree_method="hist", n_jobs=2, random_state=i, eval_metric="logloss", **p)
        else:
            p["subsample_freq"] = 1 if p["subsample"] < 1 else 0
            m = lgb.LGBMClassifier(n_jobs=2, random_state=i, verbose=-1, **p)
        m.fit(X, y)
        joblib.dump(dict(model=m, indices=list(range(len(names))), preprocessor=None, config=c), path)
        log(f"  {path.name} {time.time() - t0:.0f} s {c}")


# ================================================================================================ evaluate
def row_metrics(p, y, guard_ok, move, kind_w):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    for tag, sel in (("", np.ones(len(y), bool)), ("_guard", guard_ok)):
        yy, pp, cc = y[sel], p[sel], pc[sel]
        hit = pp >= 0.85
        tp, fp, fn = int((hit & (yy == 1)).sum()), int((hit & (yy == 0)).sum()), int((~hit & (yy == 1)).sum())
        out["f1_085" + tag] = 2 * tp / max(2 * tp + fp + fn, 1)
        out["ap" + tag] = float(average_precision_score(yy, pp))
        out["logloss" + tag] = float(-np.mean(yy * np.log(cc) + (1 - yy) * np.log(1 - cc)))
        neg = np.sort(pp[yy == 0])
        for fpr in (0.005, 0.001):
            thr = neg[int(np.floor((1 - fpr) * (len(neg) - 1)))] if len(neg) else 1.0
            out[f"recall_fpr{fpr:g}" + tag] = float((pp[yy == 1] > thr).mean())
        if tag == "":
            out["roc_auc"] = float(roc_auc_score(yy, pp))
            out["pauc_fpr0.01"] = float(roc_auc_score(yy, pp, max_fpr=0.01))
            out["brier"] = float(np.mean((pp - yy) ** 2))
            order = np.argsort(-pp); tps = np.cumsum(yy[order]); fps = np.cumsum(1 - yy[order])
            f1 = 2 * tps / np.maximum(tps + fps + (yy == 1).sum(), 1)
            out["f1_best"] = float(f1.max())
    # false rows in the no-tap recordings at 0.85, mean over the movement kinds (fist / finger twice), like U
    rates = [(w, float((p[m] >= 0.85).mean())) for m, w in zip(move, kind_w) if m.any()]
    out["move_fpr_085"] = sum(w * r for w, r in rates) / max(sum(w for w, _ in rates), 1e-9)
    return out


def event_metrics(p, files, t, ptr, idx_of):
    import backtest_tap_f1 as BT
    q = BT.levels(p)
    tot = {}
    wide = tuple(range(2, 20))                 # FIRE 0.10 .. 0.95: how good the model is, whatever its score scale
    for i, f in enumerate(files):
        s = idx_of[i]
        part = BT.replay(f["folder"], f["rel"], t[s], ptr[s], q[s], wide)
        for fire, c in part.items():
            d = tot.setdefault(fire, {})
            for k, v in c.items():
                d[k] = d.get(k, 0) + v
    allc = {fire: BT.summarize(tot.get(fire, {})) for fire in wide}
    curve = {fire: allc[fire] for fire in BT.FIRES}
    best = max(curve, key=lambda f: (curve[f]["U"], f))
    wbest = max(allc, key=lambda f: (allc[f]["U"], f))
    ok = [f for f in BT.FIRES if curve[f]["false_weighted_pm"] <= BUDGET_PM]
    return dict(U_best=curve[best]["U"], U_085=curve[17]["U"], fire_best=best / 20, U_wide=allc[wbest]["U"],
                fire_wide=wbest / 20,
                taps_at_budget=100 * curve[min(ok)]["taps"] if ok else 0.0,
                taps_best=100 * curve[best]["taps"], false_best=curve[best]["false_weighted_pm"],
                fist_best=curve[best]["false_fist_pm"], finger_best=curve[best]["false_finger_pm"])


def evaluate(train_folder, work):
    import joblib
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    meta = json.loads((work / "eval_meta.json").read_text())
    z = np.load(work / "eval.npz")
    X, y, t, ptr, file = z["X"], z["y"], z["t"], z["ptr"], z["fid"]
    files = meta["files"]
    starts = np.r_[0, np.cumsum([f["rows"] for f in files])]
    idx_of = [slice(starts[i], starts[i + 1]) for i in range(len(files))]
    half = np.array([files[i]["half"] for i in file])
    # guard band: negatives within GUARD_MS of a labelled tap top in TAP / SWIPE recordings count neither way
    guard_ok = np.ones(len(y), bool)
    for i, f in enumerate(files):
        if f["folder"] in ("TAP", "SWIPE"):
            s = idx_of[i]; tt, yy = t[s], y[s]
            pos = tt[yy == 1]
            if len(pos):
                j = np.searchsorted(pos, tt)
                before = np.where(j < len(pos), pos[np.minimum(j, len(pos) - 1)] - tt, 1e9)
                after = np.where(j > 0, tt - pos[np.maximum(j - 1, 0)], 1e9)
                g = (yy == 0) & ((before <= -GUARD_MS[0]) | (after <= GUARD_MS[1]))
                guard_ok[s] = ~g
    kinds = {}
    for i, f in enumerate(files):
        k = EV.rec_kind(f["folder"], f["rel"])
        if k in EV.NEG_KINDS:
            kinds.setdefault(k, []).append(i)
    models = [(m["tag"], m["container"], m["info"].get("model_type")) for m in BT.load_models(train_folder)]
    models += [(p.stem, joblib.load(p), "population") for p in sorted((work / "models").glob("*.joblib"))]
    rows = []
    for tag, cont, mtype in models:
        t0 = time.time()
        p = EV._predict(cont, X)
        for h in "AB":
            sel = (half == h) & (y >= 0)
            hf = [i for i, f in enumerate(files) if f["half"] == h]
            move, kw = [], []
            for k, ids in kinds.items():
                m = np.zeros(len(y), bool)
                for i in ids:
                    if files[i]["half"] == h:
                        m[idx_of[i]] = True
                move.append(m & (y >= 0)); kw.append(BT.KIND_WEIGHT[k])
            r = dict(model=tag, type=mtype, half=h)
            r.update(row_metrics(p[sel], y[sel].astype(np.int8), guard_ok[sel], [mm[sel] for mm in move], kw))
            r.update(event_metrics(p, [files[i] for i in hf], t, ptr, [idx_of[i] for i in hf]))
            rows.append(r)
        log(f"  {tag[:44]:44s} U_best A {rows[-2]['U_best']:.1f} B {rows[-1]['U_best']:.1f}  "
            f"f1_085 {rows[-2]['f1_085']:.3f}  ap {rows[-2]['ap']:.3f}  {time.time() - t0:.0f} s")
    pd.DataFrame(rows).to_csv(work / "metrics.csv", index=False)
    log(f"evaluate: {len(models)} models -> {work}/metrics.csv")


# ================================================================================================ report
LOWER_BETTER = {"logloss", "logloss_guard", "brier", "move_fpr_085"}
METRICS = [("f1_085", "F1 at 0.85 (the trainer's objective today)"), ("f1_best", "F1 at its best threshold"),
           ("roc_auc", "ROC AUC"), ("pauc_fpr0.01", "ROC AUC up to 1% false rows (partial, standardized)"),
           ("ap", "PR AUC (average precision)"), ("logloss", "log loss"), ("brier", "Brier score"),
           ("recall_fpr0.005", "recall at 0.5% false rows"), ("recall_fpr0.001", "recall at 0.1% false rows"),
           ("move_fpr_085", "false rows of the no-tap recordings at 0.85 (fist / finger twice)"),
           ("f1_085_guard", "F1 at 0.85, tap edges ignored"), ("ap_guard", "PR AUC, tap edges ignored"),
           ("logloss_guard", "log loss, tap edges ignored"),
           ("recall_fpr0.001_guard", "recall at 0.1% false rows, tap edges ignored"),
           ("U_085", "event U at FIRE 0.85 (the back test's score, one threshold)"),
           ("U_best", "event U at the best FIRE (the back test's score)"),
           ("U_wide", "event U at the best FIRE of 0.10..0.95 (the score scale does not matter)"),
           ("taps_at_budget", "event: taps at 1 false tap per minute (strict)")]
OUTCOMES = ("U_best", "taps_at_budget", "U_wide")


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def report(train_folder, work, out):
    df = pd.read_csv(work / "metrics.csv")
    A, B = df[df.half == "A"].set_index("model"), df[df.half == "B"].set_index("model")
    B = B.loc[A.index]
    res = []
    for m, label in METRICS:
        sgn = -1.0 if m in LOWER_BETTER else 1.0
        r = dict(metric=m, label=label)
        for outcome in OUTCOMES:
            rho = np.mean([spearman(sgn * A[m], B[outcome]), spearman(sgn * B[m], A[outcome])])
            reg = np.mean([B[outcome].max() - B[outcome][(sgn * A[m]).idxmax()],
                           A[outcome].max() - A[outcome][(sgn * B[m]).idxmax()]])
            top5 = np.mean([B[outcome][(sgn * A[m]).nlargest(5).index].mean(),
                            A[outcome][(sgn * B[m]).nlargest(5).index].mean()])
            r[f"rho_{outcome}"], r[f"regret_{outcome}"], r[f"top5_{outcome}"] = rho, reg, top5
        res.append(r)
    R = pd.DataFrame(res)
    R.to_csv(work / "metric_ranking.csv", index=False)
    n = len(A)
    ceiling = np.mean([B["U_best"].max(), A["U_best"].max()])
    print(R.round(3).to_string())
    (work / "report_inputs.json").write_text(json.dumps(dict(models=n, ceiling_U=ceiling,
                                                             files=len(json.loads((work / "eval_meta.json").read_text())["files"])), indent=1))
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "train", "evaluate", "report"])
    ap.add_argument("train_folder")
    ap.add_argument("--data", default=None)
    ap.add_argument("--work", default="/tmp/work/metric_study")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "research" / "gesture" / "TAP_METRICS.md"))
    a = ap.parse_args(argv)
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    if a.step == "prepare":
        prepare(a.train_folder, work)
    elif a.step == "train":
        train(a.train_folder, a.data, work, a.n)
    elif a.step == "evaluate":
        evaluate(a.train_folder, work)
    else:
        report(a.train_folder, work, a.out)


if __name__ == "__main__":
    main()
