#!/usr/bin/env python3
"""Lower sample weight for the not-a-tap rows of TAP / SWIPE recordings (class_id 1, label 0): what it does on the
device. A controlled experiment.

The trainer's own XGBoost candidates (their exact settings and inputs, several Optuna seeds) are retrained on the
same training rows. The only change is the weight of those rows:
  w1       1 (today)
  w0.5     0.5
  w0.25    0.25
  w0.1     0.1
  edge0.5  0.5, but only for the rows from 200 ms before to 300 ms after a labelled tap top (the rise, the tail);
           the rows between taps keep 1
Every model then goes through the firmware tap rule on the held-out fold (every recording from raw, two
gesture-balanced halves). FIRE is chosen on one half under a false-tap budget and measured on the other, both ways,
so the numbers are not flattered by the choice. Each weight is compared with w1 model by model (paired).

    python research/gesture/tap_negweight_study.py prepare  TRAIN_FOLDER [--work W]
    python research/gesture/tap_negweight_study.py train    --data DATA_TAP_F1 TRAIN_FOLDER [TRAIN_FOLDER ...]
    python research/gesture/tap_negweight_study.py evaluate
    python research/gesture/tap_negweight_study.py report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture")]

WEIGHTS = {"w1": None, "w0.5": 0.5, "w0.25": 0.25, "w0.1": 0.1, "edge0.5": "edge"}
EDGE_MS = (-200.0, 300.0)
BUDGETS = (0.5, 1.0, 2.0)
FIRES = tuple(range(5, 20))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def training_rows(data, names, roadmap=ROOT / "DATA" / "fold_roadmap_files.json"):
    """the training folds' rows of DATA_TAP_F1 (state >= 0): X, target, class_id, time (ms), recording index"""
    rec = json.loads(Path(roadmap).read_text())["files"]
    fold = {Path(f["destinations"][0]["relative_csv_path"]).name: f["fold_id"] for f in rec}
    X, y, cid, t, fi = [], [], [], [], []
    for i, p in enumerate(sorted(Path(data).glob("*/*.csv"))):
        if p.parent.name.startswith("_") or fold.get(p.name, 0) == 0:
            continue
        d = pd.read_csv(p, low_memory=False)
        k = d["state"].to_numpy() >= 0
        X.append(d.loc[k, names].to_numpy(np.float32))
        c = d.loc[k, "class_id"].to_numpy()
        y.append(((d.loc[k, "state"].to_numpy() > 0) & (c == 1)).astype(np.int8))
        cid.append(c); t.append(d.loc[k, "timestamp"].to_numpy(np.float64)); fi.append(np.full(int(k.sum()), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(cid), np.concatenate(t), np.concatenate(fi)


def _train_one(job):
    rec, names = job
    import build_tap_f1_dataset as BUILD
    import tap_f1_features as F
    src = BUILD._source(rec["rel"])
    df = pd.read_csv(src, low_memory=False)
    y, _ = BUILD.labels(df, rec["folder"], src.name, "legacy", src)
    y = np.asarray(y, np.int8)
    if int((y >= 0).sum()) < BUILD.MIN_ROWS:
        return None
    B, cols = BUILD.base_fields(df, rec["rel"], True, aug=True)          # the training augmentation, as make train
    X = F.FeatureMaker(cols, names)(B).astype(np.float32)
    keep = y >= 0
    if rec["folder"] in ("TAP", "SWIPE"):                                  # TAP / SWIPE: every 2nd row, as make train
        keep &= (np.arange(len(y)) % 2) == 0
    cid = df["class_id"].to_numpy() if "class_id" in df else np.full(len(df), rec["class_id"])
    return dict(X=X[keep], y=((y > 0) & (cid == 1)).astype(np.int8)[keep], cid=cid[keep],
                t=df["Timestamp"].to_numpy(np.float64)[keep])


def prepare_train(work, share):
    """the training folds (1-4) from raw with make train's mix: every recording (or a share of each folder),
    labels, augmentation, every 2nd TAP / SWIPE row"""
    from concurrent.futures import ProcessPoolExecutor
    import tap_metric_study as S
    names = json.loads((work / "eval_meta.json").read_text())["names"]
    files = [f for k in (1, 2, 3, 4) for f in S.fold_files(k)]
    rng = np.random.default_rng(0)
    files = [f for f in files if rng.random() < share]
    log(f"prepare_train: {len(files)} training recordings (share {share:g})")
    out = []
    with ProcessPoolExecutor(2) as ex:
        for i, r in enumerate(ex.map(_train_one, [(f, names) for f in files], chunksize=8), 1):
            if r is not None:
                out.append(r)
            if i % 300 == 0:
                log(f"  {i}/{len(files)}")
    np.savez(work / "train.npz", X=np.concatenate([r["X"] for r in out]), y=np.concatenate([r["y"] for r in out]),
             cid=np.concatenate([r["cid"] for r in out]), t=np.concatenate([r["t"] for r in out]),
             fi=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(out)]))
    log(f"prepare_train: {len(out)} recordings -> {work}/train.npz")


def sample_weight(kind, y, cid, t, fi):
    w = np.ones(len(y), np.float32)
    neg = (cid == 1) & (y == 0)                      # not-a-tap rows of TAP / SWIPE recordings
    if kind is None:
        return w
    if kind != "edge":
        w[neg] = kind
        return w
    for f in np.unique(fi[neg]):                     # only the rise and the tail of each labelled tap
        s = np.flatnonzero(fi == f)
        pos = t[s][y[s] == 1]
        if not len(pos):
            continue
        j = np.searchsorted(pos, t[s])
        before = np.where(j < len(pos), pos[np.minimum(j, len(pos) - 1)] - t[s], 1e9)
        after = np.where(j > 0, t[s] - pos[np.maximum(j - 1, 0)], 1e9)
        edge = neg[s] & ((before <= -EDGE_MS[0]) | (after <= EDGE_MS[1]))
        w[s[edge]] = 0.5
    return w


def train(data, folders, work, variants=tuple(WEIGHTS), max_configs=99, spw_scale=1.0):
    import joblib
    from sklearn.base import clone
    import backtest_tap_f1 as BT
    names = json.loads((work / "eval_meta.json").read_text())["names"]
    if (work / "train.npz").exists():                  # make train's mix (prepare_train)
        z = np.load(work / "train.npz")
        X, y, cid, t, fi = z["X"], z["y"], z["cid"], z["t"], z["fi"]
    else:                                              # the reduced DATA_TAP_F1 as it is
        X, y, cid, t, fi = training_rows(data, names)
    neg = (cid == 1) & (y == 0)
    log(f"train: {len(y):,} rows, {int(y.sum()):,} tap rows, {int(neg.sum()):,} not-a-tap rows of TAP / SWIPE "
        f"recordings ({100 * neg.mean():.0f}%), {int((cid != 1).sum()):,} rows of no-tap recordings")
    (work / "models").mkdir(exist_ok=True)
    configs = []
    for folder in folders:
        for m in BT.load_models(Path(folder)):
            if m["info"].get("model_type") == "XGBoost" and m["header"]:
                configs.append((f"{Path(folder).parent.name}:{m['tag'].split('_')[2]}_{m['tag'].split('_')[3]}",
                                m["container"]))
    for name, kind in WEIGHTS.items():
        w = sample_weight(kind, y, cid, t, fi)
        log(f"  {name}: mean weight of the not-a-tap rows of TAP / SWIPE {w[neg].mean():.3f}")
    for ci, (cname, cont) in enumerate(configs[:max_configs]):
        idx = list(cont["indices"])
        for name, kind in ((n, WEIGHTS[n]) for n in variants):
            path = work / "models" / f"c{ci:02d}_{name}.joblib"
            if path.exists():
                continue
            t0 = time.time()
            est = clone(cont["model"])
            est.set_params(n_jobs=2)
            if spw_scale != 1.0:          # another tap-row share than the trainer tuned for: the same class balance
                est.set_params(scale_pos_weight=float(est.get_params()["scale_pos_weight"]) * spw_scale)
            est.fit(X[:, idx], y, sample_weight=sample_weight(kind, y, cid, t, fi))
            joblib.dump(dict(model=est, indices=idx, preprocessor=None, config=cname, weight=name), path)
            log(f"  {path.name} ({cname}) {time.time() - t0:.0f} s")


def evaluate(work):
    import joblib
    from tap_objective_estimate import curves
    models = []
    for p in sorted((work / "models").glob("*.joblib")):
        c = joblib.load(p)
        models.append(dict(tag=p.stem, container=c, config=c["config"], weight=c["weight"], bytes=None,
                           info={"model_type": "XGBoost"}, header=True))
    log(f"evaluate: {len(models)} models")
    cv = curves(models, work, FIRES)
    out = {m["tag"]: dict(config=m["config"], weight=m["weight"], curves=cv[i]) for i, m in enumerate(models)}
    (work / "curves.json").write_text(json.dumps(out, default=float))
    log(f"evaluate: -> {work}/curves.json")


def outcome(curves, budget, se_rule=1.0):
    """FIRE chosen under the budget on one half, measured on the other, both ways (the mean)"""
    import backtest_tap_f1 as BT
    res = []
    for sel, ev in (("A", "B"), ("B", "A")):
        c = {int(f): v for f, v in curves[sel].items()}
        if budget is None:                      # today's rule: the best U, FIRE 0.60..0.95, one-SE
            fire, _ = BT.pick_fire({f: v for f, v in c.items() if f >= 12}, se_rule)
        else:
            fire, _ = BT.pick_fire_budget(c, se_rule, budget)
        n = curves[ev][str(fire)] if str(fire) in curves[ev] else curves[ev][fire]
        res.append(dict(fire=fire / 20, taps=100 * n["taps"], soft=100 * n["soft"], fast240=100 * n["fast240"],
                        doubles=100 * n["double_pairs"], extra_after_single=100 * n["single_as_double"],
                        false_w=n["false_weighted_pm"], false_all=n["false_pm"], fist=n["false_fist_pm"],
                        finger=n["false_finger_pm"], wrist=n["false_wrist_pm"], arm=n["false_arm_pm"],
                        band=n["false_band_pm"], in_tap_recordings=n.get("extra_taprec_pm", np.nan)))
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}


KEYS = ("taps", "soft", "fast240", "double_pairs", "single_as_double", "false_weighted_pm", "false_pm",
        "false_fist_pm", "false_finger_pm", "false_wrist_pm", "false_arm_pm", "false_band_pm", "extra_taprec_pm")


def at_false(curves, budget):
    """every outcome where the weighted false-tap rate crosses the budget (linear in between two FIREs; both
    halves averaged): the trade-off curve read at one point, no choice involved. None: the model cannot get there"""
    c = {int(f): {k: float(np.mean([curves[h][f][k] for h in "AB"])) for k in KEYS} for f in curves["A"]}
    fires = sorted(c)
    fal = [c[f]["false_weighted_pm"] for f in fires]
    if fal[-1] > budget:
        return None
    if fal[0] <= budget:
        return dict(c[fires[0]], fire=fires[0] / 20)
    for a, b in zip(fires, fires[1:]):
        if c[a]["false_weighted_pm"] > budget >= c[b]["false_weighted_pm"]:
            w = (c[a]["false_weighted_pm"] - budget) / max(c[a]["false_weighted_pm"] - c[b]["false_weighted_pm"], 1e-12)
            return {k: (1 - w) * c[a][k] + w * c[b][k] for k in KEYS} | dict(fire=((1 - w) * a + w * b) / 20)
    return None


def report_curves(work):
    """paired by model settings: each weight against w1 at the same weighted false-tap rate"""
    cv = json.loads((work / "curves.json").read_text())
    rows = []
    for tag, v in cv.items():
        for b in BUDGETS:
            r = at_false(v["curves"], b)
            rows.append(dict(model=tag, config=v["config"], weight=v["weight"], budget=b, reached=r is not None,
                             **({k: r[k] for k in KEYS + ("fire",)} if r else {})))
    df = pd.DataFrame(rows)
    df.to_csv(work / "at_false.csv", index=False)
    out = []
    for (w, b), g in df.groupby(["weight", "budget"]):
        base = df[(df.weight == "w1") & (df.budget == b)].set_index("config")
        g = g.set_index("config")
        both = [c for c in g.index if g.loc[c, "reached"] and base.loc[c, "reached"]]
        d = g.loc[both, list(KEYS)] - base.loc[both, list(KEYS)]
        out.append(dict(weight=w, budget=b, reached=f"{int(g.reached.sum())}/{len(g)}", paired=len(both),
                        taps=g.loc[both, "taps"].mean() * 100, d_taps=100 * d["taps"].mean(),
                        d_taps_sd=100 * d["taps"].std(), better=int((d["taps"] > 0.005).sum()),
                        worse=int((d["taps"] < -0.005).sum()), d_soft=100 * d["soft"].mean(),
                        d_fast240=100 * d["fast240"].mean(), d_doubles=100 * d["double_pairs"].mean(),
                        d_extra_after_single=100 * d["single_as_double"].mean(),
                        d_in_tap_recordings_pm=d["extra_taprec_pm"].mean(), d_fist=d["false_fist_pm"].mean(),
                        d_finger=d["false_finger_pm"].mean(), d_wrist=d["false_wrist_pm"].mean(),
                        fire=g.loc[both, "fire"].mean()))
    R = pd.DataFrame(out)
    pd.set_option("display.width", 260)
    print(R.round(2).to_string())
    R.to_csv(work / "summary_at_false.csv", index=False)
    return R


def report(work):
    cv = json.loads((work / "curves.json").read_text())
    rows = []
    for tag, v in cv.items():
        for b in (None,) + BUDGETS:
            r = dict(model=tag, config=v["config"], weight=v["weight"], rule="U (today)" if b is None else f"{b:g}/min")
            r.update(outcome(v["curves"], b))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(work / "outcomes.csv", index=False)
    base = df[df.weight == "w1"].set_index(["config", "rule"])
    out = []
    for (w, rule), g in df.groupby(["weight", "rule"]):
        g = g.set_index(["config", "rule"])
        d = g.drop(columns=["model", "weight"]).sub(base.drop(columns=["model", "weight"]).loc[g.index])
        out.append(dict(weight=w, rule=rule, n=len(g), **{k: g[k].mean() for k in ("taps", "false_w", "fist", "finger",
                                                                                   "wrist", "extra_after_single",
                                                                                   "doubles", "fast240", "fire")},
                        d_taps=d["taps"].mean(), d_taps_sd=d["taps"].std(), better=int((d["taps"] > 0.5).sum()),
                        worse=int((d["taps"] < -0.5).sum()), d_false_w=d["false_w"].mean(), d_fist=d["fist"].mean(),
                        d_finger=d["finger"].mean(), d_extra=d["extra_after_single"].mean()))
    R = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string())
    R.to_csv(work / "summary.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "prepare_train", "train", "evaluate", "report"])
    ap.add_argument("--share", type=float, default=0.5, help="prepare_train: share of the training recordings")
    ap.add_argument("--weights", default=",".join(WEIGHTS), help="train: the weight variants")
    ap.add_argument("--max-configs", type=int, default=99)
    ap.add_argument("--spw-scale", type=float, default=1.0,
                    help="train: multiply each setting's scale_pos_weight (the trainer's tap-row share / this one)")
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--data", default=None)
    ap.add_argument("--work", default="/tmp/work/negweight")
    a = ap.parse_args(argv)
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    if a.step == "prepare":
        import tap_metric_study as S
        S.prepare(a.folders[0], work)
    elif a.step == "prepare_train":
        prepare_train(work, a.share)
    elif a.step == "train":
        train(a.data, a.folders, work, a.weights.split(","), a.max_configs, a.spw_scale)
    elif a.step == "evaluate":
        evaluate(work)
    else:
        report_curves(work)
        report(work)


if __name__ == "__main__":
    main()
