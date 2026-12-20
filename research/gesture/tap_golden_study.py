#!/usr/bin/env python3
"""The final recipe study (research/gesture/TAP_GOLDEN_RECIPE.md): labels, training weights and the tap rule,
each judged on held-out recordings by the back test (pointer presses are the truth, so a label choice cannot
grade itself).

    python research/gesture/tap_golden_study.py rows   --labels L          # training rows of folds 1-4 (share 0.5)
    python research/gesture/tap_golden_study.py train  --labels L --weights W [--spw-scale 0.2256]
    python research/gesture/tap_golden_study.py eval   --labels L --weights W [--spw-scale 0.2256] [--confirm 13]
    python research/gesture/tap_golden_study.py report [--base legacy:w1]
    python research/gesture/tap_golden_study.py figure                          # figures/tap_golden_recipe.png
    python research/gesture/tap_golden_study.py cache  --test-fold 1 --nw DIR  # another held-out fold (a cross-check;
                                                    # then rows / train / eval with the same --test-fold and --nw DIR)

Shared with research/gesture/tap_negweight_study.py (NW, --nw): the held-out fold-0 rows (eval.npz: every
recording from raw, the inputs of the reduced-set selection) and the 8 trainer XGBoost settings (models/*_w1:
their estimators are cloned and refit here). Training rows: the same half of the training recordings as NW's
prepare_train (rng 0), make train's mix (augmentation, every 2nd TAP / SWIPE row), labels by variant:

  legacy        make train's labels before 2026-11-30 (claude_labeling/tap_signal.py, preset legacy)
  pressunk      + every pointer press the labeller does not teach as a tap is left out (-1, press -100..+150 ms)
                instead of "not a tap": weak presses (a jolt that fails the contact gate) and presses with no jolt
  presstap      + weak presses taught as taps (the top of their jolt), presses with no jolt left out
  pressunk_sig  pressunk + jolts outside any press that carry the tap signature (contact gate + EMG ch1 >= 2 dB)
                left out (-100..+150 ms) instead of "not a tap"
  presstap_sig  presstap + the same
  ..._wide      the taught block longer: while the contact axis stays within 0.8 decades of the peak (not 0.4), up
                to 80 ms after it (not 50)
  ..._edgeunk   the rows just around each taught block (30 ms before it, 60 ms after it) left out, not "not a tap"
  ..._edgeunk2  the same, 60 ms before / 120 ms after; ..._edgeunk3: 100 ms before / 200 ms after.
                presstap_sig_edgeunk2 = tap_signal.py's preset golden, make train's labels since 2026-11-30
  ..._rescue    a recording's agreement counts its weak presses too (they are taught as taps), so the recordings
                left out whole for too few crisp contacts (46, mostly slow pinches and swipes) are labelled

Weights: w1 (none); edge (the not-a-tap rows of TAP / SWIPE 200 ms before .. 300 ms after a tap x0.5);
handfist (tap on hand and fist rows x3; handfist2 / handfist5: x2 / x5); handfist_edge (both: make train's
defaults of 2026-11-29); handfist_finger2 (handfist + the other finger recordings x2); handfist_rel3 (handfist +
the not-a-tap rows at a press's release, pointer up -40..+120 ms, x3). --spw-scale: the settings' class weight
(scale_pos_weight) x this; 0.2256 is the class balance of make train's mix (TAP_NEG_WEIGHT.md), 1 the weight as the
trainer tuned it (the models' folder and curves.csv get "@<scale>").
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
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture"), str(ROOT / "claude_labeling")]
LABELS = ("legacy", "pressunk", "presstap", "pressunk_sig", "presstap_sig", "presstap_sig_wide", "presstap_sig_edgeunk",
          "presstap_sig_edgeunk2", "presstap_sig_wide_edgeunk", "presstap_sig_edgeunk_rescue", "presstap_sig_edgeunk3",
          "presstap_sig_edgeunk2_rescue", "presstap_sig_edgeunk3_rescue")
WEIGHTS = ("w1", "edge", "handfist", "handfist_edge", "handfist2", "handfist5", "handfist_finger2", "handfist_rel3")
SIG_EMG_DB = 2.0
UNK_MS = (100.0, 150.0)                     # left out: from this long before a press / jolt to this long after
FIRES = tuple(range(8, 21))                 # 0.40 .. 1.00 (Q20 20: p >= 0.975)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================ labels
def _tier_rescue(q, folder):
    return _TIER(dict(q, agreement=(q.get("n_contact", 0) + q.get("n_weak", 0)) / max(1, q.get("presses", 0))), folder)


_TIER = None
def variant_labels(df, folder, name, variant):
    """(y: 1 / 0 / -1 per row, quality dict) of one recording under a label variant"""
    import tap_signal as TS
    global _TIER
    if _TIER is None:
        _TIER = TS.tier
    TS.TOP_DROP, TS.TOP_AFTER_MS = (0.8, 80.0) if "_wide" in variant else (0.4, 50.0)
    TS.tier = _tier_rescue if "_rescue" in variant else _TIER
    s = TS.signals(df)
    if variant == "legacy":
        y, _, q = TS.label(s, folder, name, "legacy")
        return y, q
    weak = "tap" if variant.startswith("presstap") else "unknown"
    y, J, q = TS.label(s, folder, name, dict(TS.PRESETS["legacy"], weak=weak))
    if folder not in TS.POS_FOLDERS or q.get("tier") == "broken":
        return y, q
    t = s["t"]
    unk = np.zeros(len(y), bool)
    down, up, starts_down = TS.presses(t, s["ptr"])                     # the labeller's presses (bounces merged)
    if len(down) > 1:
        keep = np.r_[True, (down[1:] - up[:-1]) >= TS.BOUNCE_MS]; gi = np.cumsum(keep) - 1
        down = down[keep]; up = np.array([up[gi == i].max() for i in range(gi.max() + 1)])
    has = set(J.press[J.role.isin(["contact", "weak"])].astype(int))
    for i in range(len(down)):
        if i not in has and not (i == 0 and starts_down):                 # a press with no jolt at all
            unk[TS.window(t, down[i] - UNK_MS[0], up[i] + UNK_MS[1])] = True
    if "_sig" in variant:
        sig = J[(J.role == "other") & J.crisp.astype(bool) & (J.m1 >= SIG_EMG_DB)]
        for tj in sig.t.to_numpy(float):
            unk[TS.window(t, tj - UNK_MS[0], tj + UNK_MS[1])] = True
        q["sig_left_out"] = int(len(sig))
    if "_edgeunk" in variant:
        before, after = (60.0, 120.0) if "_edgeunk2" in variant else (100.0, 200.0) if "_edgeunk3" in variant else (30.0, 60.0)
        e = np.diff(np.r_[0, (y == 1).astype(np.int8), 0]); a, b = np.flatnonzero(e == 1), np.flatnonzero(e == -1) - 1
        for i0, i1 in zip(a, b):
            unk[TS.window(t, t[i0] - before, t[i0] - 1e-6)] = True
            unk[TS.window(t, t[i1] + 1e-6, t[i1] + after)] = True
    y = y.copy()
    y[unk & (y == 0)] = -1
    return y, q


def _rows_one(job):
    rec, names, variant = job
    import build_tap_f1_dataset as BUILD
    import tap_f1_features as F
    src = BUILD._source(rec["rel"])
    df = pd.read_csv(src, low_memory=False)
    y, q = variant_labels(df, rec["folder"], src.name, variant)
    y = np.asarray(y, np.int8)
    if int((y >= 0).sum()) < BUILD.MIN_ROWS:
        return None
    B, cols = BUILD.base_fields(df, rec["rel"], True, aug=True)          # the training augmentation, as make train
    X = F.FeatureMaker(cols, names)(B).astype(np.float32)
    keep = y >= 0
    if rec["folder"] in ("TAP", "SWIPE"):                                  # every 2nd TAP / SWIPE row, as make train
        keep &= (np.arange(len(y)) % 2) == 0
    cid = df["class_id"].to_numpy() if "class_id" in df else np.full(len(df), rec["class_id"])
    release = np.zeros(len(y), bool)                                       # not-a-tap rows at a press's release
    if rec["folder"] in ("TAP", "SWIPE"):
        import tap_signal as TS
        s = TS.signals(df); t = s["t"]
        down, up, _ = TS.presses(t, s["ptr"])
        if len(down) > 1:
            k = np.r_[True, (down[1:] - up[:-1]) >= TS.BOUNCE_MS]; gi = np.cumsum(k) - 1
            up = np.array([up[gi == i].max() for i in range(gi.max() + 1)])
        for u in up:
            release[TS.window(t, u + TS.RELEASE_WIN[0], u + TS.RELEASE_WIN[1])] = True
        release &= (y == 0)
    return dict(X=X[keep], y=((y > 0) & (cid == 1)).astype(np.int8)[keep], cid=cid[keep],
                t=df["Timestamp"].to_numpy(np.float64)[keep], rel=rec["rel"], left_out=int((y < 0).sum()),
                taps=int(q.get("taps", 0) or 0), release=release[keep])


def rows(nw, work, variant, test_fold=0):
    import tap_metric_study as S
    names = json.loads((nw / "eval_meta.json").read_text())["names"]
    files = [f for k in (0, 1, 2, 3, 4) if k != test_fold for f in S.fold_files(k)]
    rng = np.random.default_rng(0)
    files = [f for f in files if rng.random() < 0.5]                      # NW prepare_train --share 0.5
    out = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(_rows_one, [(f, names, variant) for f in files], chunksize=8):
            if r is not None:
                out.append(r)
    np.savez(work / f"rows_{variant}.npz", X=np.concatenate([r["X"] for r in out]),
             y=np.concatenate([r["y"] for r in out]), cid=np.concatenate([r["cid"] for r in out]),
             t=np.concatenate([r["t"] for r in out]),
             fi=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(out)]),
             release=np.concatenate([r["release"] for r in out]))
    (work / f"rows_{variant}.json").write_text(json.dumps([r["rel"] for r in out]))
    y = np.concatenate([r["y"] for r in out])
    log(f"rows {variant}: {len(out)} recordings, {len(y):,} rows, {int(y.sum()):,} tap rows, "
        f"{sum(r['left_out'] for r in out):,} rows left out (-1), {sum(r['taps'] for r in out):,} taps")


def cache(nw, test_fold, names_from):
    """eval.npz / eval_meta.json of another held-out fold, the inputs of names_from (tap_metric_study.prepare)"""
    import tap_metric_study as S
    names = json.loads((names_from / "eval_meta.json").read_text())["names"]
    files = S.halves(S.fold_files(test_fold))
    out = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(S._prep_one, [(f, names) for f in files], chunksize=4):
            if r is not None:
                out.append(r)
    nw.mkdir(parents=True, exist_ok=True)
    meta = [{k: r[k] for k in ("rel", "folder", "gesture", "file_id", "half")} | dict(rows=len(r["y"])) for r in out]
    np.savez(nw / "eval.npz", X=np.concatenate([r["X"] for r in out]), y=np.concatenate([r["y"] for r in out]),
             t=np.concatenate([r["t"] for r in out]), ptr=np.concatenate([r["ptr"] for r in out]),
             fid=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(out)]))
    (nw / "eval_meta.json").write_text(json.dumps(dict(names=names, files=meta, fold=test_fold), indent=0))
    if not (nw / "models").exists():
        (nw / "models").symlink_to((names_from / "models").resolve())
    log(f"cache: fold {test_fold}, {len(out)} recordings, {sum(m['rows'] for m in meta):,} rows -> {nw}")


# ================================================================================================ weights / train
def weights_of(kind, y, cid, t, fi, rels, release=None):
    import evaluate_tap_f1 as EV
    import tap_negweight_study as NW
    w = np.ones(len(y), np.float32)
    if "edge" in kind:
        w = NW.sample_weight("edge", y, cid, t, fi).astype(np.float32)
    if "handfist" in kind:
        k = np.array([EV.rec_kind(Path(r).parent.name, r) for r in rels])[fi]
        hf = kind.split("_")[0][len("handfist"):]
        w[np.isin(k, ("hand", "fist"))] = float(hf or 3)
        if "_finger2" in kind:
            w[k == "finger"] = 2.0
    if "_rel3" in kind:                                    # the not-a-tap rows at a press's release (-40..+120 ms)
        w[release] = 3.0
    return w


def _key(wkind, spw_scale):
    return wkind if spw_scale == 1.0 else f"{wkind}@{spw_scale:g}"


def train(nw, work, variant, wkind, spw_scale=1.0):
    """the trainer's settings refit on the variant's rows; spw_scale: their class weight (scale_pos_weight) x this
    (0.2256: the class balance of make train's mix, research/gesture/TAP_NEG_WEIGHT.md; 1: as the trainer tuned it)"""
    import joblib
    from sklearn.base import clone
    z = np.load(work / f"rows_{variant}.npz"); rels = json.loads((work / f"rows_{variant}.json").read_text())
    X, y = z["X"], z["y"]
    w = weights_of(wkind, y, z["cid"], z["t"], z["fi"], rels, z["release"] if "release" in z.files else None)
    out = work / "models" / f"{variant}_{_key(wkind, spw_scale)}"; out.mkdir(parents=True, exist_ok=True)
    for base in sorted((nw / "models").glob("*_w1.joblib")):
        p = out / base.name.replace("_w1", "")
        if p.exists():
            continue
        c = joblib.load(base)
        est = clone(c["model"]); est.set_params(n_jobs=2)
        if spw_scale != 1.0:
            est.set_params(scale_pos_weight=float(est.get_params()["scale_pos_weight"]) * spw_scale)
        est.fit(X[:, c["indices"]], y, sample_weight=None if wkind == "w1" else w)
        joblib.dump(dict(model=est, indices=c["indices"], preprocessor=None, config=c["config"]), p)
    log(f"train {variant}_{_key(wkind, spw_scale)}: {len(list(out.glob('*.joblib')))} models")


# ================================================================================================ eval
KEYS = ("taps", "normal", "soft", "fast240", "slowpinch", "double_pairs", "single_as_double", "false_weighted_pm",
        "false_pm", "false_fist_pm", "false_finger_pm", "false_hand_pm", "false_wrist_pm", "false_arm_pm",
        "false_band_pm", "false_nothing_pm", "extra_taprec_pm", "U", "U_se")


def evaluate(nw, work, variant, wkind, confirm, spw_scale=1.0, q=20):
    """the back test's replay of every model on the held-out rows, FIRE 0.40..1.00. q: the score's steps (20 = the
    device's Q20; 100: what a score in 0.01 steps would do, FIRE 0.60..1.00, dip / 2nd tap at the same
    probabilities) -> curves.csv (q 20) or curves_q<q>.csv"""
    import joblib
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    # 13 ms: 4 runs (11-30); since 2026-12-02 the back test runs the mean-of-runs rule (tap_gestures.py)
    BT.WINDOW_RUNS = 1 if confirm <= 0 else int(np.ceil(confirm / (1000 / 225) - 1e-9)) + 1
    fires = FIRES
    if q != 20:
        BT.levels = lambda p: np.clip(np.floor(np.asarray(p, np.float64) * q + 0.5 + 1e-9), 0, q).astype(np.int16)
        BT.REARM, BT.SECOND_BELOW_FIRE = int(round(10 * q / 20)), int(round(3 * q / 20))
        fires = tuple(range(int(round(0.60 * q)), q + 1))
    meta = json.loads((nw / "eval_meta.json").read_text()); files = meta["files"]
    z = np.load(nw / "eval.npz"); X, t_all, ptr = z["X"], z["t"], z["ptr"]
    st = np.r_[0, np.cumsum([f["rows"] for f in files])]
    rows_ = []
    wkind = _key(wkind, spw_scale)
    for mp in sorted((work / "models" / f"{variant}_{wkind}").glob("*.joblib")):
        q_all = BT.levels(EV._predict(joblib.load(mp), X))
        tot = {}
        for j, f in enumerate(files):
            s = slice(st[j], st[j + 1])
            BT.add(tot, BT.replay(f["folder"], f["rel"], t_all[s], ptr[s], q_all[s], fires))
        for fire in fires:
            m = BT.summarize(tot.get(fire, {}))
            rows_.append(dict(cfg=mp.stem, labels=variant, weights=wkind, confirm=float(confirm), fire=fire / q,
                              **{k: m[k] for k in KEYS}))
    out = work / ("curves.csv" if q == 20 else f"curves_q{q}.csv")
    d = pd.DataFrame(rows_)
    if out.exists():
        old = pd.read_csv(out)
        old = old[~((old["labels"] == variant) & (old["weights"] == wkind) & (old["confirm"] == float(confirm)))]
        d = pd.concat([old, d], ignore_index=True)
    d.to_csv(out, index=False)
    log(f"eval {variant}_{wkind} hold {confirm} ms: {len(rows_)} rows -> {out}")


def classweight(nw, work, variant, wkind, scales=(0.1, 0.2256, 0.5, 1.0), val_folds=(1, 4)):
    """the class weight make train's Optuna objective would pick for these labels: every setting refit with its
    class weight x each scale on the training rows of all but one training fold, F1 at 0.85 (train_tap_f1's
    DEFAULT_THRESHOLD; unweighted, as Optuna) on the rows of that fold -> classweight.csv"""
    import joblib
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    import tap_metric_study as S
    z = np.load(work / f"rows_{variant}.npz"); rels = json.loads((work / f"rows_{variant}.json").read_text())
    X, y = z["X"], z["y"]
    w = weights_of(wkind, y, z["cid"], z["t"], z["fi"], rels, z["release"] if "release" in z.files else None)
    fold_of = {f["rel"]: k for k in (0, 1, 2, 3, 4) for f in S.fold_files(k)}
    fold = np.array([fold_of.get(r, -1) for r in rels])[z["fi"]]
    out = []
    for base in sorted((nw / "models").glob("*_w1.joblib")):
        c = joblib.load(base)
        for v in val_folds:
            tr, va = fold != v, fold == v
            Xtr, Xva = X[tr][:, c["indices"]], X[va][:, c["indices"]]
            for sc in scales:
                est = clone(c["model"]); est.set_params(n_jobs=2)
                est.set_params(scale_pos_weight=float(est.get_params()["scale_pos_weight"]) * sc)
                est.fit(Xtr, y[tr], sample_weight=None if wkind == "w1" else w[tr])
                p = est.predict_proba(Xva)[:, 1]
                out.append(dict(labels=variant, weights=wkind, cfg=base.stem.replace("_w1", ""), val_fold=v, scale=sc,
                                spw=float(est.get_params()["scale_pos_weight"]), f1=f1_score(y[va], p >= 0.85),
                                above=float((p >= 0.85).mean()), taprows=float(y[va].mean())))
        log(f"classweight {variant}_{wkind} {base.stem}: " + ", ".join(
            f"x{r['scale']:g} F1 {r['f1']:.3f}" for r in out[-len(scales):]))
    p_ = work / "classweight.csv"
    d = pd.DataFrame(out)
    if p_.exists():
        old = pd.read_csv(p_)
        d = pd.concat([old[~((old["labels"] == variant) & (old["weights"] == wkind))], d], ignore_index=True)
    d.to_csv(p_, index=False)


# ================================================================================================ report
def _pick(g, fmin=0.60):
    import backtest_tap_f1 as BT
    curve = {int(round(r.fire * 20)): dict(U=r.U, U_se=r.U_se) for r in g.itertuples() if r.fire >= fmin - 1e-9}
    f, _ = BT.pick_fire(curve)
    return g[np.isclose(g.fire, f / 20)].iloc[0]


def _at(g, budget):
    g = g.sort_values("fire"); x = g.false_weighted_pm.to_numpy()
    for i in range(len(g) - 1):
        if x[i] >= budget >= x[i + 1]:
            w = (x[i] - budget) / (x[i] - x[i + 1]) if x[i] != x[i + 1] else 0.0
            return pd.Series({k: (1 - w) * g[k].iloc[i] + w * g[k].iloc[i + 1] for k in KEYS + ("fire",)})
    return None


SHOW = ("U", "taps", "soft", "fast240", "slowpinch", "double_pairs", "false_weighted_pm", "false_hand_pm",
        "false_fist_pm", "false_finger_pm", "false_band_pm", "extra_taprec_pm", "fire")
PCT = {"taps", "normal", "soft", "fast240", "slowpinch", "double_pairs", "single_as_double"}


def report(work, base="legacy:w1", confirm=13.0):
    d = pd.read_csv(work / "curves.csv")
    d = d[d.confirm == float(confirm)]
    bl, bw = base.split(":")
    groups = sorted({(r.labels, r.weights) for r in d.itertuples()},
                    key=lambda x: (LABELS.index(x[0]), WEIGHTS.index(x[1].split("@")[0]), x[1]))
    for title, fn in (("the back test's own FIRE (rule u, 0.60-1.00)", _pick), ("1 false tap / min (weighted)", lambda g: _at(g, 1.0)),
                      ("2 false taps / min (weighted)", lambda g: _at(g, 2.0))):
        res = {}
        for (lab, w), gg in d.groupby(["labels", "weights"]):
            for cfg, g in gg.groupby("cfg"):
                r = fn(g)
                if r is not None:
                    res[(lab, w, cfg)] = r
        print(f"\nAt {title}, hold {confirm:g} ms: mean over the settings (paired difference to {base}; better/worse)")
        for lab, w in groups:
            cfgs = sorted(c for (a, b, c) in res if (a, b) == (lab, w) and (bl, bw, c) in res)
            if not cfgs:
                continue
            cells = []
            for k in SHOW:
                sc = 100 if k in PCT else 1
                v = np.mean([sc * res[(lab, w, c)][k] for c in cfgs])
                if (lab, w) == (bl, bw):
                    cells.append(f"{k.replace('false_', '').replace('_pm', '')} {v:6.2f}")
                else:
                    dd = np.array([sc * (res[(lab, w, c)][k] - res[(bl, bw, c)][k]) for c in cfgs])
                    good = 1 if k in {"U"} | PCT else -1
                    cells.append(f"{k.replace('false_', '').replace('_pm', '')} {v:6.2f} ({dd.mean():+5.2f}"
                                 + (f", {(good * dd > 0).sum()}/{(good * dd < 0).sum()})" if k in ("U", "taps", "false_weighted_pm") else ")"))
            print(f"  {lab + ':' + w:22s} n={len(cfgs)} " + " | ".join(cells))


def _taps_at(g, xs):
    """one setting's taps (%) at each weighted false-tap rate of xs (linear between its FIRE steps; nan outside)"""
    g = g.sort_values("false_weighted_pm"); x = g.false_weighted_pm.to_numpy(); y = 100 * g.taps.to_numpy()
    return np.where((xs >= x.min()) & (xs <= x.max()), np.interp(xs, x, y), np.nan)


def figure(works, out=ROOT / "research" / "gesture" / "figures" / "tap_golden_recipe.png", confirm=13.0):
    """taps against false taps per minute, mean over the 8 settings of every held-out fold (works: one study
    folder per fold; paired: only rates every setting of both recipes reaches), make train before / after, at the
    two class weights"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.concat([pd.read_csv(Path(w) / "curves.csv").assign(cfg=lambda x, i=i: f"{i}:" + x["cfg"])
                   for i, w in enumerate(works)], ignore_index=True)
    d = d[d.confirm == float(confirm)]
    panels = (("class weight as in make train's mix (x0.23)", "@0.2256"), ("class weight as the trainer tuned it (x1)", ""))
    series = (("legacy", "handfist_edge", "before: legacy labels, weights of 11-29", "#257de0"),
              ("presstap_sig_edgeunk2", "handfist", "after: golden labels, hand / fist x3", "#f47230"))
    xs = np.linspace(0.3, 6.0, 115)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (title, sfx) in zip(axes, panels):
        curves = []
        for lab, w, name, col in series:
            g = d[(d["labels"] == lab) & (d["weights"] == w + sfx)]
            curves.append(np.array([_taps_at(gc, xs) for _, gc in g.groupby("cfg")]))
        ok = np.all([~np.isnan(c).any(0) for c in curves], 0)
        j = np.flatnonzero(ok)[-1]
        ends = [c.mean(0)[j] for c in curves]
        gap = 1.8 - abs(ends[1] - ends[0])                                # end labels at least 1.8 points apart
        lab_y = [ends[0] - max(gap, 0) / 2, ends[1] + max(gap, 0) / 2] if ends[1] >= ends[0] else ends
        for (lab, w, name, col), c, yl in zip(series, curves, lab_y):
            m = c.mean(0)
            ax.plot(xs[ok], m[ok], color=col, lw=2, solid_capstyle="round")
            ax.annotate(name.split(":")[0], (xs[j], yl), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#191919")
        gaps = []
        for x0 in (1.0, 2.0):
            k = np.argmin(np.abs(xs - x0))
            if ok[k]:
                a, b = curves[0].mean(0)[k], curves[1].mean(0)[k]
                ax.plot([x0, x0], [a, b], color="#666666", lw=1)
                gaps.append(f"+{b - a:.1f} at {x0:g}/min")
        ax.set_title(title + ("\nafter - before: " + ", ".join(gaps) + " (points of taps)" if gaps else ""), fontsize=10,
                     color="#191919", loc="left")
        ax.set_xlabel("false taps per minute (mean over the movement kinds, fist / finger / tap on hand x2)", fontsize=8.5,
                      color="#666666")
        ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(0, 6.6)
    axes[0].set_ylabel("taps found (% of pointer presses)", fontsize=9, color="#666666")
    handles = [plt.Line2D([], [], color=c, lw=2) for *_, c in series]
    fig.legend(handles, [n for _, _, n, _ in series], loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, f"{len(works)} held-out fold(s), each in turn, tap rule held 13 ms; mean of the trainer's 8 "
             "XGBoost settings, each retrained on half of the other folds' recordings; the bars: the gap at the same "
             "false-tap rate.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    log(f"figure -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("rows", "train", "eval", "report", "cache", "figure", "classweight"))
    ap.add_argument("--labels", choices=LABELS, default="legacy")
    ap.add_argument("--weights", choices=WEIGHTS, default="w1")
    ap.add_argument("--confirm", type=float, default=13.0)
    ap.add_argument("--spw-scale", type=float, default=1.0, help="train / eval: the settings' class weight x this")
    ap.add_argument("--q", type=int, default=20, help="eval: score steps (20: the device's Q20; 100: 0.01 steps)")
    ap.add_argument("--more-work", type=Path, nargs="*", default=[],
                    help="figure: the study folders of the other held-out folds (their curves.csv)")
    ap.add_argument("--base", default="legacy:w1")
    ap.add_argument("--nw", type=Path, default=Path("/tmp/work/negweight_full"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/tap_golden_study"))
    ap.add_argument("--test-fold", type=int, default=0, help="rows / cache: the held-out fold (0: make train's)")
    ap.add_argument("--names-from", type=Path, default=Path("/tmp/work/negweight_full"),
                    help="cache: the inputs and the settings (models/) of this study folder")
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.step == "cache":
        cache(a.nw, a.test_fold, a.names_from)
    elif a.step == "figure":
        figure([a.work] + list(a.more_work), confirm=a.confirm)
    elif a.step == "rows":
        rows(a.nw, a.work, a.labels, a.test_fold)
    elif a.step == "train":
        train(a.nw, a.work, a.labels, a.weights, a.spw_scale)
    elif a.step == "eval":
        evaluate(a.nw, a.work, a.labels, a.weights, a.confirm, a.spw_scale, a.q)
    elif a.step == "classweight":
        classweight(a.nw, a.work, a.labels, a.weights)
    else:
        report(a.work, a.base, a.confirm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
