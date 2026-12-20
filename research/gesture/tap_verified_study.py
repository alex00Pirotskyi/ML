#!/usr/bin/env python3
"""Labels for the device (2026-12-01, research/gesture/TAP_VERIFIED_LABELS.md): which label rules give the most taps
while the model stays quiet on movement that looks like a tap (the device clicked on fists that scored 1.00, like taps).

    python research/gesture/tap_verified_study.py rows   --labels L [--test-fold K --nw DIR]
    python research/gesture/tap_verified_study.py train  --labels L --weights W [--spw-scale 0.2256]
    python research/gesture/tap_verified_study.py eval   --labels L --weights W [--spw-scale 0.2256] [--hold device]
    python research/gesture/tap_verified_study.py report [--base legacy:handfist_edge@0.2256]

The machinery is tap_golden_study.py's: the trainer's 8 XGBoost settings (NW/models/*_w1) refit on the same half of
the training recordings with make train's mix (augmentation, every 2nd TAP / SWIPE row); judged on the held-out fold
(NW/eval.npz). Label variants (claude_labeling/tap_signal.py):

  legacy                make train's labels (preset legacy)
  golden                preset golden (weak presses taps, presses with no jolt / tap-like jolts / the rows around each
                        taught block left out)
  legacy_verify         legacy + verify: a tap-like jolt under no press on an empty beat of a recording that follows its
                        metronome, which the tap teacher also calls a tap, is a tap (two independent votes)
  presstap              legacy + weak presses taught as taps (the top of their jolt) + presses with no jolt left out
  presstap_verify       presstap + verify
  presstap_edge         presstap + the rows just around each taught block left out (60 ms before / 120 after): golden
                        without the tap-like jolts left out
  presstap_edge_verify  presstap_edge + verify
  presstap_verify_confirm  presstap_verify + confirm: every taught tap needs the teacher's vote too, the rest left out
                        (preset confident)
  ..._narrow            the taught block shorter: within 0.3 decades of the peak (not 0.4), up to 40 ms after (not 50)
  ..._wide              the taught block longer: while the contact axis stays within 0.8 decades of the peak (not 0.4),
                        up to 80 ms after it (not 50)

Judged by the back test as of 2026-12-01 (backtest_tap_f1.py): the hold lasts as long as on the device (BACKTEST_HOLD
device) and tap-like movement (off-beat tap-signature jolts under no press in the held-out TAP recordings) is a movement
kind. Plus a score with no threshold: for every tap press, every scripted movement (one per metronome beat of the fist,
finger and tap-on-hand recordings) and every tap-like movement, the highest score the model holds for the hold; the
share of taps above the top 1% / 2% / 5% of the non-tap movements.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture"), str(ROOT / "claude_labeling")]
import tap_golden_study as G  # noqa: E402

LABELS = ("legacy", "golden", "legacy_verify", "presstap", "presstap_verify", "presstap_edge", "presstap_edge_verify",
          "presstap_wide", "presstap_verify_wide", "presstap_edge_verify_wide", "presstap_verify_confirm",
          "presstap_verify_confirm_narrow")
FIRES = tuple(range(8, 21))                 # 0.40 .. 1.00
QUANT = (0.01, 0.02, 0.05)                  # event score: taps above the top 1% / 2% / 5% of the non-tap movements
log = G.log


# ================================================================================================ labels
def variant_opts(variant):
    import tap_signal as TS
    if variant == "golden":
        return "golden"
    base = variant.replace("_verify", "").replace("_wide", "").replace("_confirm", "").replace("_narrow", "")
    o = dict(TS.PRESETS["legacy"], verify="_verify" in variant, confirm="_confirm" in variant)
    if base.startswith("presstap"):
        o.update(weak="tap", nojolt="unknown")
    if base == "presstap_edge":
        o.update(edge=(60.0, 120.0))
    return o


def variant_labels(df, folder, name, variant, teacher=None):
    """(y, quality, events) of one recording under a label variant"""
    import tap_signal as TS
    TS.TOP_DROP, TS.TOP_AFTER_MS = (0.8, 80.0) if "_wide" in variant else (0.3, 40.0) if "_narrow" in variant else (0.4, 50.0)
    y, J, q = TS.label(TS.signals(df), folder, name, variant_opts(variant), teacher=teacher)
    return y, q, J


def teacher_of(src, df, cache_dir):
    """the tap teacher's scores of one recording (cached by content)"""
    import tap_signal as TS
    raw = gzip.open(src, "rb").read() if str(src).endswith(".gz") else Path(src).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    p = Path(cache_dir) / f"{sha}.npy"
    if p.exists():
        return np.load(p)
    sc = TS.teacher_scores(df, sha)
    sc = np.zeros(0) if sc is None else np.asarray(sc, np.float32)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, sc)
    return sc


def _rows_one(job):
    rec, names, variant, cache_dir = job
    import build_tap_f1_dataset as BUILD
    import tap_f1_features as F
    import tap_signal as TS
    src = BUILD._source(rec["rel"])
    df = pd.read_csv(src, low_memory=False)
    teacher = (teacher_of(src, df, cache_dir) if (("_verify" in variant or "_confirm" in variant)
                                                  and rec["folder"] in TS.POS_FOLDERS) else None)
    y, q, J = variant_labels(df, rec["folder"], src.name, variant, teacher)
    y = np.asarray(y, np.int8)
    like = np.zeros(len(y), bool)                                          # the rows of the tap-like movement (weights
    if rec["folder"] == "TAP" and len(J) and "beat" in J:                  # *_like3), its not-a-tap rows only
        tt = df["Timestamp"].to_numpy(np.float64); tt = tt - tt[0]
        for x in J.t[J.beat == "off"].to_numpy(np.float64):
            like |= (tt >= x - 100.0) & (tt <= x + 150.0)
        like &= (y == 0)
    if int((y >= 0).sum()) < BUILD.MIN_ROWS:
        return None
    B, cols = BUILD.base_fields(df, rec["rel"], True, aug=True)
    X = F.FeatureMaker(cols, names)(B).astype(np.float32)
    keep = y >= 0
    if rec["folder"] in ("TAP", "SWIPE"):
        keep &= (np.arange(len(y)) % 2) == 0
    cid = df["class_id"].to_numpy() if "class_id" in df else np.full(len(df), rec["class_id"])
    return dict(X=X[keep], y=((y > 0) & (cid == 1)).astype(np.int8)[keep], cid=cid[keep],
                t=df["Timestamp"].to_numpy(np.float64)[keep], rel=rec["rel"], left_out=int((y < 0).sum()),
                taps=int(q.get("taps", 0) or 0), verified=int(q.get("n_verified", 0) or 0),
                unconfirmed=int(q.get("n_unconfirmed", 0) or 0),
                weak=int(q.get("n_weak", 0) or 0), release=np.zeros(int(keep.sum()), bool), like=like[keep])


def rows(nw, work, variant, test_fold=0):
    import tap_metric_study as S
    names = json.loads((nw / "eval_meta.json").read_text())["names"]
    files = [f for k in (0, 1, 2, 3, 4) if k != test_fold for f in S.fold_files(k)]
    rng = np.random.default_rng(0)
    files = [f for f in files if rng.random() < 0.5]                      # tap_golden_study / NW: the same half
    cache_dir = work.parent / "teacher_cache"
    out = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(_rows_one, [(f, names, variant, str(cache_dir)) for f in files], chunksize=8):
            if r is not None:
                out.append(r)
    np.savez(work / f"rows_{variant}.npz", X=np.concatenate([r["X"] for r in out]),
             y=np.concatenate([r["y"] for r in out]), cid=np.concatenate([r["cid"] for r in out]),
             t=np.concatenate([r["t"] for r in out]),
             fi=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(out)]),
             release=np.concatenate([r["release"] for r in out]), like=np.concatenate([r["like"] for r in out]))
    (work / f"rows_{variant}.json").write_text(json.dumps([r["rel"] for r in out]))
    y = np.concatenate([r["y"] for r in out])
    log(f"rows {variant}: {len(out)} recordings, {len(y):,} rows, {int(y.sum()):,} tap rows, "
        f"{sum(r['left_out'] for r in out):,} rows left out (-1), {sum(r['taps'] for r in out):,} taps "
        f"({sum(r['verified'] for r in out)} verified, {sum(r['weak'] for r in out)} weak presses, "
        f"{sum(r['unconfirmed'] for r in out)} left out unconfirmed)")


# ================================================================================================ train
WEIGHTS = G.WEIGHTS + ("handfist_edge_like3", "handfist_like3")


def train(nw, work, variant, wkind, spw_scale=1.0):
    """tap_golden_study.train, plus *_like3: the not-a-tap rows of the tap-like movement x3 (as tap on hand / fist)"""
    if "_like3" not in wkind:
        return G.train(nw, work, variant, wkind, spw_scale)
    import joblib
    from sklearn.base import clone
    z = np.load(work / f"rows_{variant}.npz"); rels = json.loads((work / f"rows_{variant}.json").read_text())
    X, y = z["X"], z["y"]
    if "like" not in z.files:
        raise SystemExit(f"rows_{variant}.npz has no tap-like rows: rebuild it (rows --labels {variant})")
    w = G.weights_of(wkind.replace("_like3", ""), y, z["cid"], z["t"], z["fi"], rels)
    w[z["like"]] = 3.0
    out = work / "models" / f"{variant}_{G._key(wkind, spw_scale)}"; out.mkdir(parents=True, exist_ok=True)
    for base in sorted((nw / "models").glob("*_w1.joblib")):
        p = out / base.name.replace("_w1", "")
        if p.exists():
            continue
        c = joblib.load(base)
        est = clone(c["model"]); est.set_params(n_jobs=2)
        if spw_scale != 1.0:
            est.set_params(scale_pos_weight=float(est.get_params()["scale_pos_weight"]) * spw_scale)
        est.fit(X[:, c["indices"]], y, sample_weight=w)
        joblib.dump(dict(model=est, indices=c["indices"], preprocessor=None, config=c["config"]), p)
    log(f"train {variant}_{G._key(wkind, spw_scale)}: {len(list(out.glob('*.joblib')))} models, "
        f"{int(z['like'].sum()):,} tap-like rows x3")


# ================================================================================================ eval
KEYS = ("taps", "normal", "soft", "fast240", "slowpinch", "double_pairs", "single_as_double", "false_weighted_pm",
        "false_pm", "false_fist_pm", "false_finger_pm", "false_hand_pm", "false_wrist_pm", "false_arm_pm",
        "false_band_pm", "false_nothing_pm", "extra_taprec_pm", "taplike", "taplike_n", "U", "U_se")


def events_of(nw):
    """per held-out recording: the tap-like movement of the TAP recordings (backtest_tap_f1.tap_like) and the metronome
    beats of the fist / finger / tap-on-hand recordings (cached in NW/events.json)"""
    p = nw / "events.json"
    if p.exists():
        return json.loads(p.read_text())
    import backtest_tap_f1 as BT
    import build_tap_f1_dataset as BUILD
    import evaluate_tap_f1 as EV
    files = json.loads((nw / "eval_meta.json").read_text())["files"]
    out = {}
    for f in files:
        kind = EV.rec_kind(f["folder"], f["rel"])
        if f["folder"] == "TAP":
            src = BUILD._source(f["rel"])
            out[f["rel"]] = dict(like=BT.tap_like(pd.read_csv(src, low_memory=False), "TAP", src.name).tolist())
        elif kind in ("fist", "finger", "hand"):
            d = pd.read_csv(BUILD._source(f["rel"]), usecols=["Timestamp", "Metronome"])
            t = (d.Timestamp - d.Timestamp.iloc[0]).to_numpy(float); m = d.Metronome.to_numpy() > 0
            out[f["rel"]] = dict(beats=t[np.flatnonzero(m & ~np.r_[False, m[:-1]])].tolist())
    p.write_text(json.dumps(out))
    log(f"events: {sum(len(v.get('like', [])) for v in out.values())} tap-like movements, "
        f"{sum(len(v.get('beats', [])) for v in out.values())} scripted movements -> {p}")
    return out


def _held(q, k):
    """the score held for k runs in a row ending at each row (min over the last k rows)"""
    q = np.asarray(q)
    if k <= 1 or len(q) < k:
        return q.copy() if k <= 1 else np.zeros(len(q), q.dtype)
    w = np.lib.stride_tricks.sliding_window_view(q, k).min(1)
    return np.r_[np.zeros(k - 1, q.dtype), w]


def peaks_of(rec_kind, folder, t, ptr, q, ev, hold):
    """(kind, held peak) of every event of one recording"""
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    t = np.asarray(t, np.float64); t = t - t[0]
    h = _held(q, hold)
    h = np.where(t >= BT.WARMUP_MS, h, 0)
    out = []

    def peak(c, lo, hi):
        k = (t >= c + lo) & (t <= c + hi)
        return float(h[k].max()) / 20 if k.any() else 0.0
    if folder == "TAP":
        pr = EV.presses(t, ptr)
        for p in pr[(pr >= BT.WARMUP_MS + EV.HIT_BEFORE_MS) & (pr <= t[-1] - EV.HIT_AFTER_MS)]:
            out.append(("tap", peak(p, -EV.HIT_BEFORE_MS, EV.HIT_AFTER_MS)))
        for x in ev.get("like", []):
            if BT.WARMUP_MS + 100 <= x <= t[-1] - BT.TAPLIKE_WIN[1]:
                out.append(("taplike", peak(x, *BT.TAPLIKE_WIN)))
    for b in ev.get("beats", []):
        if BT.WARMUP_MS <= b <= t[-1] - 700:
            out.append((rec_kind, peak(b, -300.0, 700.0)))
    return out


def evaluate(nw, work, variant, wkind, spw_scale=1.0, hold="device", runs=4):
    import joblib
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    BT.HOLD, BT.WINDOW_RUNS = hold, int(runs)     # since 2026-12-02 the back test runs the mean-of-runs rule
    meta = json.loads((nw / "eval_meta.json").read_text()); files = meta["files"]
    z = np.load(nw / "eval.npz"); X, t_all, ptr = z["X"], z["t"], z["ptr"]
    st = np.r_[0, np.cumsum([f["rows"] for f in files])]
    ev = events_of(nw)
    key = G._key(wkind, spw_scale)
    rows_, evs = [], []
    for mp in sorted((work / "models" / f"{variant}_{key}").glob("*.joblib")):
        q_all = BT.levels(EV._predict(joblib.load(mp), X))
        tot, pk = {}, []
        for j, f in enumerate(files):
            s = slice(st[j], st[j + 1]); e = ev.get(f["rel"], {})
            BT.add(tot, BT.replay(f["folder"], f["rel"], t_all[s], ptr[s], q_all[s], FIRES, e.get("like")))
            pk += peaks_of(EV.rec_kind(f["folder"], f["rel"]), f["folder"], t_all[s], ptr[s], q_all[s], e,
                           BT.config(20, BT.rows_per_run(t_all[s])).window)
        for fire in FIRES:
            m = BT.summarize(tot.get(fire, {}))
            rows_.append(dict(cfg=mp.stem, labels=variant, weights=key, hold=hold, runs=int(runs), fire=fire / 20,
                              **{k: m[k] for k in KEYS}))
        P = pd.DataFrame(pk, columns=["kind", "peak"])
        tap = P.peak[P.kind == "tap"].to_numpy()
        r = dict(cfg=mp.stem, labels=variant, weights=key, hold=hold, runs=int(runs), taps_n=len(tap))
        for neg, m_ in (("all", P.kind != "tap"), ("taplike", P.kind == "taplike"),
                        ("scripted", P.kind.isin(["fist", "finger", "hand"]))):
            ng = P.peak[m_].to_numpy()
            r[f"{neg}_n"] = len(ng)
            r[f"{neg}_at100"] = float((ng >= 1.0).mean()) if len(ng) else np.nan
            for qq in QUANT:
                thr = np.quantile(ng, 1 - qq, method="higher") if len(ng) else 1.0
                r[f"{neg}_taps_above_{int(qq * 100)}"] = float((tap > thr).mean()) if len(tap) else np.nan
        r["taps_at100"] = float((tap >= 1.0).mean()) if len(tap) else np.nan
        evs.append(r)
    for name, new in (("curves_v.csv", rows_), ("events_v.csv", evs)):
        out = work / name
        d = pd.DataFrame(new)
        if out.exists():
            old = pd.read_csv(out)
            old = old[~((old["labels"] == variant) & (old["weights"] == key) & (old["hold"] == hold)
                        & (old["runs"] == int(runs)))]
            d = pd.concat([old, d], ignore_index=True)
        d.to_csv(out, index=False)
    log(f"eval {variant}_{key} hold {hold} {runs} runs: {len(rows_)} curve rows, {len(evs)} models")


# ================================================================================================ report
def _pick(g, fmin=0.60):
    import backtest_tap_f1 as BT
    curve = {int(round(r.fire * 20)): dict(U=r.U, U_se=r.U_se) for r in g.itertuples() if r.fire >= fmin - 1e-9}
    f, _ = BT.pick_fire(curve)
    return g[np.isclose(g.fire, f / 20)].iloc[0]


def _at_taplike(g, share):
    """one setting at the FIRE where tap-like movement gets clicked `share` of the time (linear between FIRE steps)"""
    g = g.sort_values("fire"); x = g.taplike.to_numpy()
    for i in range(len(g) - 1):
        if x[i] >= share >= x[i + 1]:
            w = (x[i] - share) / (x[i] - x[i + 1]) if x[i] != x[i + 1] else 0.0
            return pd.Series({k: (1 - w) * g[k].iloc[i] + w * g[k].iloc[i + 1] for k in KEYS + ("fire",)})
    return None


SHOW = ("U", "taps", "soft", "fast240", "double_pairs", "false_weighted_pm", "taplike", "false_fist_pm",
        "false_finger_pm", "false_hand_pm", "fire")
PCT = {"taps", "normal", "soft", "fast240", "slowpinch", "double_pairs", "single_as_double", "taplike"}


def report(work, base="legacy:handfist_edge@0.2256", hold="device", runs=4):
    d = pd.read_csv(work / "curves_v.csv")
    d = d[(d.hold == hold) & (d.runs == runs)]
    bl, bw = base.split(":")
    groups = sorted({(r.labels, r.weights) for r in d.itertuples()}, key=lambda x: (LABELS.index(x[0]), x[1]))
    views = (("the back test's own FIRE (rule u, tap-like added, 0.60-1.00)", _pick),
             ("FIRE where 10% of the tap-like movement clicks", lambda g: _at_taplike(g, 0.10)),
             ("FIRE where 5% of the tap-like movement clicks", lambda g: _at_taplike(g, 0.05)),
             ("1 false tap / min of the movement recordings (fist / finger / tap on hand x2)", lambda g: G._at(g.assign(), 1.0)),
             ("2 false taps / min of the movement recordings (fist / finger / tap on hand x2)", lambda g: G._at(g.assign(), 2.0)))
    for title, fn in views:
        res = {}
        for (lab, w), gg in d.groupby(["labels", "weights"]):
            for cfg, g in gg.groupby("cfg"):
                try:
                    r = fn(g)
                except KeyError:
                    r = None
                if r is not None:
                    res[(lab, w, cfg)] = r
        print(f"\nAt {title}, hold {hold} {runs} runs: mean over the settings (paired difference to {base}; better/worse)")
        for lab, w in groups:
            cfgs = sorted(c for (a, b, c) in res if (a, b) == (lab, w) and (bl, bw, c) in res)
            if not cfgs:
                continue
            cells = []
            for k in SHOW:
                if k not in res[(lab, w, cfgs[0])]:
                    continue
                sc = 100 if k in PCT else 1
                v = np.mean([sc * res[(lab, w, c)][k] for c in cfgs])
                if (lab, w) == (bl, bw):
                    cells.append(f"{k.replace('false_', '').replace('_pm', '')} {v:6.2f}")
                else:
                    dd = np.array([sc * (res[(lab, w, c)][k] - res[(bl, bw, c)][k]) for c in cfgs])
                    good = 1 if k in {"U"} | (PCT - {"taplike"}) else -1
                    cells.append(f"{k.replace('false_', '').replace('_pm', '')} {v:6.2f} ({dd.mean():+5.2f}"
                                 + (f", {(good * dd > 0).sum()}/{(good * dd < 0).sum()})"
                                    if k in ("U", "taps", "false_weighted_pm", "taplike") else ")"))
            print(f"  {lab + ':' + w:34s} n={len(cfgs)} " + " | ".join(cells))
    e = work / "events_v.csv"
    if e.exists():
        E = pd.read_csv(e)
        E = E[(E.hold == hold) & (E.runs == runs)]
        cols = ["taps_at100", "taplike_at100", "scripted_at100", "all_taps_above_1", "all_taps_above_2",
                "all_taps_above_5", "taplike_taps_above_2", "scripted_taps_above_2"]
        print("\nEvent score (held peaks), mean over the settings, %:")
        print((100 * E.groupby(["labels", "weights"])[cols].mean()).round(1).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("rows", "train", "eval", "report"))
    ap.add_argument("--labels", choices=LABELS, default="legacy")
    ap.add_argument("--weights", choices=WEIGHTS, default="handfist_edge")
    ap.add_argument("--spw-scale", type=float, default=0.2256)
    ap.add_argument("--hold", choices=("device", "rows"), default="device")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--base", default="legacy:handfist_edge@0.2256")
    ap.add_argument("--nw", type=Path, default=Path("/tmp/work/negweight_full"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/work/verify/f0"))
    ap.add_argument("--test-fold", type=int, default=0)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.step == "rows":
        rows(a.nw, a.work, a.labels, a.test_fold)
    elif a.step == "train":
        train(a.nw, a.work, a.labels, a.weights, a.spw_scale)
    elif a.step == "eval":
        evaluate(a.nw, a.work, a.labels, a.weights, a.spw_scale, a.hold, a.runs)
    else:
        report(a.work, a.base, a.hold, a.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
