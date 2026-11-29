#!/usr/bin/env python3
"""Why tap on hand fires the TAP model, and what training weight does about it (research/gesture/TAP_ON_HAND.md).

    python research/gesture/tap_on_hand_study.py signal  [--work W]   # jolt descriptors + figures/tap_on_hand_vs_tap.png
    python research/gesture/tap_on_hand_study.py weights --nw NW_WORK [--work W]

signal: every jolt (claude_labeling/tap_signal.py jolts()) of the tap-on-hand recordings (74, WRIST) next to the
        taught tap tops of a sample of TAP recordings: ACC shape, EMG per channel at the jolt, the labeller's own
        tap-contact gate; the median signal around the jolt peak (the main hit of each tap on hand).
weights: the trainer's 8 XGBoost settings of research/gesture/tap_negweight_study.py (NW_WORK: after its prepare,
        prepare_train --share 0.5 and train --spw-scale 0.2256, whose *_w1 / *_edge0.5 models are reused) retrained on
        the same rows with tap-on-hand rows x3 (hand3), x3 + edge0.5 (hand3_edge), x3 + fist rows x3 + edge0.5
        (default: make train's HANDW=3 FISTW=3 NEGW=0.5) and that + the other finger rows x2 (default_finger2:
        FINGERW=2); every model through the back test (tap on hand its own
        kind, x2) on the held-out fold; paired with w1 at the same weighted false-tap rate and at the back test's
        own FIRE (rule u).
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
GRID = np.arange(-300, 301, 5.0)
TAPS = ("midtap", "softtap", "strongtap", "doubletaps")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================ signal
def _jolts(rec):
    import build_tap_f1_dataset as B
    import tap_signal as TS
    src = B._source(rec["rel"])
    s = TS.signals(pd.read_csv(src, low_memory=False))
    _, J, q = TS.label(s, rec["folder"], src.name, "legacy")
    if not len(J):
        return None
    J = J.copy()
    for k in ("rel", "folder", "gesture"):
        J[k] = rec[k]
    p = TS.prepare(s)
    emg = p["exE"].mean(2)
    hand = rec["folder"] != "TAP"
    J["main"] = False
    if hand:                                   # the main hit: the highest jolt within +-250 ms
        tt, hh = J.t.to_numpy(), J.h.to_numpy()
        J["main"] = [b >= 1.0 and b >= hh[np.abs(tt - a) <= 250].max() for a, b in zip(tt, hh)]
    take = J.main.to_numpy() if hand else ((J.y == 1) & J.gesture.isin(TAPS[:3])).to_numpy()
    locked = []
    for tk, ax in zip(J.t[take], J.axis[take]):
        g = tk + GRID
        if s["t"][0] <= g[0] and g[-1] <= s["t"][-1]:
            locked.append(np.stack([np.interp(g, s["t"], p["ex"][:, ax])] +
                                   [np.interp(g, s["t"], emg[:, c]) for c in range(3)]))
    return J, locked


def signal(work):
    from fold_split import load_roadmap
    import build_tap_f1_dataset as B
    import evaluate_tap_f1 as EV
    c = load_roadmap(ROOT / "DATA" / "fold_roadmap_files.json", ROOT / "DATA")
    rng = np.random.default_rng(1)
    recs = [dict(rel=B._rel(r), folder=r.category, gesture=r.gesture) for r in c.get_records("DATA_TAP")
            if (r.category == "WRIST" and EV.is_tap_on_hand(r.path.name)) or (r.category == "TAP" and rng.random() < 0.35)]
    log(f"signal: {len(recs)} recordings")
    with ProcessPoolExecutor(2) as ex:
        parts = [r for r in ex.map(_jolts, recs, chunksize=4) if r is not None]
    J = pd.concat([p[0] for p in parts], ignore_index=True)
    tap = J[(J.folder == "TAP") & (J.y == 1) & J.gesture.isin(TAPS)]
    hit = J[(J.folder != "TAP") & (J.h >= 1.0)]
    lk = {k: np.stack([a for p, f in zip(parts, recs) if (f["folder"] != "TAP") == (k == "hand") for a in p[1]])
          for k in ("tap", "hand")}
    np.savez(work / "locked.npz", grid=GRID, **lk)
    J.to_parquet(work / "jolts.parquet")
    print(f"\nreal taps (taught tops): {len(tap)} from {tap.rel.nunique()} recordings; tap-on-hand jolts >= 1 decade: "
          f"{len(hit)} from {hit.rel.nunique()} recordings")
    print(f"pass the labeller's tap-contact gate: taps {tap.crisp.mean():.0%}, tap-on-hand {hit.crisp.mean():.0%}")
    print(f"EMG at the jolt, dB above rest (median): ch1 {tap.m1.median():.2f} vs {hit.m1.median():.2f}, ch2 "
          f"{tap.m2.median():.2f} vs {hit.m2.median():.2f}, ch3 {tap.m3.median():.2f} vs {hit.m3.median():.2f}")
    alltap = J[(J.folder == "TAP") & (J.y == 1)]
    print(f"real taps with ch1 < 0.5 dB: {(alltap.m1 < 0.5).mean():.1%}; tap-on-hand jolts with ch1 >= 2 dB: "
          f"{(hit.m1 >= 2).mean():.1%}")
    print(f"ACC peak (decades, median): taps {tap.h.median():.2f}, tap on hand {hit.h.median():.2f}")
    figure(work / "locked.npz", ROOT / "research" / "gesture" / "figures" / "tap_on_hand_vs_tap.png")


def figure(locked, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(locked); g = z["grid"]
    col = {"tap": "#257de0", "hand": "#f47230"}; lbl = {"tap": "real tap", "hand": "tap on hand"}
    ink, ink2 = "#191919", "#666666"
    titles = ["ACC jolt (strongest axis)", "EMG channel 1", "EMG channel 2", "EMG channel 3"]
    units = ["decades above rest (10x power)", "dB above rest", "dB above rest", "dB above rest"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharex=True)
    for i, ax in enumerate(axes):
        for k in ("tap", "hand"):
            a = z[k][:, i, :]
            med = np.median(a, 0)
            ax.fill_between(g, np.percentile(a, 25, 0), np.percentile(a, 75, 0), color=col[k], alpha=0.15, lw=0)
            ax.plot(g, med, color=col[k], lw=2, label=f"{lbl[k]} ({len(a):,})")
            if i == 0:
                ax.text(g[-1] + 8, med[-1], lbl[k], color=ink, fontsize=8, va="center")
            elif k == "tap":
                j = int(np.argmax(med)); ax.text(g[j] + 25, med[j], lbl[k], color=ink, fontsize=8, va="bottom")
            else:
                ax.text(-290, med[0] + 0.04 * ax.get_ylim()[1] + 0.05, lbl[k], color=ink, fontsize=8, va="bottom")
        ax.axvline(0, color=ink2, lw=0.8, ls=":")
        ax.set_title(titles[i], fontsize=10, color=ink, loc="left")
        ax.set_ylabel(units[i], fontsize=8, color=ink2); ax.set_xlabel("ms from the jolt peak", fontsize=8, color=ink2)
        ax.grid(True, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.set_xlim(-300, 300)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bdbdbd")
        ax.tick_params(labelsize=8, colors=ink2)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Same jolt, no muscle: tap on hand vs a real tap (median, band = middle half of events)", fontsize=11,
                 color=ink, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 0.985, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=110)
    log(f"figure -> {out}")


# ================================================================================================ weights
def _rows_of(nw, work):
    """the recording of every row of NW/train.npz (prepare_train's file choice, recomputed and checked)"""
    path = work / "train_rels.json"
    if path.exists():
        return json.loads(path.read_text())
    import tap_metric_study as S
    import tap_negweight_study as NW
    names = json.loads((nw / "eval_meta.json").read_text())["names"]
    files = [f for k in (1, 2, 3, 4) for f in S.fold_files(k)]
    rng = np.random.default_rng(0)
    files = [f for f in files if rng.random() < 0.5]
    rels, ys = [], []
    with ProcessPoolExecutor(2) as ex:
        for f, r in zip(files, ex.map(NW._train_one, [(f, names) for f in files], chunksize=8)):
            if r is not None:
                rels.append(f["rel"]); ys.append(r["y"])
    if not np.array_equal(np.concatenate(ys), np.load(nw / "train.npz")["y"]):
        raise SystemExit("train.npz was made from other recordings (prepare_train --share 0.5 expected)")
    path.write_text(json.dumps(rels))
    return rels


def weights(nw, work):
    import joblib
    from sklearn.base import clone
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    import tap_negweight_study as NW
    z = np.load(nw / "train.npz"); X, y, cid, t, fi = z["X"], z["y"], z["cid"], z["t"], z["fi"]
    rels = _rows_of(nw, work)
    hand = np.array([EV.is_tap_on_hand(r) for r in rels])[fi]
    kind = np.array([EV.rec_kind(Path(r).parent.name, r) for r in rels])[fi]
    fist, finger = kind == "fist", kind == "finger"
    edge = NW.sample_weight("edge", y, cid, t, fi)
    variants = {"hand3": np.where(hand, 3.0, 1.0).astype(np.float32),
                "hand3_edge": np.where(hand, 3.0, edge).astype(np.float32),
                "default": np.where(hand | fist, 3.0, edge).astype(np.float32),
                "default_finger2": np.where(hand | fist, 3.0, np.where(finger, 2.0, edge)).astype(np.float32)}
    (work / "models").mkdir(exist_ok=True)
    for base in sorted((nw / "models").glob("*_w1.joblib")):
        for v, w in variants.items():
            p = work / "models" / base.name.replace("_w1", f"_{v}")
            if not p.exists():
                c = joblib.load(base); est = clone(c["model"]); est.set_params(n_jobs=2)
                est.fit(X[:, c["indices"]], y, sample_weight=w)
                joblib.dump(dict(model=est, indices=c["indices"], preprocessor=None, config=c["config"], weight=v), p)
                log(f"  {p.name}")
    meta = json.loads((nw / "eval_meta.json").read_text()); files = meta["files"]
    ze = np.load(nw / "eval.npz"); Xe, te, pe = ze["X"], ze["t"], ze["ptr"]
    st = np.r_[0, np.cumsum([f["rows"] for f in files])]
    rows, picks = [], []
    for base in sorted((nw / "models").glob("*_w1.joblib")):
        for v, p in [("w1", base), ("edge0.5", nw / "models" / base.name.replace("_w1", "_edge0.5"))] + [
                (v, work / "models" / base.name.replace("_w1", f"_{v}")) for v in variants]:
            q = BT.levels(EV._predict(joblib.load(p), Xe))
            tot = {}
            for j, f in enumerate(files):
                s = slice(st[j], st[j + 1])
                BT.add(tot, BT.replay(f["folder"], f["rel"], te[s], pe[s], q[s], tuple(range(6, 20))))
            curve = {fire: BT.summarize(tot.get(fire, {})) for fire in range(6, 20)}
            for fire, m in curve.items():
                rows.append(dict(cfg=base.stem.split("_")[0], var=v, fire=fire / 20, **m))
            fire, _ = BT.pick_fire({f: m for f, m in curve.items() if f >= 12})
            picks.append(dict(cfg=base.stem.split("_")[0], var=v, fire=fire / 20, **curve[fire]))
            log(f"  evaluated {p.stem}")
    pd.DataFrame(rows).to_csv(work / "curves.csv", index=False)
    pd.DataFrame(picks).to_csv(work / "picks.csv", index=False)
    report(work / "curves.csv")


KEYS = ("taps", "soft", "fast240", "double_pairs", "single_as_double", "false_hand_pm", "false_fist_pm",
        "false_finger_pm", "false_wrist_pm", "false_band_pm", "extra_taprec_pm", "fire")
VARIANTS = ("w1", "edge0.5", "hand3", "hand3_edge", "default", "default_finger2")


def report(curves):
    d = pd.read_csv(curves)
    for budget in (1.0, 2.0):
        res = []
        for (cfg, var), g in d.groupby(["cfg", "var"]):
            g = g.sort_values("fire"); x = g.false_weighted_pm.to_numpy()
            for a in range(len(g) - 1):
                if x[a] >= budget >= x[a + 1]:
                    w = (x[a] - budget) / (x[a] - x[a + 1]) if x[a] != x[a + 1] else 0.0
                    res.append(dict(cfg=cfg, var=var, **{k: (1 - w) * g[k].iloc[a] + w * g[k].iloc[a + 1] for k in KEYS}))
                    break
        r = pd.DataFrame(res).set_index(["var", "cfg"])
        print(f"\nAt {budget:g} false tap/min (weighted: fist, finger, tap on hand x2), mean over the settings; "
              "paired difference to w1 in brackets")
        print("variant  n  " + " ".join(f"{k:>16s}" for k in KEYS))
        for v in VARIANTS:
            if v not in r.index.get_level_values(0):
                continue
            x = r.loc[v]; common = x.index.intersection(r.loc["w1"].index)
            cells = []
            for k in KEYS:
                scale = 100 if k in ("taps", "soft", "fast240", "double_pairs", "single_as_double") else 1
                m = scale * x.loc[common, k].mean(); dd = scale * (x.loc[common, k] - r.loc["w1"].loc[common, k])
                cells.append(f"{m:7.2f}" + (f" ({dd.mean():+6.2f})" if v != "w1" else " " * 9))
            print(f"{v:8s} {len(common)}  " + " ".join(f"{c:>16s}" for c in cells))
    picks = Path(curves).with_name("picks.csv")
    if picks.exists():
        p = pd.read_csv(picks)
        p["U"] = 100 * p.taps - 2 * p.false_weighted_pm
        p = p.set_index(["var", "cfg"]); b = p.loc["w1"]
        print("\nAt the back test's own FIRE (rule u: 0.60-0.95, one SE); paired difference to w1, settings better / worse")
        for v in VARIANTS:
            if v not in p.index.get_level_values(0):
                continue
            x = p.loc[v]
            cells = []
            for k, sc, good in (("U", 1, 1), ("taps", 100, 1), ("false_weighted_pm", 1, -1), ("false_hand_pm", 1, -1),
                                ("false_fist_pm", 1, -1), ("false_finger_pm", 1, -1), ("extra_taprec_pm", 1, -1)):
                dd = sc * (x[k] - b[k])
                cells.append(f"{k.replace('false_', '').replace('_pm', '')} {sc * x[k].mean():6.2f}"
                             + ("" if v == "w1" else f" ({dd.mean():+5.2f}, {(good * dd > 0).sum()}/{(good * dd < 0).sum()})"))
            print(f"{v:10s} " + " | ".join(cells))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("signal", "weights", "report"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/tap_on_hand_study"))
    ap.add_argument("--nw", type=Path, help="tap_negweight_study.py's work folder (weights)")
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.step == "signal":
        signal(a.work)
    elif a.step == "weights":
        weights(a.nw, a.work)
    else:
        report(a.work / "curves.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
