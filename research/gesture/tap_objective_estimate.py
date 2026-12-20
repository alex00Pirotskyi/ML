#!/usr/bin/env python3
"""What the TAP pipeline should deliver on recordings it never saw, per trainer objective and back-test rule.

The back test chooses the model and FIRE on the held-out fold and reports its numbers on the same fold, so they are
a little optimistic: the best of ~10 models x ~15 FIREs on one sample. This estimate removes that. The held-out fold
(the tap_metric_study.py cache: fold 0 from raw, two gesture-balanced halves A / B) is split. The back-test rule
chooses the model and FIRE on one half, and the firmware tap rule measures that choice on the other half, both ways.
Clean recordings only; the back test also averages in band changes.

    python research/gesture/tap_objective_estimate.py --cache /tmp/work/metric_study NAME=TRAIN_FOLDER ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture")]


def curves(models, cache, fires):
    """{model index: {half: {FIRE: summarize()}}} on the cache's held-out recordings"""
    import backtest_tap_f1 as BT
    import evaluate_tap_f1 as EV
    meta = json.loads((cache / "eval_meta.json").read_text())
    z = np.load(cache / "eval.npz")
    X, t, ptr = z["X"], z["t"], z["ptr"]
    files = meta["files"]
    st = np.r_[0, np.cumsum([f["rows"] for f in files])]
    out = {}
    for i, m in enumerate(models):
        q = BT.levels(EV._predict(m["container"], X))
        tot = {"A": {}, "B": {}}
        for j, f in enumerate(files):
            s = slice(st[j], st[j + 1])
            for fire, c in BT.replay(f["folder"], f["rel"], t[s], ptr[s], q[s], fires).items():
                d = tot[f["half"]].setdefault(fire, {})
                for k, v in c.items():
                    d[k] = d.get(k, 0) + v
        out[i] = {h: {fire: BT.summarize(tot[h].get(fire, {})) for fire in fires} for h in "AB"}
    return out


def choose(models, cv, half, rule, budget=1.0):
    """the back test's choice (without band changes) on one half: (model index, FIRE)"""
    import backtest_tap_f1 as BT
    se, prefer = BT.SE_RULE, BT.PREFER
    rows = []
    for i, m in enumerate(models):
        c = cv[i][half]
        if rule == "budget":
            fire, meets = BT.pick_fire_budget(c, budget=budget)
            rows.append(dict(i=i, fire=fire, meets=meets, score=c[fire]["taps"] if meets else c[fire]["U"],
                             se=c[fire]["taps_se"], bytes=m["bytes"] or 1e12, type=m["info"].get("model_type")))
        else:
            fire, top = BT.pick_fire({f: c[f] for f in c if f >= 12})
            rows.append(dict(i=i, fire=fire, meets=True, score=c[top]["U"], se=c[top]["U_se"],
                             bytes=m["bytes"] or 1e12, type=m["info"].get("model_type")))
    lead = max(rows, key=lambda r: (r["meets"], r["score"], -r["bytes"]))
    near = [r for r in rows if r["meets"] == lead["meets"] and r["score"] >= lead["score"] - se * lead["se"] - 1e-9]
    win = min(near, key=lambda r: (bool(prefer) and r["type"] != prefer, r["bytes"], -r["score"]))
    return win["i"], win["fire"]


def main(argv=None):
    import backtest_tap_f1 as BT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=TRAIN_FOLDER")
    ap.add_argument("--cache", default="/tmp/work/metric_study")
    ap.add_argument("--out", default=None)
    ap.add_argument("--budgets", default="0.5,1,2", help="false taps per minute for the budget rule")
    a = ap.parse_args(argv)
    cache = Path(a.cache)
    fires = tuple(range(5, 20))
    res = []
    for run in a.runs:
        name, folder = run.split("=", 1)
        models = [m for m in BT.load_models(Path(folder)) if m["header"]]
        cv = curves(models, cache, fires)
        for rule, budget in [("u", None)] + [("budget", float(b)) for b in a.budgets.split(",")]:
            for sel, ev in (("A", "B"), ("B", "A")):
                i, fire = choose(models, cv, sel, rule, budget)
                n = cv[i][ev][fire]
                res.append(dict(run=name, rule=rule, budget=budget, chosen_on=sel, model=models[i]["tag"], type=models[i]["info"].get("model_type"),
                                bytes=models[i]["bytes"], fire=fire / 20, taps=100 * n["taps"], soft=100 * n["soft"],
                                fast240=100 * n["fast240"], doubles=100 * n["double_pairs"],
                                extra=100 * n["single_as_double"], false_w=n["false_weighted_pm"], false_all=n["false_pm"],
                                fist=n["false_fist_pm"], finger=n["false_finger_pm"], wrist=n["false_wrist_pm"],
                                arm=n["false_arm_pm"], band=n["false_band_pm"]))
                print(json.dumps(res[-1], default=float), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
