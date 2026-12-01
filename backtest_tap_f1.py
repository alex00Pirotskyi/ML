#!/usr/bin/env python3
"""Back test of the TAP F1 models: the held-out recordings replayed through what the device runs.

Every saved model of TRAIN_FOLDER (train_tap_f1.py: <tag>_model.pkl / _info.json / _model.h) scores every row of every
recording of the held-out fold (DATA/DATA_TAP_F1, fold 0, never trained on, never augmented), and the scores go
through exactly what the firmware runs (firmware_templates/model_execution.c + tap_gestures.h; host twin of the rule:
research/gesture/tap_gestures.py):
  - q = <prefix>_probability_q20(): the nearest 0.05 (q >= k exactly when p >= (k - 0.5) / 20);
  - the tap rule starts 1.1 s after the stream starts (GESTURE_WARMUP_MS); a tap counts once q has been >= FIRE
    on BACKTEST_CONFIRM_RUNS model runs in a row (TG_CONFIRM_RUNS, default 4, ~18 ms of signal; counted in runs,
    no clock; 1 = the rising edge of one run), 150 ms refractory; a 2nd tap 150..400 ms later, after a dip below
    0.20, with q >= SECOND (= FIRE - 0.15) held as many runs is a DOUBLE_TAP;
  - BACKTEST_MODE=hid (default, model_execution.c's TG_REPORT_TAP_IMMEDIATELY 1 / TG_CHAIN_TAPS 1): one click at
    once per tap, every next tap of a double or a fast series one more click, no lockout. BACKTEST_MODE=deferred:
    TAP when the 400 ms window closes, DOUBLE_TAP at the 2nd tap, 300 ms lockout (the export sets
    TG_REPORT_TAP_IMMEDIATELY 0 to match).

Measured without any label (the pointer is the reference):
  taps      share of pointer presses of the TAP recordings matched by a click / tap onset -100..+250 ms (per kind:
            normal, soft, 240 bpm, slow pinch, 1st / 2nd tap of a double; swipes reported apart)
  doubles   double-tap pairs with both taps clicked (hid; deferred: reported as DOUBLE_TAP); single taps with an extra
            click within 400 ms (hid; deferred: reported as DOUBLE_TAP)
  false     clicks (hid; deferred: TAP / DOUBLE_TAP events) per minute of the no-tap recordings, per kind (finger,
            fist, tap on hand, wrist, arm, band, nothing)

Choice (written to backtest_choice.json, read by export_tap_bundle.py):
  1. per model, FIRE in 0.60..0.95 (0.05 steps; BACKTEST_FIRE_MAX=1.00: up to p >= 0.975) maximizing
     U = taps (%) - LAMBDA x false events per minute, the false rate being the mean over the movement kinds (fist, finger, tap on hand,
     wrist, arm, band, nothing), fist, finger and tap on hand counting twice (the top priority; tap on hand is the
     same jolt as a tap without the muscle burst, research/gesture/TAP_ON_HAND.md), so a kind counts the same
     however long it was recorded.
     LAMBDA = 2 points of taps per false event per minute (BACKTEST_LAMBDA), a little stricter than the trades the
     device settings were chosen with (0.90 over 0.85: ~1.5; 0.95 not taken at ~1.9, research/gesture/TAP_GESTURES.md).
     Then the one-standard-error rule: the highest FIRE whose U is within BACKTEST_SE (1) standard errors of the best
     U is taken, so thin held-out evidence (few fist minutes: one event = several per minute) leans to the cautious
     side, the top priority, while a large held-out fold takes the FIRE of the best U. The standard error counts the
     presses as binomial and every movement kind's false events as Poisson, a kind with no event as one event
     (it is not known to be zero). BACKTEST_SE=0: the FIRE of the best U.
  2. every model is replayed again under band changes (tap_f1_augment.stress: placement = gain + tilt + contact
     noise, power-grid hum in each zone, band rotation; BACKTEST_STRESS_TOP=N: only the N best clean models), and the
     FIRE of step 1 is taken on the mean of U over clean, placement, hum (averaged over the zones) and rotation.
  3. the model with the best of that U wins; the models within BACKTEST_SE standard errors of it are as good (the
     held-out fold cannot tell them apart), and among them XGBoost goes first (BACKTEST_PREFER: it did better on the
     device; empty = no preference), then the smallest model (flash, cycles).

    python backtest_tap_f1.py [TRAIN_FOLDER] [--data DATA/DATA_TAP_F1] [--workers N]
    -> TRAIN_FOLDER/backtest.md, backtest.json, backtest_choice.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture")]
import evaluate_tap_f1 as EV  # noqa: E402
import tap_gestures as TG  # noqa: E402  (host twin of the firmware tap logic)

RULE = os.environ.get("BACKTEST_RULE", "u")   # u: the best U; budget: the most taps under BACKTEST_BUDGET false taps
BUDGET = float(os.environ.get("BACKTEST_BUDGET", "1.0"))  # per minute: mean over the movement kinds, fist/finger/hand x2
if RULE not in ("u", "budget"):
    raise SystemExit(f"BACKTEST_RULE={RULE!r}: u or budget")
FIRE_MIN = float(os.environ.get("BACKTEST_FIRE_MIN", "0.25" if RULE == "budget" else "0.60"))
FIRE_MAX = float(os.environ.get("BACKTEST_FIRE_MAX", "0.95"))  # 1.00: q 20, p >= 0.975 (models trained on the golden
                                       # labels score taps higher, research/gesture/TAP_GOLDEN_RECIPE.md)
FIRES = tuple(range(max(2, int(round(FIRE_MIN * 20))), min(20, int(round(FIRE_MAX * 20))) + 1))   # Q20 FIRE_MIN..FIRE_MAX
SECOND_BELOW_FIRE = 3                  # SECOND = FIRE - 0.15 (TAP_GESTURES.md: 0.90 / 0.75)
DIP, MIN_GAP_MS, WINDOW_MS, LOCKOUT_MS = 4, 150.0, 400.0, 300.0
CONFIRM_RUNS = int(os.environ.get("BACKTEST_CONFIRM_RUNS", "4"))   # TG_CONFIRM_RUNS: model runs in a row at / above
                                       # the threshold before a tap counts (4: ~18 ms of signal; 1: one run). In runs, not
                                       # ms: the 13 ms hold of 2026-11-30 never completed on the device
HOLD = os.environ.get("BACKTEST_HOLD", "device")   # device: the hold lasts as long as on the device. The device runs the
                                       # model DEVICE_RUNS_PER_S times a second; a recording lost ~20% of its rows over
                                       # BLE (median 174 of ~215-225 rows/s, 2026-12-01), so CONFIRM_RUNS of its rows last
                                       # longer than CONFIRM_RUNS device runs: the replay holds round(CONFIRM_RUNS x the
                                       # recording's rows/s / DEVICE_RUNS_PER_S) rows (1..CONFIRM_RUNS). rows: CONFIRM_RUNS rows
DEVICE_RUNS_PER_S = float(os.environ.get("BACKTEST_DEVICE_RUNS_PER_S", "225"))   # MODEL_EXECUTION_PERIOD_US 4444
if HOLD not in ("device", "rows"):
    raise SystemExit(f"BACKTEST_HOLD={HOLD!r}: device or rows")
LAMBDA = float(os.environ.get("BACKTEST_LAMBDA", "2.0"))
KIND_WEIGHT = dict(fist=2.0, finger=2.0, hand=2.0, wrist=1.0, arm=1.0, band=1.0, nothing=1.0)   # hand: tap on hand
# Tap-like movement (2026-12-01): in the TAP recordings that follow their metronome, jolts with the tap signature
# (contact gate + EMG ch1 >= 2 dB) under no pointer press and off the beat (claude_labeling/tap_signal.py, J.beat ==
# "off"): movement that looks like a tap, the kind the device clicked on (live fists scored 1.00 like taps). The share
# of them that get a click (-100..+150 ms), at TAPLIKE_PER_MIN of them a minute (the pace of the scripted movement
# recordings, 60 bpm), is added to the movement kinds' mean false rate with weight TAPLIKE_WEIGHT out of their
# weights (10): U = taps - LAMBDA x (mean false rate + TAPLIKE_WEIGHT / 10 x tap-like per minute). Added, not one more
# kind in the mean, so it does not dilute fist / finger / tap on hand. 0: reported, not counted.
TAPLIKE_PER_MIN = 60.0
TAPLIKE_WEIGHT = float(os.environ.get("BACKTEST_TAPLIKE_WEIGHT", "2.0"))
TAPLIKE_WIN = (-100.0, 150.0)
KIND_WEIGHT_SUM = sum(KIND_WEIGHT.values())
STRESS_TOP = os.environ.get("BACKTEST_STRESS_TOP", "all")    # models replayed under band changes: all, or the N best
SE_RULE = float(os.environ.get("BACKTEST_SE", "1.0"))         # FIRE and model: within this many SE of the best U
PREFER = os.environ.get("BACKTEST_PREFER", "XGBoost")          # model type first among the models as good as the best
TAP_KINDS = ("normal", "soft", "fast240", "slowpinch", "double_1st", "double_2nd")
MODE = os.environ.get("BACKTEST_MODE", "hid")   # hid: model_execution.c as it is; deferred: TAP / DOUBLE_TAP exclusive
WARMUP_MS = 1100.0                     # GESTURE_WARMUP_MS: the tap rule runs from 1.1 s after the stream (re)start
if MODE not in ("hid", "deferred"):
    raise SystemExit(f"BACKTEST_MODE={MODE!r}: hid or deferred")
DBL_COL = "Doubles clicked twice" if MODE == "hid" else "Doubles as DOUBLE_TAP"
SGL_COL = "Singles with an extra click" if MODE == "hid" else "Singles as DOUBLE_TAP"


def config(fire, second=None, mode=None, confirm_runs=None):
    hid = (mode or MODE) == "hid"
    return TG.Config(fire=fire, second=max(fire - SECOND_BELOW_FIRE, DIP + 1) if second is None else second, dip=DIP,
                     min_gap_ms=MIN_GAP_MS, window_ms=WINDOW_MS, lockout_ms=LOCKOUT_MS, immediate=hid, chain=hid,
                     confirm_runs=CONFIRM_RUNS if confirm_runs is None else int(confirm_runs))


def levels(p):
    """the Q20 score the firmware gets from <prefix>_probability_q20(): the nearest 0.05, so q >= k exactly when
    p >= (k - 0.5) / 20"""
    return np.clip(np.floor(np.asarray(p, np.float64) * 20.0 + 0.5 + 1e-9), 0, 20).astype(np.int16)


def hold_rows(t):
    """rows of one recording the hold lasts (BACKTEST_HOLD): device: CONFIRM_RUNS device runs in the recording's rows
    (rows/s x CONFIRM_RUNS / DEVICE_RUNS_PER_S, 1..CONFIRM_RUNS); rows: CONFIRM_RUNS"""
    t = np.asarray(t, np.float64)
    if HOLD == "rows" or len(t) < 2 or t[-1] <= t[0]:
        return CONFIRM_RUNS
    rows_s = (len(t) - 1) / ((t[-1] - t[0]) / 1000.0)
    return int(min(CONFIRM_RUNS, max(1, round(CONFIRM_RUNS * rows_s / DEVICE_RUNS_PER_S))))


def clicks(q, t, cfg):
    """click times (ms) of model_execution.c + test_air_touch_models() for one recording's score stream: the rule
    from WARMUP_MS after the first row; one click per TG_TAP / TG_DOUBLE_TAP (hid), deferred: 1 per TAP, 2 per
    DOUBLE_TAP"""
    t = np.asarray(t, np.float64)
    run = (t - t[0]) >= WARMUP_MS if len(t) else np.zeros(0, bool)
    tq = t[run]
    out = []
    for i, e in TG.step_all(np.asarray(q)[run], tq, cfg):
        out += [float(tq[i])] * (1 if (cfg.immediate or e == TG.TAP) else 2)
    return out


# ================================================================================================ one recording
def tap_like(df, folder, name):
    """times (ms from the first row) of the tap-like movement of one TAP recording (tap_signal.py, preset legacy:
    J.beat == "off"), empty for every other recording"""
    if folder != "TAP":
        return np.zeros(0)
    if str(ROOT / "claude_labeling") not in sys.path:
        sys.path.insert(0, str(ROOT / "claude_labeling"))
    import tap_signal as TS
    _, J, _ = TS.label(TS.signals(df), folder, name, "legacy")
    return np.sort(J.t[J.beat == "off"].to_numpy(np.float64)) if len(J) and "beat" in J else np.zeros(0)


def replay(folder, rel, t, ptr, q, fires=FIRES, like=None):
    """counts of one recording for every FIRE: dict fire -> {name: number}. like: tap_like() of the recording"""
    t = np.asarray(t, np.float64); t = t - t[0]
    kind = EV.rec_kind(folder, rel)
    run = t >= WARMUP_MS                       # model_execution.c: no tap rule in the first 1.1 s of the stream
    tq, qq = t[run], np.asarray(q)[run]
    minutes = max(float(t[-1]) - WARMUP_MS, 0.0) / 6e4 if len(t) > 1 else 0.0
    hold = hold_rows(t)
    like = np.zeros(0) if like is None else np.asarray(like, np.float64)
    like = like[(like >= WARMUP_MS + 100.0) & (like <= t[-1] - TAPLIKE_WIN[1])] if len(t) else like[:0]
    out = {}
    if folder in ("TAP", "SWIPE"):
        pr = EV.presses(t, ptr)
        pr = pr[(pr >= WARMUP_MS + EV.HIT_BEFORE_MS) & (pr <= t[-1] - EV.HIT_AFTER_MS)]
        gap = np.diff(np.r_[-1e18, pr])
        kinds = np.array([(("double_2nd" if g < EV.PAIR_MS else "double_1st") if kind == "double" else kind) for g in gap])
    for f in fires:
        cfg = config(f, confirm_runs=hold)
        gestures, _ = TG.simulate(qq, tq, cfg)
        c = {}
        if len(like):                                             # tap-like movement: clicked or not
            ct = np.sort(np.array([g[1] for g in gestures] + [g[2] for g in gestures if g[0] == TG.DOUBLE_TAP
                                                              and not cfg.immediate], np.float64))
            c["n|taplike"] = int(len(like))
            c["hit|taplike"] = int(sum(bool(np.any((ct >= x + TAPLIKE_WIN[0]) & (ct <= x + TAPLIKE_WIN[1]))) for x in like))
        if folder in ("TAP", "SWIPE") and cfg.immediate:          # hid: every gesture is one click
            ot = np.array([g[1] for g in gestures], np.float64)
            dbl_click = np.array([g[0] == TG.DOUBLE_TAP for g in gestures], bool)
            hit, used = EV.match(ot, pr)
            for k in set(kinds):
                c[f"n|{k}"] = int((kinds == k).sum()); c[f"hit|{k}"] = int(hit[kinds == k].sum())
            c["min|taprec"] = minutes; c["extra|taprec"] = int((~used).sum())
            if kind == "double":                       # pairs: both taps clicked (the host forms the double click)
                i1 = [i for i in np.flatnonzero(kinds == "double_1st") if i + 1 < len(pr) and kinds[i + 1] == "double_2nd"]
                c["n|pair"] = len(i1); c["hit|pair"] = int(sum(hit[i] and hit[i + 1] for i in i1))
            elif kind in ("normal", "soft", "slowpinch"):          # single taps with an extra click
                extra = ot[~used & dbl_click]
                c["n|single"] = int(len(pr))
                c["dbl|single"] = int(sum(bool(np.any((extra > a) & (extra <= a + WINDOW_MS + EV.HIT_AFTER_MS)))
                                          for a in pr))
        elif folder in ("TAP", "SWIPE"):
            onsets = np.sort(np.array([g[1] for g in gestures] + [g[2] for g in gestures if g[0] == TG.DOUBLE_TAP]))
            hit, used = EV.match(onsets, pr)
            for k in set(kinds):
                c[f"n|{k}"] = int((kinds == k).sum()); c[f"hit|{k}"] = int(hit[kinds == k].sum())
            c["min|taprec"] = minutes; c["extra|taprec"] = int((~used).sum())
            dbl = [g for g in gestures if g[0] == TG.DOUBLE_TAP]
            if kind == "double":                       # pairs: 1st press + the next press within PAIR_MS
                i1 = np.flatnonzero(kinds == "double_1st")
                pairs = [(pr[i], pr[i + 1]) for i in i1 if i + 1 < len(pr) and kinds[i + 1] == "double_2nd"]
                ok = sum(any(-EV.HIT_BEFORE_MS <= g[1] - a <= EV.HIT_AFTER_MS and
                             -EV.HIT_BEFORE_MS <= g[2] - b <= EV.HIT_AFTER_MS for g in dbl) for a, b in pairs)
                c["n|pair"] = len(pairs); c["hit|pair"] = int(ok)
            elif kind in ("normal", "soft", "slowpinch"):          # single taps that came out as a double
                c["n|single"] = int(len(pr))
                c["dbl|single"] = int(sum(any(-EV.HIT_BEFORE_MS <= g[1] - a <= EV.HIT_AFTER_MS for g in dbl) for a in pr))
        elif kind in EV.NEG_KINDS:
            c[f"min|{kind}"] = minutes
            c[f"false|{kind}"] = len(gestures)
            c[f"falsedbl|{kind}"] = sum(g[0] == TG.DOUBLE_TAP for g in gestures)
        out[f] = c
    return out


def add(total, part):
    for f, c in part.items():
        d = total.setdefault(f, {})
        for k, v in c.items():
            d[k] = d.get(k, 0) + v
    return total


def summarize(c):
    """metrics of one model at one FIRE from summed counts"""
    g = lambda k: c.get(k, 0)
    tap_n = sum(g(f"n|{k}") for k in TAP_KINDS)
    m = dict(taps=sum(g(f"hit|{k}") for k in TAP_KINDS) / max(tap_n, 1), presses=int(tap_n))
    for k in TAP_KINDS + ("swipe",):
        m[k] = g(f"hit|{k}") / max(g(f"n|{k}"), 1)
    m["double_pairs"] = g("hit|pair") / max(g("n|pair"), 1)
    m["single_as_double"] = g("dbl|single") / max(g("n|single"), 1)
    mins = sum(g(f"min|{k}") for k in EV.NEG_KINDS)
    m["false_pm"] = sum(g(f"false|{k}") for k in EV.NEG_KINDS) / max(mins, 1e-9)
    m["extra_taprec_pm"] = g("extra|taprec") / max(g("min|taprec"), 1e-9)   # clicks no press explains, tap recordings
    m["false_double_pm"] = sum(g(f"falsedbl|{k}") for k in EV.NEG_KINDS) / max(mins, 1e-9)
    for k in EV.NEG_KINDS:
        m[f"false_{k}_pm"] = g(f"false|{k}") / max(g(f"min|{k}"), 1e-9)
    m["taplike_n"] = int(g("n|taplike"))                            # tap-like movement: the share clicked, and
    m["taplike"] = g("hit|taplike") / max(g("n|taplike"), 1)       # at TAPLIKE_PER_MIN movements a minute
    m["false_taplike_pm"] = TAPLIKE_PER_MIN * m["taplike"]
    seen = [k for k in EV.NEG_KINDS if g(f"min|{k}") > 0]          # every movement kind counts by its weight, not
    m["false_weighted_pm"] = (sum(KIND_WEIGHT[k] * m[f"false_{k}_pm"] for k in seen) /   # by how long it was recorded
                              max(sum(KIND_WEIGHT[k] for k in seen), 1e-9))
    w_like = TAPLIKE_WEIGHT / KIND_WEIGHT_SUM if g("n|taplike") > 0 else 0.0
    m["taplike_term"] = w_like * m["false_taplike_pm"]              # added to the false rate in U
    m["minutes_no_tap"] = mins
    m["double_pairs_n"] = int(g("n|pair")); m["singles_n"] = int(g("n|single"))
    for k in ("fist", "finger", "hand"):
        m[f"minutes_{k}"] = g(f"min|{k}")
    m["U"] = 100.0 * m["taps"] - LAMBDA * (m["false_weighted_pm"] + m["taplike_term"])
    hits = sum(g(f"hit|{k}") for k in TAP_KINDS)
    pt = (hits + 1.0) / (tap_n + 2.0)                                  # binomial presses (add-one: never 0 or 1)
    var_taps = 1e4 * pt * (1.0 - pt) / max(tap_n, 1)
    w_all = max(sum(KIND_WEIGHT[k] for k in seen), 1e-9)               # Poisson false events, >= 1 event per kind
    var_false = sum((KIND_WEIGHT[k] / w_all) ** 2 * max(g(f"false|{k}"), 1) / g(f"min|{k}") ** 2 for k in seen)
    var_like = 0.0
    if w_like > 0:                                                     # binomial share (add-one), at TAPLIKE_PER_MIN
        n_l = g("n|taplike"); pl = (g("hit|taplike") + 1.0) / (n_l + 2.0)
        var_like = (w_like * TAPLIKE_PER_MIN) ** 2 * pl * (1.0 - pl) / max(n_l, 1)
    m["U_se"] = float(np.sqrt(var_taps + LAMBDA ** 2 * (var_false + var_like)))
    m["taps_se"] = float(np.sqrt(var_taps) / 100.0)                   # of the share of presses
    m["false_se"] = float(np.sqrt(var_false))                          # of false_weighted_pm
    return m


def pick_fire_budget(curve, se_rule=None, budget=None):
    """(chosen FIRE, how the budget is met): 2 = the lowest FIRE (the most taps) whose false taps + se_rule standard
    errors stay under the budget per minute; 1 = none does, the lowest whose false taps alone do; 0 = not even that:
    the FIRE of the best U (a model that never fires has no false taps, so 'the fewest false taps' would pick it)"""
    se_rule = SE_RULE if se_rule is None else se_rule
    budget = BUDGET if budget is None else budget
    fal = lambda f: curve[f].get("false", curve[f].get("false_weighted_pm"))
    for tier, margin in ((2, se_rule), (1, 0.0)):
        ok = [f for f in curve if fal(f) + margin * curve[f]["false_se"] <= budget + 1e-12]
        if ok:
            return min(ok), tier
    return max(curve, key=lambda f: (round(curve[f]["U"], 9), f)), 0


def pick_fire(curve, se_rule=None):
    """(chosen FIRE, FIRE of the best U): the highest FIRE whose U is within se_rule standard errors of the best U"""
    se_rule = SE_RULE if se_rule is None else se_rule
    top = max(curve, key=lambda f: (round(curve[f]["U"], 9), f))
    bar = curve[top]["U"] - se_rule * curve[top]["U_se"] - 1e-9
    return max(f for f in curve if curve[f]["U"] >= bar), top


# ================================================================================================ models
def load_models(train_folder):
    import joblib
    models = []
    for p in sorted(Path(train_folder).glob("*_model.pkl")):
        info_p = p.with_name(p.name.replace("_model.pkl", "_info.json"))
        info = json.loads(info_p.read_text()) if info_p.exists() else {}
        h = p.with_name(p.name.replace("_model.pkl", "_model.h"))
        models.append(dict(tag=p.name.replace("_model.pkl", ""), container=joblib.load(p), info=info,
                           header=str(h) if h.exists() else None, bytes=info.get("model_size_bytes")))
    if not models:
        raise SystemExit(f"no *_model.pkl in {train_folder}")
    return models


def schema_names(train_folder, models):
    sp = Path(models[0]["info"].get("schema_file") or "")
    sp = sp if sp.is_file() else Path(train_folder) / "TAP_feature_schema.json"
    return list(json.loads(sp.read_text())["feature_names"])


def test_files(data, fold, roadmap):
    from fold_split import load_roadmap
    client = load_roadmap(roadmap, ROOT / "DATA")
    files = [p for p in sorted(Path(data).rglob("*.csv")) if not any(x.startswith("_") for x in p.relative_to(data).parts[:-1])]
    out = []
    for p in files:
        info = client.get_file_info(p, "DATA_TAP")
        if info.fold_id == int(fold) and not info.exclude_from_training:
            out.append(p)
    return out


# ------------------------------------------------------------------ workers (module level: picklable)
_W = {}


def _init(train_folder, names, fires):
    _W["models"] = load_models(train_folder)
    _W["names"] = names
    _W["fires"] = fires


def _like_of(folder, name):
    """tap-like movement of a held-out recording, from its raw source (the training data's rows are the same rows)"""
    if folder != "TAP":
        return np.zeros(0)
    import build_tap_f1_dataset as BUILD
    return tap_like(pd.read_csv(BUILD._source(f"DATA_TAP/{folder}/{name}"), low_memory=False), folder, name)


def _nominal_job(path):
    p = Path(path)
    df = pd.read_csv(p, usecols=_W["names"] + ["timestamp", "PointerState"])
    X = df[_W["names"]].to_numpy(np.float32)
    t = df["timestamp"].to_numpy(np.float64); ptr = df["PointerState"].to_numpy() > 0
    like = _like_of(p.parent.name, p.name)
    return [replay(p.parent.name, p.name, t, ptr, levels(EV._predict(m["container"], X)), _W["fires"], like)
            for m in _W["models"]]


def _stress_job(job):
    """one held-out recording under every band change (read once), scored by the picked models at every FIRE:
    {kind: [counts per pick]}"""
    import build_tap_f1_dataset as BUILD
    import tap_f1_augment as AUG
    import tap_f1_features as F
    rel, picks = job                          # picks: [model index]
    src = BUILD._source(rel)
    df = pd.read_csv(src, low_memory=False)
    raw_cols = [c for c in df.columns if c.startswith("p_core->")]
    B0 = df[raw_cols].to_numpy(np.float32)
    idx = AUG.indices(raw_cols)
    fr = None
    if F.needs_lite(_W["names"]):
        lp = BUILD._source(rel.replace("DATA_TAP/", "DATA_TAP_LEAN8/", 1))
        fr = pd.read_csv(lp, usecols=["lean8_frames"]).lean8_frames.to_numpy()
    fm = F.FeatureMaker(raw_cols + (F.LITE_COLUMNS if fr is not None else []), _W["names"])
    t = df["Timestamp"].to_numpy(np.float64); ptr = df["PointerState"].to_numpy() > 0
    like = tap_like(df, src.parent.name, src.name)
    out = {}
    for kind in AUG.STRESS_KINDS:
        B = AUG.apply(B0, raw_cols, AUG.stress(Path(rel).name, kind), idx)
        if fr is not None:
            B = np.hstack([B, F.lite_rows(B, raw_cols, fr)])
        X = fm(B)
        out[kind] = [replay(src.parent.name, src.name, t, ptr, levels(EV._predict(_W["models"][i]["container"], X)),
                            _W["fires"], like) for i in picks]
    return out


def _ctx():
    import multiprocessing as mp
    return mp.get_context("forkserver") if "forkserver" in mp.get_all_start_methods() else None


# ================================================================================================ the back test
def backtest(train_folder, data=ROOT / "DATA" / "DATA_TAP_F1", fold=0, roadmap=ROOT / "DATA" / "fold_roadmap_files.json",
             workers=None, stress_top=STRESS_TOP, log=print):
    t0 = time.time()
    train_folder, data = Path(train_folder), Path(data)
    workers = int(workers or os.environ.get("TAP_F1_WORKERS") or max(1, (os.cpu_count() or 2) - 1))
    models = load_models(train_folder)
    names = schema_names(train_folder, models)
    files = test_files(data, fold, roadmap)
    log(f"[backtest] {len(models)} models x {len(files)} held-out recordings (fold {fold}), FIRE "
        f"{FIRES[0] / 20:.2f}..{FIRES[-1] / 20:.2f}, LAMBDA {LAMBDA:g}, {SE_RULE:g} SE rule")
    totals = [dict() for _ in models]
    with ProcessPoolExecutor(workers, mp_context=_ctx(), initializer=_init, initargs=(str(train_folder), names, FIRES)) as ex:
        for i, parts in enumerate(ex.map(_nominal_job, [str(p) for p in files], chunksize=4), 1):
            for tot, part in zip(totals, parts):
                add(tot, part)
            if i % 200 == 0:
                log(f"  {i}/{len(files)} recordings, {time.time() - t0:.0f} s")
    res = []
    for m, tot in zip(models, totals):
        curve = {f: summarize(tot.get(f, {})) for f in FIRES}
        res.append(dict(tag=m["tag"], model_type=m["info"].get("model_type"), bytes=m["bytes"], header=m["header"],
                        curve=curve, counts=tot, stress={}, robust=None))
    order = sorted(range(len(res)), key=lambda i: (-max(c["U"] for c in res[i]["curve"].values()), res[i]["bytes"] or 1e12))
    # ---- band changes: every FIRE of the models with a header (BACKTEST_STRESS_TOP: only the N best clean ones)
    top = [i for i in order if res[i]["header"]][:len(res) if stress_top in (None, "all") else max(0, int(stress_top))]
    if top:
        import tap_f1_augment as AUG
        rels = [f"DATA_TAP/{p.parent.name}/{p.name}" for p in files]
        log(f"[backtest] band changes for {len(top)} models: {', '.join(AUG.STRESS_KINDS)}")
        tot = {kind: [dict() for _ in top] for kind in AUG.STRESS_KINDS}
        with ProcessPoolExecutor(workers, mp_context=_ctx(), initializer=_init,
                                 initargs=(str(train_folder), names, FIRES)) as ex:
            for j, parts in enumerate(ex.map(_stress_job, [(rel, top) for rel in rels], chunksize=4), 1):
                for kind, per_model in parts.items():
                    for k, part in enumerate(per_model):
                        add(tot[kind][k], part)
                if j % 200 == 0:
                    log(f"  {j}/{len(rels)} recordings, {time.time() - t0:.0f} s")
        for k, i in enumerate(top):
            r = res[i]
            sc = {kind: {f: summarize(tot[kind][k].get(f, {})) for f in FIRES} for kind in AUG.STRESS_KINDS}
            hum = [kind for kind in AUG.STRESS_KINDS if kind.startswith("hum")]
            mean = lambda f, key: float(np.mean([r["curve"][f][key], sc["placement"][f][key],
                                                 np.mean([sc[h][f][key] for h in hum]), sc["rotation"][f][key]]))
            r["robust"] = {f: dict(U=mean(f, "U"), U_se=mean(f, "U_se"), taps=mean(f, "taps"),
                                   taps_se=mean(f, "taps_se"), false=mean(f, "false_weighted_pm"),
                                   false_se=mean(f, "false_se")) for f in FIRES}
            r["stress_curve"] = sc
    for r in res:
        c = r["robust"] or r["curve"]
        if RULE == "budget":         # FIRE: the most taps with false taps (+ SE_RULE SE) under BUDGET, band changes in
            r["fire"], r["meets"] = pick_fire_budget(c)
            r["fire_best_u"] = max(c, key=lambda f: (round(c[f]["U"], 9), f))
            r["taps_sel"] = float(c[r["fire"]]["taps"])
            r["false_sel"] = float(c[r["fire"]].get("false", c[r["fire"]].get("false_weighted_pm")))
        else:                        # FIRE: the highest within SE_RULE standard errors of the best (robust) U
            r["fire"], r["fire_best_u"] = pick_fire(c)
        r["second"] = config(r["fire"]).second
        r["nominal"] = r["curve"][r["fire"]]
        if r["robust"]:
            r["stress"] = {kind: c[r["fire"]] for kind, c in r.pop("stress_curve").items()}
            r["U_final"], r["U_best"] = r["robust"][r["fire"]]["U"], r["robust"][r["fire_best_u"]]["U"]
        else:
            r["U_final"], r["U_best"] = None, r["curve"][r["fire_best_u"]]["U"]
    # ---- model: the best U with band changes; the models within SE_RULE standard errors of it are as good (the
    # held-out fold cannot tell them apart): XGBoost first (BACKTEST_PREFER, it did better on the device), then the
    # smallest (flash, cycles)
    cands = [r for r in res if r["robust"]] or [r for r in res if r["header"]] or res
    if RULE == "budget":             # model: the most taps under the budget; the ones within SE_RULE SE are as good
        u_at = lambda r: (r["robust"] or r["curve"])[r["fire"]]["U"]
        key = lambda r: (r["meets"], r["taps_sel"] if r["meets"] else u_at(r), -(r["bytes"] or 1e12))
        lead = max(cands, key=key)
        se = (lead["robust"] or lead["curve"])[lead["fire"]]["taps_se"]
        near = ([r for r in cands if r["meets"] == lead["meets"] and r["taps_sel"] >= lead["taps_sel"] - SE_RULE * se - 1e-9]
                if lead["meets"] else [lead])
        win = min(near, key=lambda r: (bool(PREFER) and r["model_type"] != PREFER, r["bytes"] or 1e12, -r["taps_sel"]))
    else:
        lead = max(cands, key=lambda r: (r["U_best"], -(r["bytes"] or 1e12)))
        se = (lead["robust"] or lead["curve"])[lead["fire_best_u"]]["U_se"]
        near = [r for r in cands if r["U_best"] >= lead["U_best"] - SE_RULE * se - 1e-9]
        win = min(near, key=lambda r: (bool(PREFER) and r["model_type"] != PREFER, r["bytes"] or 1e12,
                                       -r["U_best"]))
    for r in res:
        r["tie"] = r in near
    choice = dict(model=win["tag"], header=win["header"], fire_q20=int(win["fire"]), second_q20=int(win["second"]),
                  dip_q20=DIP, min_gap_ms=MIN_GAP_MS, window_ms=WINDOW_MS, lockout_ms=LOCKOUT_MS, confirm_runs=CONFIRM_RUNS,
                  hold=HOLD, device_runs_per_s=DEVICE_RUNS_PER_S, taplike_weight=TAPLIKE_WEIGHT, lambda_=LAMBDA,
                  se_rule=SE_RULE, prefer=PREFER, fire_best_u_q20=int(win["fire_best_u"]), U_best=win["U_best"],
                  mode=MODE, warmup_ms=WARMUP_MS, q20="nearest", rule=RULE, budget=BUDGET,
                  fire_min=FIRES[0] / 20, meets_budget=win.get("meets"),
                  nominal=win["nominal"], stress=win["stress"], U_final=win["U_final"], fold=int(fold),
                  recordings=len(files))
    (train_folder / "backtest_choice.json").write_text(json.dumps(choice, indent=1, default=float))
    (train_folder / "backtest.json").write_text(json.dumps(dict(choice=choice, models=res), indent=1, default=float))
    (train_folder / "backtest.md").write_text(report(res, win, len(files), fold))
    log(f"[backtest] chosen {win['tag']}: FIRE {win['fire'] / 20:.2f} / SECOND {win['second'] / 20:.2f} held "
        f"{CONFIRM_RUNS} run{'s' if CONFIRM_RUNS > 1 else ''}, taps "
        f"{100 * win['nominal']['taps']:.1f}%, false {win['nominal']['false_pm']:.2f}/min "
        f"(fist {win['nominal']['false_fist_pm']:.2f}, finger {win['nominal']['false_finger_pm']:.2f}, tap on hand "
        f"{win['nominal']['false_hand_pm']:.2f}), tap-like movement clicked {100 * win['nominal']['taplike']:.1f}% of "
        f"{win['nominal']['taplike_n']} in {time.time() - t0:.0f} s")
    return choice


def report(res, win, n_files, fold):
    p = lambda v: f"{100 * v:.1f}%"
    f2 = lambda v: f"{v:.2f}"
    n0 = win["nominal"]
    md = [f"# TAP back test: held-out fold {fold}, {n_files} recordings", "",
          "Every row scored, then what the firmware runs (model_execution.c + tap_gestures.h): q = the model's "
          "nearest-0.05 Q20 (FIRE 0.70 fires from p >= 0.675), the tap rule from 1.1 s after the stream start, "
          + (f"a tap once q has been >= FIRE on {CONFIRM_RUNS} model runs in a row (TG_CONFIRM_RUNS, no clock; "
             + (f"replayed as long as on the device: {CONFIRM_RUNS} of its {DEVICE_RUNS_PER_S:g} runs a second are "
                f"round({CONFIRM_RUNS} x rows/s / {DEVICE_RUNS_PER_S:g}) rows of a recording that lost rows over BLE), "
                if HOLD == "device" else f"{CONFIRM_RUNS} recorded rows), ")
             if CONFIRM_RUNS > 1 else "FIRE rising edge (one run), ")
          + "150 ms refractory, the next tap 150..400 ms later after a dip below 0.20 with "
          + (f"q >= SECOND (FIRE - 0.15) held {CONFIRM_RUNS} runs too; " if CONFIRM_RUNS > 1 else "q >= SECOND (FIRE - 0.15); ")
          + ("HID clicks (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1): one click per tap at once. "
             if MODE == "hid" else "deferred (TAP when the window closes, DOUBLE_TAP at the 2nd tap, 300 ms lockout). ")
          + f"taps = pointer presses matched by a {'click' if MODE == 'hid' else 'tap onset'} -100..+250 ms; false = "
          f"{'clicks' if MODE == 'hid' else 'TAP / DOUBLE_TAP events'} per minute of the no-tap recordings. "
          f"Tap-like = jolts with the tap signature under no pointer press, off the beat, in the TAP recordings that "
          f"follow their metronome (claude_labeling/tap_signal.py J.beat off): the share that got a click "
          f"{TAPLIKE_WIN[0]:+.0f}..{TAPLIKE_WIN[1]:+.0f} ms"
          + (f", at {TAPLIKE_PER_MIN:g} of them a minute (the scripted recordings' pace) added to the false rate with "
             f"weight {TAPLIKE_WEIGHT:g} of {KIND_WEIGHT_SUM:g}. " if TAPLIKE_WEIGHT > 0 else " (reported, not counted). ")
          + f"U = taps (%) - {LAMBDA:g} x (the mean false rate over the "
          f"movement kinds, fist, finger and tap on hand counting twice"
          + (f", + {TAPLIKE_WEIGHT:g} / {KIND_WEIGHT_SUM:g} x tap-like per minute" if TAPLIKE_WEIGHT > 0 else "")
          + "); U with band changes = the mean of U over clean, placement, hum (mean of the zones) and rotation. "
          + (f"Rule `budget`: FIRE per model ({FIRES[0] / 20:.2f}..{FIRES[-1] / 20:.2f}) is the lowest whose false taps with band "
             f"changes (the mean over clean, placement, hum and rotation; per minute, the mean over the movement kinds, "
             f"fist, finger and tap on hand twice) + {SE_RULE:g} standard error stay under {BUDGET:g} per minute. Model: the most "
             f"taps with band changes there; the models within {SE_RULE:g} standard error of it (*) are as good, "
             if RULE == "budget" else
             f"FIRE per model: the highest whose U with band changes is within {SE_RULE:g} standard error(s) of its "
             f"best (thin evidence leans to fewer false taps). Model: the best U with band changes; the models within "
             f"{SE_RULE:g} standard error(s) of it (*) are as good, ")
          + f"{PREFER + ' first, then ' if PREFER else ''}the smallest.", "",
          f"**Chosen: `{win['tag']}` ({win['model_type']}, {win['bytes']} bytes), FIRE {win['fire'] / 20:.2f}, SECOND "
          f"{win['second'] / 20:.2f}.** Taps {p(n0['taps'])}, false {f2(n0['false_pm'])}/min (fist "
          f"{f2(n0['false_fist_pm'])}, finger {f2(n0['false_finger_pm'])}, tap on hand {f2(n0['false_hand_pm'])}).", "",
          f"Held-out exposure: {n0['presses']} tap presses, {n0['double_pairs_n']} double-tap pairs, {n0['singles_n']} "
          f"single taps, {n0['minutes_no_tap']:.1f} minutes of no-tap recordings (fist {n0['minutes_fist']:.1f}, finger "
          f"{n0['minutes_finger']:.1f}, tap on hand {n0['minutes_hand']:.1f}); one false event in the fist recordings is "
          f"{1 / max(n0['minutes_fist'], 1e-9):.2f} per minute; {n0['taplike_n']} tap-like movements.", "",
          f"| Model | Type | Bytes | FIRE | U | Taps | Soft | 240 bpm | {DBL_COL} | {SGL_COL} | "
          "False/min | Fist/min | Finger/min | Tap on hand/min | Tap-like clicked | Wrist/min | Arm/min | Band/min | "
          "U with band changes | Best of it (FIRE) |" + (" Taps / false with band changes |" if RULE == "budget" else ""),
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if RULE == "budget" else "")]
    ranked = (sorted(res, key=lambda r: (not r.get("meets"), -(r.get("taps_sel") or 0), r["bytes"] or 1e12))
              if RULE == "budget" else sorted(res, key=lambda r: (-r["U_best"], r["bytes"] or 1e12)))
    for r in ranked:
        n = r["nominal"]
        name = f"**{r['tag']}**" if r is win else r["tag"]
        md.append(f"| {name}{' *' if r.get('tie') else ''} | {r['model_type']} | {r['bytes']} | {r['fire'] / 20:.2f} | "
                  f"{n['U']:.1f} | {p(n['taps'])} | {p(n['soft'])} | {p(n['fast240'])} | {p(n['double_pairs'])} | "
                  f"{p(n['single_as_double'])} | {f2(n['false_pm'])} | {f2(n['false_fist_pm'])} | "
                  f"{f2(n['false_finger_pm'])} | {f2(n['false_hand_pm'])} | {p(n['taplike'])} | "
                  f"{f2(n['false_wrist_pm'])} | {f2(n['false_arm_pm'])} | "
                  f"{f2(n['false_band_pm'])} | {'' if r['U_final'] is None else f'{r_final(r):.1f}'} | "
                  f"{r['U_best']:.1f} ({r['fire_best_u'] / 20:.2f}) |"
                  + (f" {p(r['taps_sel'])} / {f2(r['false_sel'])}"
                     f"{({2: '', 1: ' (no margin)'}).get(r.get('meets'), ' (over)')} |"
                     if RULE == "budget" else ""))
    rb = win["robust"]
    md += ["", "Chosen model, every FIRE (SECOND = FIRE - 0.15; +- one standard error):", "",
           f"| FIRE | U | Taps | {DBL_COL} | {SGL_COL} | False/min | Fist/min | Finger/min | Tap on hand/min | "
           f"Tap-like clicked | {'Next-tap clicks' if MODE == 'hid' else 'False DOUBLE_TAP'}/min | Clicks no press "
           f"explains in tap recordings/min | U with band changes |"
           + (" Taps / false with band changes |" if RULE == "budget" and rb else ""),
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if RULE == "budget" and rb else "")]
    for f in FIRES:
        n = win["curve"][f]
        mark = " (chosen)" if f == win["fire"] else " (best)" if f == win["fire_best_u"] else ""
        md.append(f"| {f / 20:.2f}{mark} | {n['U']:.1f} +- {n['U_se']:.1f} | {p(n['taps'])} | {p(n['double_pairs'])} | "
                  f"{p(n['single_as_double'])} | {f2(n['false_pm'])} | {f2(n['false_fist_pm'])} | "
                  f"{f2(n['false_finger_pm'])} | {f2(n['false_hand_pm'])} | {p(n['taplike'])} | "
                  f"{f2(n['false_double_pm'])} | "
                  f"{f2(n.get('extra_taprec_pm', 0.0))} | "
                  f"{robust_cell(rb, f)} |"
                  + (f" {p(rb[f]['taps'])} / {f2(rb[f]['false'])} +- {f2(rb[f]['false_se'])} |"
                     if RULE == "budget" and rb else ""))
    shown = [r for r in ranked if r["stress"]][:4]
    shown += [win] if win["stress"] and win not in shown else []
    if shown:
        md += ["", "Band changes (tap_f1_augment.stress, each held-out recording its own random draw), at each model's "
               "FIRE, the best models:", "",
               "| Model | Change | U | Taps | False/min | Fist/min | Finger/min | Tap on hand/min | Tap-like clicked |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in shown:
            for k, n in [("clean", r["nominal"])] + list(r["stress"].items()):
                md.append(f"| {r['tag']} | {k} | {n['U']:.1f} | {p(n['taps'])} | {f2(n['false_pm'])} | "
                          f"{f2(n['false_fist_pm'])} | {f2(n['false_finger_pm'])} | {f2(n['false_hand_pm'])} | "
                          f"{p(n.get('taplike', 0.0))} |")
    return "\n".join(md) + "\n"


def r_final(r):
    return r["U_final"]


def robust_cell(rb, f):
    return "" if not rb else f"{rb[f]['U']:.1f} +- {rb[f]['U_se']:.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_folder", nargs="?", default="TAP_MODELS_F1_FILEFOLDS")
    ap.add_argument("--data", type=Path, default=ROOT / "DATA" / "DATA_TAP_F1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--roadmap", type=Path, default=ROOT / "DATA" / "fold_roadmap_files.json")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--stress-top", default=STRESS_TOP, help="models replayed under band changes: all (default), or "
                    "the N best clean ones (0: none)")
    a = ap.parse_args(argv)
    backtest(a.train_folder, a.data, a.fold, a.roadmap, a.workers, a.stress_top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
