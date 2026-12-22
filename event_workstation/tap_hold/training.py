"""A separate conditional classifier. It cannot start a gesture or relabel activity."""

import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache

import numpy as np
from lightgbm import LGBMClassifier

from . import ROOT
from .bench import WEIGHTS
from ..activity_export import _compile
from ..activity_v8 import encoder, models, SEED
from ..activity_v8.trees import evaluate


def features():
    core = encoder.kernel(False).split("/* Electrode-local")[0].replace("lp_psd_db", "th_db")
    return core + (ROOT / "features.h").read_text()


@lru_cache(None)
def extractor():
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "encode.c").write_text(features() + """
void encode(int n,const uint16_t *x,const uint32_t *t,int start,uint32_t down,float *out){
    tap_hold_state s;
    tap_hold_reset(&s);
    for(int i=0;i<n;i++){
        if(i==start)tap_hold_begin(&s,down);
        th_features(&s,(const uint16_t (*)[5])(x+15*i),t[i],out+TH_DIM*i);
    }
}
""")
        _compile(p, ["-fPIC", "-shared", "encode.c", "-o", "x.so"])
        f = ctypes.CDLL(str(p / "x.so")).encode
        ptr = lambda d: np.ctypeslib.ndpointer(d, flags="C_CONTIGUOUS")
        f.restype = None
        f.argtypes = [ctypes.c_int, ptr("u2"), ptr("u4"), ctypes.c_int, ctypes.c_uint32, ptr("f4")]
        return f


def extract(tr, a):
    # Recreate idle history causally. Trials end before the next simulated TAP.
    x = np.zeros((len(tr.time), 32), "f4")
    times = np.floor(tr.time).astype("u4")
    raw = a["raw"]
    fn = extractor()
    for b, e, d, j in zip(tr.first, tr.stop, tr.down, tr.record):
        lo = j
        buf = np.zeros((e - lo, 32), "f4")
        fn(len(buf), raw[lo:e], times[lo:e], b - lo, int(d), buf)
        x[b:e] = buf[b - lo :]
    return x


def targets(tr, recovery=False):
    # Mask uncertain transitions. Cross-validation omits all sessions of the test wearer.
    y = np.full(len(tr.time), -1, "i1")
    w = np.zeros(len(y), "f4")
    for i in range(tr.n):
        if tr.group[i] not in WEIGHTS:
            continue
        sl = slice(tr.first[i], tr.stop[i])
        t = tr.time[sl]
        inside = (t >= tr.down[i] + 140) & (t <= tr.up[i] - 85)
        short = recovery and tr.group[i] == "short"
        after = (
            (t >= tr.down[i] + 140) & (t >= tr.up[i] + 70) & (t <= tr.up[i] + (850 if short else 500))
        )
        for label, mask in enumerate([after, inside]):
            if not mask.any():
                continue
            y[sl][mask] = label
            w[sl][mask] = tr.weights[i] * (2 if short else 1) / mask.sum()
    return y, w


def fit(x, y, w, mask):
    use = mask & (y >= 0)
    xx = x[use]
    yy = y[use]
    ww = w[use]
    ww = ww / np.bincount(yy, weights=ww)[yy]
    clf = LGBMClassifier(
        n_estimators=56,
        num_leaves=14,
        max_depth=5,
        min_child_samples=65,
        learning_rate=0.105,
        random_state=SEED,
        deterministic=True,
        n_jobs=1,
        force_col_wise=True,
        verbosity=-1,
        max_bin=127,
    )
    clf.fit(xx, yy, sample_weight=ww / ww.mean())
    nodes = []

    def add(node):
        i = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[i] = [float(np.float32(node["leaf_value"])), 255, 0]
        else:
            cut = np.float32(node["threshold"])
            if float(cut) > node["threshold"]:
                cut = np.nextafter(cut, np.float32(-np.inf))
            add(node["left_child"])
            right = add(node["right_child"])
            nodes[i] = [float(cut), node["split_feature"], right - i]
        return i

    for tree in clf.booster_.dump_model()["tree_info"]:
        add(tree["tree_structure"])
        nodes.append([0.0, 254, 0])
    ref = clf.booster_.predict(xx[:4096], raw_score=True, num_threads=1)
    np.testing.assert_allclose(evaluate(nodes, xx[:4096]), ref, atol=1e-4)
    return nodes


def predict(nodes, x):
    return (models.score(evaluate(nodes, x)) * np.float32(100)).astype("i2")


def crossfit(tr, a, info, progress=print, idle=None, recovery=False):
    x = extract(tr, a)
    y, w = targets(tr, recovery)
    if idle is not None:
        # These are synthetic TAP starts, never per-channel rest or onset labels.
        quiet = extract(idle, a)
        for b, e, d in zip(idle.first, idle.stop, idle.down):
            x[b:e] = quiet[b:e]
            if not recovery:
                continue
            mask = (idle.time[b:e] - d >= 100) & (idle.time[b:e] - d <= 850)
            if mask.any():
                y[b:e][mask] = 0
                w[b:e][mask] = 0.08 / idle.n / mask.sum()
        del quiet
    level = np.zeros(len(y), "i2")
    for fold in models.FOLDS:
        progress("Out-of-fold continuation", fold, 4)
        part = info["fold"] == fold
        nodes = fit(x, y, w, ~part)
        level[part] = predict(nodes, x[part])
    return level, fit(x, y, w, info["fold"] > 0)
