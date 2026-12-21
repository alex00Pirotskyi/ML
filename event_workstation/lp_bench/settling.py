"""Separate the tree, filter and handler delays on controlled PSD ramps."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import activity_replay
from .events import compile_handler
from .paired import models, predict, V5, V6, REFERENCE


def probe(header, folder):
    """Use the regular replay harness with a private copy of the pinned adapter."""
    from hashlib import sha256
    if sha256(header.read_bytes()).hexdigest() not in (V5, V6):
        raise ValueError("Header differs from the pinned comparison")
    src = header.read_text()
    hook = "out[channel] = lp_activity_level("
    if src.count(hook) != 1:
        raise ValueError("Missing local score")
    src = src.replace(hook, "pre[channel] = out[channel];\n        " + hook)
    src = src.replace("out[channel] = 0.f;", "pre[channel] = out[channel] = 0.f;")
    src = "static float pre[3];\n" + src
    top = src.index("LP_ACTIVITY_FORCE_INLINE void lp_activity_predict_activity(")
    src = src[:top] + src[top:].replace(
        "lp_activity_predict_probabilities(p_core, out);",
        """lp_activity_predict_probabilities(p_core, out);
        for (int c=0; c<3; ++c) {
            out[3+c] = pre[c];
            out[6+c] = lp_activity_default_state.contact[c].filtered;
        }""",1)
    scratch = folder / "instrumented.h"
    scratch.write_text(src)
    # The regular harness has a three-column stride. Construct an isolated
    # module for the wider trace so other calls retain their original ABI.
    import ctypes
    import export_tap_bundle as fw
    from .. import activity_psd as psd
    from ..activity_export import _compile
    fw.stand_ins(folder,fw.core_dims(psd.RAW))
    code = activity_replay.HARNESS.replace("LP_ACTIVITY.h","instrumented.h").replace("out + 3*i","out + 9*i")
    (folder/"test.c").write_text(code)
    _compile(folder, ["-DLEAN_LITE_HOST", "-I.", "-I", str(fw.TEMPLATES), "-shared", "-fPIC",
                      "test.c", "-o", "trace.so", "-lm"])
    fn = ctypes.CDLL(str(folder/"trace.so")).replay
    fn.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
                   np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    fn.restype = None
    return fn


def ramp(db, duration, seed):
    t = np.arange(-4000, 1500, 20)
    raw = np.random.default_rng(seed).integers(160,240,size=(len(t),3,5),dtype=np.uint16)
    gain_db = np.interp(t, [-2150,-1950,-1,duration], [0,db,db,0])
    power = np.expm1(raw[:,:,1:] * (np.log(10.)/10000.))
    raw[:,:,1:] = np.rint(10000.*np.log10(1+power*10**(gain_db[:,None,None]/10.)))
    return t, raw


def settling(root, v5, handler):
    normal = models(root, v5)
    rows = []
    for name, header in (("V5",v5),("V6",REFERENCE)):
        folder = root / (name+"-probe")
        folder.mkdir()
        fn = probe(header, folder)
        for db in (8,10,12):
            for duration in (0,100,200,400):
                for seed in range(16):
                    t, raw = ramp(db, duration, seed)
                    trace = np.empty((len(raw),3,3),np.float32)
                    fn(len(raw),raw,trace)
                    q = (100*trace).astype(np.int8)
                    np.testing.assert_array_equal(q[:,0],predict(normal[name],raw))
                    values = np.zeros((len(q)*3,4),np.int8)
                    values[:,:3] = np.repeat(q[:,0],3,axis=0)
                    trigger = int(np.searchsorted(t, -2000))*3
                    pos, _ = handler(values, trigger)
                    record = dict(group=name, rise_db=db, fall_ms=duration, seed=seed,
                                  up_ms=None if pos < 0 else t[0]+pos*(1000./150))
                    for j, label in enumerate(("output","base","filtered")):
                        mid = np.median(q[:,j],axis=1)
                        ix = np.flatnonzero((t>=0)&(mid<30))
                        record[label+"_ms"] = t[ix[0]] if len(ix) else None
                        record[label+"_before"] = np.median(mid[(t<0)&(t>=-200)])
                    rows.append(record)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("handler","v5","output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        results = settling(Path(temp), args.v5, compile_handler(args.handler))
    results.to_csv(args.output,index=False)
    print(results.groupby(["group","rise_db","fall_ms"]).median().round(1).to_string())
