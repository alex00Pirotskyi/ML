"""Reproduce archived intensity stages without changing deployed code."""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import export_tap_bundle as fw

from .. import activity_psd as psd, activity_replay as replay
from ..activity_export import _compile
from .labels import open_cache

HASHES = (
    "c3d845f947c9966400fd21cc8c9ef832a5062af27f0bc4b00714d3706db6ef33",
    "ec5647e13723afcbce983e2b3056fd7f4f76c664d66f264c3531e54a2bed0694",
    "1184f5ec26f8e1509aaeddefe674744b85200e91d50033312bf69687958e7f94",
)
STAGES = (
    "base",
    "valid",
    "filtered",
    "shared",
    "support",
    "with_support",
    "decline_delta",
    "final",
    "percent",
)


def probe(header, root, disable):
    source = "static float base[3],ok[3],shared[3];\n" + header.read_text()
    hook = "out[channel] = lp_activity_level("
    source = source.replace("out[channel] = 0.f;", "base[channel]=ok[channel]=out[channel]=0.f;")
    source = source.replace(hook, "ok[channel]=1.f; base[channel]=out[channel]; " + hook)
    source = source.replace(
        "    lp_activity_pair_step(state, fresh, valid, out);",
        "    for(int i=0;i<3;i++)shared[i]=out[i];\n    lp_activity_pair_step(state, fresh, valid, out);",
    )
    v7 = "lp_activity_pair_step" in source
    if disable:
        source = source.replace("if (out[c] < q->support) out[c] = q->support;", "")
    harness = replay.HARNESS.replace(
        "lp_activity_predict_activity(&core, out + 3*i);",
        """
        float y[3]; lp_activity_predict_activity(&core,y);
        for(int c=0;c<3;c++){
            lp_activity_contact_t *q=&lp_activity_default_state.contact[c];
            float s=SHARED, w=SUPPORT;
            float u=s>w?s:w;
            *out++=base[c]; *out++=ok[c]; *out++=q->filtered; *out++=s;
            *out++=w; *out++=u; *out++=y[c]-u; *out++=y[c]; *out++=(int)(100.f*y[c]);
        }""".replace("SHARED", "shared[c]" if v7 else "y[c]").replace(
            "SUPPORT", "q->support" if v7 and not disable else "0.f"
        ),
    )
    if not v7:
        source = source.replace(",shared[3]", "")
    fw.stand_ins(root, fw.core_dims(psd.RAW))
    (root / "LP_ACTIVITY.h").write_text(source)
    (root / "probe.c").write_text(harness)
    _compile(
        root,
        [
            "-DLEAN_LITE_HOST",
            "-I.",
            "-I",
            str(fw.TEMPLATES),
            "-shared",
            "-fPIC",
            "probe.c",
            "-o",
            "probe.so",
            "-lm",
        ],
    )
    fn = ctypes.CDLL(str(root / "probe.so")).replay
    fn.restype = None
    fn.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint16), np.ctypeslib.ndpointer(np.float32)]
    return fn


def investigate(folder, headers, out):
    m, a = open_cache(folder)
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    for v, header in enumerate(headers, 5):
        if sha256(header.read_bytes()).hexdigest() != HASHES[v - 5]:
            raise ValueError("Wrong reference V" + str(v))
        for disable in ([False, True] if v == 7 else [False]):
            name = "v" + str(v) + ("_without_support" if disable else "")
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "check").mkdir()
                fn = probe(header, root, disable)
                check = replay.compile_replay(header, root / "check")
                logs = np.lib.format.open_memmap(
                    out / (name + ".npy"), "w+", dtype="f4", shape=(m["frames"], 3, len(STAGES))
                )
                groups = {}
                for r in m["records"]:
                    i = r["offset"]
                    sl = slice(i, i + r["frames"])
                    x = a["raw"][sl]
                    z = logs[sl]
                    fn(len(x), x, z)
                    if not disable:
                        original = np.empty((len(x), 3), "f4")
                        check(len(x), x, original)
                        np.testing.assert_array_equal(original, z[:, :, 7])
                    if r["kind"] not in (
                        "MID_LONG_PRESS",
                        "SOFT_LONG_PRESS",
                        "STRONG_LONG_PRESS",
                        "CONNECTED",
                        "DRAG_AND_DROP",
                    ):
                        continue
                    values = z[a["t"][sl] >= 1000]
                    pct = np.trunc(values[:, :, :8] * 100).astype(int)
                    band = np.sort(pct, axis=1)[:, 1]
                    groups.setdefault(r["kind"], []).append(band)
                logs.flush()
                results[name] = {}
                for kind, rows in groups.items():
                    x = np.vstack(rows)
                    results[name][kind] = dict(
                        frames=len(x),
                        plateau={
                            k: int(np.isin(u, [39, 40]).sum())
                            for k, u in zip(STAGES, x.T)
                            if k not in ("valid", "decline_delta")
                        },
                        valid_pair=int((x[:, 1] > 0).sum()),
                    )
            print(name, results[name]["MID_LONG_PRESS"], flush=True)
    (out / "stages.json").write_text(json.dumps(results, indent=2) + "\n")


def compare(folder, out):
    """Diagnostic thresholds on development only. These headers have seen historical data."""
    from .scoring import Bench, threshold_curve, choose_threshold, quantify
    from .models import layout
    from .. import lp_activity as lp

    m, a = open_cache(folder)
    info = layout(m)
    dev = Bench(a, info, np.flatnonzero(info["fold"] > 0))
    held = Bench(a, info, np.flatnonzero(info["fold"] == 0))
    results = {}
    for file in ("v5", "v6", "v7", "v7_without_support"):
        z = np.load(out / (file + ".npy"), mmap_mode="r")
        for k, label in [(0, "base"), (7, "final")]:
            score = quantify(z[:, :, k], z[:, :, 1] > 0).max(1)
            threshold = choose_threshold(threshold_curve(score[dev.idx], dev.gap, dev.rest, dev.dt))
            result = held.report(score[held.idx], threshold, dev.weak_cutoff)
            results[file + "_" + label] = {
                key: result[key]
                for key in (
                    "threshold",
                    "weak",
                    "overall",
                    "efforts",
                    "rest",
                    "weak_macro",
                    "onset_ms",
                    "offset_ms",
                )
            }
    lp.atomic_json(out / "legacy.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("headers", nargs=3, type=Path)
    args = p.parse_args()
    investigate(args.snapshot, args.headers, args.out)
    compare(args.snapshot, args.out)
