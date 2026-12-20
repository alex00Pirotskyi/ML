"""Optional read-only check of the exported C model on reserved LP protocol recordings.

Run python -m event_workstation.activity_replay path/to/LP_ACTIVITY.h from
the repository root. This diagnostic has no role in fitting or selection.
"""
import argparse
from collections import defaultdict
import ctypes
import hashlib
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import export_tap_bundle as firmware
from research.gesture import generate_lean8_features as frames
from . import activity_labels as labels, lp_activity as activity
from .activity_export import _compile
from .activity_training import THRESHOLD

KINDS = ("CONNECTED", "SOFT_LONG_PRESS", "MID_LONG_PRESS", "STRONG_LONG_PRESS")
FIELDS = [f"p_core->{key}[CH{c}]" for c in (1, 2, 3) for key in ("wl", "wl_head", "wl_tail")]
FIELDS += [f"p_core->emg_psd[{slot}][CH{c}][{z}]" for c in (1, 2, 3)
           for slot in ("0", "EMG_PSD_HISTORY_SIZE - 1") for z in range(5)]

HARNESS = """
#include "LP_ACTIVITY.h"
static int16_t difference(uint16_t a, uint16_t b) {
    int d = (int)a - b;
    return d < -32768 ? -32768 : d > 32767 ? 32767 : d;
}
static float ratio(uint16_t a, uint16_t b) { return (a+1.0f)/(b+1.0f); }
void replay(unsigned n, const uint32_t *raw, float *out) {
    t_core core = {.diff=difference, .ratio=ratio};
    lean_lite_features_reset();
    for (unsigned i=0; i<n; i++) {
        for (unsigned c=0; c<3; c++) {
            core.wl[c] = *raw++;
            core.wl_head[c] = *raw++;
            core.wl_tail[c] = *raw++;
        }
        for (unsigned c=0; c<3; c++) {
            for (unsigned z=0; z<5; z++) core.emg_psd[0][c][z] = *raw++;
            for (unsigned z=0; z<5; z++) core.emg_psd[EMG_PSD_HISTORY_SIZE-1][c][z] = *raw++;
        }
        lean_lite_features_handler(&core);
        lp_activity_predict_activity(&core, out + 3*i);
    }
}
"""


def compile_replay(header, build):
    firmware.stand_ins(build, firmware.core_dims(FIELDS))
    shutil.copyfile(header, build / "LP_ACTIVITY.h")
    (build / "replay.c").write_text(HARNESS)
    _compile(build, ["-DLEAN_LITE_HOST", "-I.", "-I", str(firmware.TEMPLATES), "-shared", "-fPIC",
                     "replay.c", "-o", "replay.so", "-lm"])
    run = ctypes.CDLL(str(build / "replay.so")).replay
    run.restype = None
    run.argtypes = [ctypes.c_uint, np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS"),
                    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    return run


def response(t, pred, start):
    """Two adjacent EMG updates above threshold on a single channel in 800 ms."""
    inside = (t >= start) & (t < start + 800)
    scores, times = pred[inside], t[inside]
    if len(scores) < 2:
        return None
    valid = np.diff(times) <= 65
    if not valid.any():
        return None
    sustained = np.minimum(scores[:-1], scores[1:])[valid]
    return bool(np.max(sustained) >= THRESHOLD)


def evaluate(header, data=activity.DATA):
    people, hits, files = defaultdict(set), defaultdict(list), defaultdict(int)
    seen = set()
    with TemporaryDirectory() as tmp:
        run = compile_replay(header, Path(tmp))
        for kind, path in activity.source_files(data):
            if kind not in KINDS:
                continue
            # Deduplicate before filtering the fold, exactly as in auto_label.
            # Some copies have a different participant prefix from the original.
            raw = activity.source_bytes(path)
            digest = hashlib.sha256(raw).digest()
            if digest in seen:
                continue
            seen.add(digest)
            person = labels.participant(path)
            if labels.participant_fold(person) != 0:
                continue
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            t = activity._time_ms(df)
            t = t - t[0]
            ix = frames.frame_rows(df[frames.PSD_NOW].to_numpy(np.int64), df[frames.WL].to_numpy(float))
            inputs = np.ascontiguousarray(df[FIELDS].to_numpy()[ix], np.uint32)
            scores = np.empty((len(ix), 3), np.float32)
            run(len(ix), inputs, scores)
            if not (np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))):
                raise ValueError("Invalid C activity output on " + path.name)
            if kind == "CONNECTED":
                starts = np.arange(1000, t[-1]-800+1, 800)
            else:
                presses = labels.lp.presses(df["PointerState"].to_numpy(), t)
                starts = [u-300 for u, d in presses if d-u >= 400 and u >= 1300 and u+500 <= t[-1]]
            files[kind] += 1
            people[kind].add(person)
            hits[kind].extend(response(t[ix], scores, start) for start in starts)
    result = {}
    for kind in KINDS:
        valid = [v for v in hits[kind] if v is not None]
        result[kind] = dict(recordings=files[kind], participant_groups=len(people[kind]),
                            windows=len(valid), skipped=len(hits[kind])-len(valid), responses=sum(valid),
                            fraction=sum(valid)/len(valid) if valid else None)
    return dict(header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(), threshold=THRESHOLD,
                protocol="Fold 0. Two consecutive frames on the same electrode, at most 65 ms apart. "
                         "From -300 to +500 ms around pointer down, or 800 ms at connected rest. "
                         "First second excluded. No contact mask. Pointer timing is a proxy only.",
                groups=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    print(json.dumps(evaluate(parser.parse_args().header), indent=2))
