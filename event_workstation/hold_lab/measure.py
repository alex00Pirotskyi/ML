"""Measure standalone size with the firmware templates. Requires ARM clang."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np

import export_tap_bundle as fw
from .. import activity_psd as psd, activity_replay as replay
from .build import HERE, VARIANTS, export
from .stress import signal


def size(folder, capture):
    fw.stand_ins(folder, fw.core_dims(psd.RAW))
    shutil.copyfile(fw.TEMPLATES / "core_type_def.h", folder / "core_type_def.h")
    inc = folder / "arm_include"
    inc.mkdir(exist_ok=True)
    (inc / "math.h").write_text("#define NAN __builtin_nanf(\"\")\n#define isfinite(x) __builtin_isfinite(x)\n")
    (inc / "string.h").write_text("#include <stddef.h>\nvoid* memset(void*,int,size_t);\n")
    unit = folder / "bench.c"
    if capture:
        unit.write_text('''#include "lp_capture.h"
void reset(void){lp_capture_start();}
const lp_capture_channel_t *capture(void){return lp_capture;}
const lp_capture_stream_t *stream(void){return &lp_stream;}
const float *check(const t_core *p, uint32_t k, uint32_t s, uint32_t us){
    return lp_capture_tick(p,k,s,us);
}''')
    else:
        unit.write_text('''#include "LP_ACTIVITY.h"
void reset(void){lp_activity_reset();}
void check(const t_core *p,float *out){lp_activity_predict_probabilities(p,out);}''')
    subprocess.run(["clang", "--target=thumbv7em-none-eabihf", "-mcpu=cortex-m4", "-mfloat-abi=hard",
                    "-mfpu=fpv4-sp-d16", "-Os", "-ffp-contract=off", "-ffreestanding", "-std=c99",
                    "-DLEAN_LITE_HOST", "-Iarm_include", "-I.", "-I", str(HERE), "-fstack-usage",
                    "-c", "bench.c", "-o", "bench.o"], cwd=folder, check=True)
    tool = shutil.which("llvm-size") or "size"
    info = subprocess.check_output([tool, "bench.o"], text=True, cwd=folder)
    text, data, bss = map(int, info.splitlines()[1].split()[:3])
    frames = {line.split("\t")[0].split(":")[-1]: int(line.split("\t")[1])
              for line in (folder / "bench.su").read_text().splitlines()}
    return dict(flash=text+data, static_ram=bss, stack_frames=frames)


def measure():
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        export(root)
        for name in VARIANTS:
            plain, capture = size(root/name, False), size(root/name, True)
            if plain["flash"] > 20 * 1024:
                raise ValueError("Activity code exceeds flash budget")
            sub = root / ("run_" + name)
            sub.mkdir()
            run = replay.compile_replay(root/name/"LP_ACTIVITY.h", sub)
            _, raw = signal()
            scores = np.empty((len(raw), 3), np.float32)
            run(len(raw), raw, scores)
            times = []
            for _ in range(15):
                start = perf_counter_ns()
                run(len(raw), raw, scores)
                times.append((perf_counter_ns()-start)/len(raw)/1000)
            results[name] = dict(plain=plain, capture=capture,
                                 host_us_per_frame_median=float(np.median(times)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(), indent=2) + "\n")
