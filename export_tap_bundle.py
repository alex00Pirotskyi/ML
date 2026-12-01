#!/usr/bin/env python3
"""Firmware files of the TAP model the back test chose, in the firmware's own layout.

Reads TRAIN_FOLDER/backtest_choice.json (backtest_tap_f1.py: which model, FIRE / SECOND, mode) and writes
TRAIN_FOLDER/firmware/:

  core_type_def.h    the firmware's core header (t_core, Lean-lite): firmware_templates/core_type_def.h, unchanged.
                     Checked: every field the model reads is in t_core; no WL / WL_head / WL_tail is read.
  tap_gestures.h     the tap / double-tap rule (tg_update on the Q20 score): firmware_templates/tap_gestures.h with the
                     back test's TG_FIRE_Q20 / TG_SECOND_Q20 and a comment that says where they come from.
  <tag>_model.h      the model as the trainer exported it (export_plus, one of the top candidates), unchanged.
  model_execution.c  model_execution() / test_air_touch_models() for the firmware file that runs the models:
                     <prefix>_probability_q20(&m_feat_core) -> tg_update() -> HID clicks
                     (firmware_templates/model_execution.c with the model's function and the settings).
  BUNDLE.md, bundle.json   the choice, back-test numbers, cost, checks.

Then it checks these files as the firmware compiles them: host build with -Wall -Wextra -Werror, Cortex-M4F build with
clang for the size, with stand-ins only for the two firmware headers core_type_def.h includes (arm_math.h,
psd_configuration_table.h) and for the HID / BLE functions; the held-out recordings are replayed through
model_execution() and test_air_touch_models() and every click is compared with the Python back test.

    python export_tap_bundle.py [TRAIN_FOLDER] [--data DATA/DATA_TAP_F1] [--parity-files N]
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "gesture")]

TEMPLATES = ROOT / "firmware_templates"     # the firmware's own files (2026-11-28)
WL_FIELD = re.compile(r"->wl(?:_head|_tail)?\[")       # p_core->wl / wl_head / wl_tail: removed unless WL=1
ACCESSOR = re.compile(r"p_core->[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?(?:\[[^\]\[]+\])+")
CORTEX_M4_CYCLES_PER_NODE = (8, 14)        # rough range for one tree node (loads, compare, branch), Cortex-M4F


# ================================================================================================ model and core
def model_facts(text):
    """facts of an export_plus model header and the t_core fields it reads"""
    m = re.search(r"\b([A-Z][A-Z0-9_]*)_FORCE_INLINE uint8_t ([a-z][a-z0-9_]*)_probability_q20\(const t_core\* p_core\)",
                  text)
    if not m:
        raise ValueError("the model header has no <prefix>_probability_q20(const t_core* p_core): "
                         "not an export_plus binary classifier")
    P, p = m.group(1), m.group(2)
    facts = dict(PREFIX=P, prefix=p)
    for key, rx in (("platform", r"Model platform: (\S+)"), ("preprocessing", r"Training preprocessing: (\S+)"),
                    ("tree_bytes", r"Flash storage: [^;]+; (\d+) tree-data bytes"),
                    ("static_bytes", r"Total generated static model data: (\d+) bytes"),
                    ("n_inputs", rf"#define {P}_NUM_FEATURES (\d+)u"), ("n_trees", rf"#define {P}_NUM_TREES (\d+)u"),
                    ("cache_bytes", rf"#define {P}_HELPER_CACHE_BYTES (\d+)u")):
        mm = re.search(rx, text)
        facts[key] = (int(mm.group(1)) if mm.group(1).isdigit() else mm.group(1)) if mm else None
    return facts, sorted(set(ACCESSOR.findall(text)))


def core_members(text):
    """member names of t_core and of t_cload_lite in the firmware core header"""
    def body(name):
        m = re.search(r"typedef struct\s*\{(.*?)\}\s*(?:__attribute__\(\(packed\)\)\s*)?" + name + r"\s*;", text, re.S)
        return m.group(1) if m else ""

    def names(b):
        b = re.sub(r"/\*.*?\*/|//[^\n]*", "", b, flags=re.S)
        b = re.sub(r"^\s*#.*$", "", b, flags=re.M)
        out = set()
        for decl in b.split(";"):
            m = re.search(r"\(\s*\*\s*(\w+)\s*\)", decl) or re.search(r"(\w+)\s*(?:\[[^\]]*\]\s*)*$", decl.strip())
            if decl.strip() and m:
                out.add(m.group(1))
        return out
    return names(body("t_core")), names(body("t_cload_lite"))


def missing_fields(fields, core, lite):
    out = []
    for f in fields:
        m = re.match(r"p_core->(\w+)(?:\.(\w+))?", f)
        top, sub = m.group(1), m.group(2)
        if top not in core or (sub is not None and (top != "cload_lite" or sub not in lite)):
            out.append(f)
    return out


def read_template(name):
    """(text with \\n, the template's own line ending): the firmware files are written back with their own"""
    raw = (TEMPLATES / name).read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n"), ("\r\n" if b"\r\n" in raw else "\n")


def write_like(path, text, nl):
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))


def _hand(n):
    """tap on hand false taps per minute, or n/a for a back test from before it was a kind of its own"""
    v = n.get("false_hand_pm")
    return "n/a" if v is None else f"{v:.2f}"


def _twice(n):
    return "fist, finger and tap on hand twice" if "false_hand_pm" in n else "fist and finger twice"


def _se(x):
    return f"{x:g} standard error" + ("" if x == 1 else "s")


def lite_fields(fields):
    return sorted({m.group(1) for f in fields for m in [re.match(r"p_core->cload_lite\.(\w+)\[", f)] if m})


# ================================================================================================ the two templates
def _set_define(code, name, value, comment):
    rx = re.compile(rf"(#define {name} )\((\d+)u\)([ \t]*/\*.*?\*/)?")
    code, n = rx.subn(lambda m: f"{m.group(1)}({int(value)}u) /* {comment} */", code)
    if n != 1:
        raise ValueError(f"firmware_templates/tap_gestures.h: '#define {name} (Nu)' found {n} times")
    return code


def _define(code, name):
    m = re.search(rf"#define {name} \((\d+)u\)", code)
    return int(m.group(1)) if m else None


def confirm_runs(choice):
    """TG_CONFIRM_RUNS of a back test choice: confirm_runs, or a 2026-11-30 choice's confirm_ms as the model runs in
    a row at 225 Hz (one every 4.44 ms) that complete it, or 1 run (a choice from before)"""
    if "confirm_runs" in choice:
        return int(choice["confirm_runs"])
    ms = float(choice.get("confirm_ms", 0))
    return 1 if ms <= 0 else math.ceil(ms / (1000 / 225) - 1e-9) + 1


def _runs(n):
    return "1 run" if n <= 1 else f"{n} runs in a row"


def _mode_text(mode):
    return ("model_execution.c's HID clicks (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1)" if mode == "hid" else
            "deferred mode (TG_REPORT_TAP_IMMEDIATELY 0, TG_CHAIN_TAPS 0)")


def tap_gestures_h(tpl, choice, facts, tag, model_file, stamp):
    """firmware_templates/tap_gestures.h with the back test's thresholds and a head comment that says so"""
    cut, body = tpl.index(" *   - TG_REPORT_TAP_IMMEDIATELY 0 (default)"), tpl.index("#ifndef TAP_GESTURES_H")
    tail, code = tpl[cut:body], tpl[body:]
    old = _define(code, "TG_FIRE_Q20"), _define(code, "TG_SECOND_Q20")
    fire, second, dip = choice["fire_q20"], choice["second_q20"], choice["dip_q20"]
    code = _set_define(code, "TG_FIRE_Q20", fire, f"{fire / 20:.2f}: tap (held TG_CONFIRM_RUNS runs), from the back test")
    code = _set_define(code, "TG_SECOND_Q20", second, f"{second / 20:.2f}: 2nd tap of a double, inside the window, "
                       "after a dip")
    confirm = confirm_runs(choice)
    code = _set_define(code, "TG_CONFIRM_RUNS", confirm, f"evidence: q at / above the threshold on {_runs(confirm)} "
                       "(model runs, no clock), from the back test")
    for name, key in (("TG_DIP_Q20", "dip_q20"), ("TG_MIN_GAP_MS", "min_gap_ms"), ("TG_WINDOW_MS", "window_ms"),
                      ("TG_LOCKOUT_MS", "lockout_ms")):
        if _define(code, name) != int(choice[key]):          # the back test ran with other windows: use them
            code = _set_define(code, name, int(choice[key]), "from the back test")
    n = choice["nominal"]
    st = choice.get("stress") or {}
    hum = [v for k, v in st.items() if k.startswith("hum")]
    stress = ""
    if st:
        stress = (f";\n *     band changes (taps / false per min): placement {100 * st['placement']['taps']:.1f}% / "
                  f"{st['placement']['false_pm']:.2f}, hum {100 * np.mean([h['taps'] for h in hum]):.1f}% / "
                  f"{np.mean([h['false_pm'] for h in hum]):.2f}, rotation {100 * st['rotation']['taps']:.1f}% / "
                  f"{st['rotation']['false_pm']:.2f}")
    rule = ""
    if choice.get("rule") == "budget":
        rule = (f"\n *     FIRE: the most taps with false taps (+{_se(choice['se_rule'])}, band changes in) under "
                f"{choice['budget']:g} per minute\n *     (the mean over the movement kinds, {_twice(n)})"
                f"{({2: '', 1: ' - met without the margin only'}).get(choice.get('meets_budget'), ' - NOT MET: the best U instead')}; every FIRE "
                "is in backtest.md.")
    elif "se_rule" in choice and "fire_best_u_q20" in choice:
        rule = (f"\n *     FIRE: the highest within {_se(choice['se_rule'])} of the best U (best at "
                f"{choice['fire_best_u_q20'] / 20:.2f}); every FIRE is in backtest.md.")
    head = f"""/*
 * tap_gestures.h - single tap / double tap decision on top of the TAP model's onset score.
 *
 * Call tg_update() once per model run with the Q20 TAP score (0..20, {facts['prefix']}_probability_q20()) and a
 * millisecond clock. It returns TG_TAP, TG_DOUBLE_TAP or TG_NONE.
 *
 *   - A tap counts once the score has been >= TG_FIRE_Q20 ({fire / 20:.2f}) on TG_CONFIRM_RUNS model runs in a row
 *     ({_runs(confirm)}; counted in tg_update() calls, no clock; evidence like the labels, never one sample).
 *   - The 2nd tap of a double needs TG_SECOND_Q20 ({second / 20:.2f}), held TG_CONFIRM_RUNS runs too, but only inside the
 *     double-tap window (TG_MIN_GAP_MS..TG_WINDOW_MS after the 1st) and only after the score fell below
 *     TG_DIP_Q20 ({dip / 20:.2f}) since the 1st tap, so the release of one tap cannot count as a 2nd tap.
 *   - TG_FIRE_Q20 / TG_SECOND_Q20 / TG_CONFIRM_RUNS from the back test (backtest_tap_f1.py, {stamp}) for
 *     {model_file}, held-out fold {choice['fold']}, {choice['recordings']} recordings,
 *     {_mode_text(choice.get('mode', 'deferred'))}:
 *     taps {100 * n['taps']:.1f}%, false {n['false_pm']:.2f}/min (fist {n['false_fist_pm']:.2f}, finger {n['false_finger_pm']:.2f}, tap on hand {_hand(n)},
 *     wrist {n['false_wrist_pm']:.2f}, arm {n['false_arm_pm']:.2f},
 *     band {n['false_band_pm']:.2f}){stress}.{rule}
 *     Before: TG_FIRE_Q20 {old[0]}, TG_SECOND_Q20 {old[1]} (0.90 / 0.75, the 2026-11-26 strict defaults), one run.
"""
    return head + tail + code


MODEL_EXECUTION_EDITS = (
    # (template text, replacement builder)
    (" * model_execution()        runs the TAP_SWIPE model and the tap rule, counts TAP / DOUBLE_TAP events",
     lambda c: " * model_execution()        runs the TAP model and the tap rule, counts TAP / DOUBLE_TAP events"),
    (""" * Final TAP model (MUDRA_TAP_RECIPE=final14): build with NEW_CLOAD_FEATURES 1 (the model reads
 * p_core->cload_lite.{rise10,fall10,range10,dev3,xm}) and call lean_lite_features_handler(&m_feat_core) once per
 * new EMG frame. The model runs after the 1.1 s warm-up, not after lean_lite_features_ready() (10.8 s): it was
 * trained and scored from frame 50 with the Lean-lite state reset at the stream start.""",
     lambda c: (f" * TAP model: include {c['model_file']} in this file, in place of the\n"
                " * TAP_SWIPE model. "
                + (f"It reads p_core->cload_lite.{{{','.join(c['lite'])}}}: build with NEW_CLOAD_FEATURES 1 and call\n"
                   " * lean_lite_features_handler(&m_feat_core) once per new EMG frame. "
                   if c["lite"] else "It reads no Lean-lite field. ")
                + "It reads no WL, WL_head or WL_tail.\n"
                " * The model runs after the 1.1 s warm-up, not after lean_lite_features_ready() (10.8 s); the back test\n"
                " * scored it the same way, with Lean-lite from the stream start.")),
    (""" * Tap rule (tap_gestures.h): tap at 0.85 as trained; the 2nd tap of a double needs 0.60 inside 150-400 ms
 * after a dip below 0.20.""",
     lambda c: (f" * Tap rule (tap_gestures.h, from the back test): tap at {c['fire']:.2f}; the 2nd tap of a double "
                f"needs {c['second']:.2f}\n * inside 150-400 ms after a dip below {c['dip']:.2f}.")),
    (" * (4-5 per second) each next tap needs only 0.60 after a dip and gets its own click; no lockout.",
     lambda c: f" * (4-5 per second) each next tap needs only {c['second']:.2f} after a dip and gets its own click; "
               "no lockout."),
    ("/* The TAP model is trained and scored from EMG frame 50 (~1.1 s after a (re)start), with or without Lean-lite.",
     lambda c: "/* The TAP model runs from ~1.1 s after a (re)start (the back test scored it the same way), with or "
               "without Lean-lite."),
    ("    int prob = tap_swipe_probability_q20(&m_feat_core);",
     lambda c: f"    int prob = {c['prefix']}_probability_q20(&m_feat_core); /* {c['tag']} */"),
)


def model_execution_c(tpl, choice, facts, tag, model_file, fields, stamp):
    """firmware_templates/model_execution.c with the chosen model's function, its inputs and the tap settings"""
    c = dict(tag=tag, model_file=model_file, prefix=facts["prefix"], lite=lite_fields(fields),
             fire=choice["fire_q20"] / 20, second=choice["second_q20"] / 20, dip=choice["dip_q20"] / 20)
    out = tpl
    for old, new in MODEL_EXECUTION_EDITS:
        if out.count(old) != 1:
            raise ValueError(f"firmware_templates/model_execution.c changed: {old.splitlines()[0]!r} not found once")
        out = out.replace(old, new(c))
    if choice.get("mode", "deferred") != "hid":       # the settings were chosen in deferred mode: deliver that mode
        old = "    #define TG_REPORT_TAP_IMMEDIATELY (1)    /* HID clicks: report the 1st tap at once */"
        if out.count(old) != 1:
            raise ValueError("firmware_templates/model_execution.c: the TG_REPORT_TAP_IMMEDIATELY default changed")
        out = out.replace(old, "    #define TG_REPORT_TAP_IMMEDIATELY (0)    /* deferred: the mode of the back test */")
    return (f"/* Generated {stamp} by export_tap_bundle.py for {tag} (backtest.md, BUNDLE.md);\n"
            f" * template: firmware_templates/model_execution.c. */\n" + out)


# ================================================================================================ builds and replay
def _cc():
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def stand_ins(build, dims):
    """the two firmware headers core_type_def.h includes, for the host and size builds only"""
    (build / "arm_math.h").write_text("/* stand-in for CMSIS-DSP (host / size builds only) */\n#pragma once\n"
                                      "#include <stdint.h>\ntypedef float float32_t;\n")
    (build / "psd_configuration_table.h").write_text(
        "/* stand-in for the firmware's PSD table (host / size builds only): types and sizes as in the recordings */\n"
        "#pragma once\n#include <stdint.h>\n"
        "typedef uint16_t acc_psd_type;\ntypedef uint16_t emg_psd_type;\ntypedef uint32_t emg_wl_type;\n"
        "typedef uint16_t emg_rms_type;\n"
        f"#define ACC_PSD_HISTORY_SIZE ({dims['acc_hist']})\n#define NUM_ACC_ZONES ({dims['acc_zones']})\n"
        f"#define EMG_PSD_HISTORY_SIZE ({dims['emg_hist']})\n#define NUM_EMG_ZONES ({dims['emg_zones']})\n")


FIRMWARE_HISTORY = dict(acc_hist=10, emg_hist=15)   # ACC_PSD_HISTORY_SIZE, EMG_PSD_HISTORY_SIZE of the firmware


def core_dims(cols):
    """sizes for the stand-in PSD table. The recordings hold the newest slot [0] and the oldest one as
    [ACC_PSD_HISTORY_SIZE - 1] / [EMG_PSD_HISTORY_SIZE - 1], so the history sizes are the firmware's (any size >= 2
    keeps the two slots apart); the zones are counted in the recordings."""
    def size(rx, default):
        v = [int(m.group(1)) for c in cols for m in [re.match(rx, c)] if m]
        return max(v) + 1 if v else default
    slot = lambda name: size(rf"p_core->{name}\[(\d+)\]\[", 0)
    return dict(acc_hist=max(FIRMWARE_HISTORY["acc_hist"], slot("acc_psd")),
                acc_zones=size(r"p_core->acc_psd_mean\[\w+\]\[(\d+)\]", 6),
                emg_hist=max(FIRMWARE_HISTORY["emg_hist"], slot("emg_psd")),
                emg_zones=size(r"p_core->emg_psd_mean\[\w+\]\[(\d+)\]", 5))


def profiled(text, facts):
    """a copy of the model header that counts trees and nodes (host replay only; the delivered file is untouched)"""
    P, p = facts["PREFIX"], facts["prefix"]
    out, n1 = re.subn(rf"({P}_FORCE_INLINE float {p}_walk_\w+_tree\([^{{]*\{{\n)", r"\1    ++host_trees;\n", text)
    out, n2 = re.subn(r"(\n(\s+)const uint32_t absolute_index = [^\n]+\n)", r"\1\2++host_nodes;\n", out)
    return out, bool(n1 and n2)


FIRMWARE_TU = """/* the four files as the firmware compiles them: the model file's globals are extern */
#include <stdbool.h>
#include <stddef.h>
#include "core_type_def.h"
extern t_core m_feat_core;
extern void (*p_gesture_ble_evt_handler)(void);
void air_touch_press_release_handler(bool pressed);
#include "%s"
#include "model_execution.c"
"""


def harness_c(model_file, facts, fields):
    fill = "\n".join(f"    m_feat_core.{f[len('p_core->'):]} = x[{k}];" for k, f in enumerate(fields))
    return f"""/* host replay of model_execution.c with the firmware helpers, a row clock and a click recorder */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "core_type_def.h"
static int16_t host_diff(const uint16_t ref, const uint16_t den)       /* diff(): ref - den, saturated to int16 */
{{
    const int32_t d = (int32_t) ref - (int32_t) den;
    return (int16_t) (d > 32767 ? 32767 : (d < -32768 ? -32768 : d));
}}
static float32_t host_ratio(const uint16_t ref, const uint16_t den)    /* ratio(): (ref + 1) / (den + 1) */
{{
    return ((float32_t) ref + 1.0f) / ((float32_t) den + 1.0f);
}}
t_core m_feat_core = {{ .ratio = host_ratio, .diff = host_diff }};
unsigned long long host_trees, host_nodes;
#include "{model_file}"
static uint32_t host_now_ms;
#define GESTURE_NOW_MS() (host_now_ms)
static void host_listener(void) {{}}
static void (*p_gesture_ble_evt_handler)(void) = host_listener;
static uint32_t* host_click_ms;
static long host_clicks, host_click_max;
static void air_touch_press_release_handler(bool pressed)
{{
    if (pressed)
    {{
        if (host_clicks < host_click_max)
        {{
            host_click_ms[host_clicks] = host_now_ms;
        }}
        host_clicks++;
    }}
}}
#include "model_execution.c"
static void host_fill(const float* x)
{{
{fill}
}}
long host_replay(const float* x, const uint32_t* t, long rows, uint32_t* clicks, long max_clicks, uint8_t* q,
                 uint32_t* nodes)
{{
    host_click_ms = clicks;
    host_clicks = 0;
    host_click_max = max_clicks;
    tap_gestures_restart();
    for (long i = 0; i < rows; ++i)
    {{
        host_fill(x + i * {len(fields)});
        host_now_ms = t[i];
        const unsigned long long n0 = host_nodes;
        model_execution();
        nodes[i] = (uint32_t) (host_nodes - n0);
        test_air_touch_models();
        q[i] = {facts['prefix']}_probability_q20(&m_feat_core);
    }}
    return host_clicks;
}}
"""


def builds(fw, model_file, facts, fields, dims, build):
    """(replay library, strict build clean?, its warnings, Cortex-M4F size or None)"""
    stub = build / "stand_ins"
    stub.mkdir(parents=True, exist_ok=True)
    stand_ins(stub, dims)
    prof = build / "profiled"
    prof.mkdir(exist_ok=True)
    text, facts["profiled"] = profiled((fw / model_file).read_text(), facts)
    (prof / model_file).write_text(text)
    for f in ("core_type_def.h", "tap_gestures.h", "model_execution.c"):
        shutil.copyfile(fw / f, prof / f)
    (prof / "harness.c").write_text(harness_c(model_file, facts, fields))
    lib = build / "libtapreplay.so"
    r = subprocess.run([_cc(), "-std=c99", "-O2", "-shared", "-fPIC", "-DLEAN_LITE_HOST", "-I", str(prof), "-I", str(stub),
                        str(prof / "harness.c"), "-o", str(lib), "-lm"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("host build of the replay failed:\n" + (r.stderr or r.stdout)[-4000:])
    (build / "firmware_tu.c").write_text(FIRMWARE_TU % model_file)
    r = subprocess.run([_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-DLEAN_LITE_HOST", "-I", str(fw),
                        "-I", str(stub), "-c", str(build / "firmware_tu.c"), "-o", str(build / "firmware_tu.o")],
                       capture_output=True, text=True)
    strict, warn = r.returncode == 0, (r.stderr or r.stdout or "")[-2000:]
    so = ctypes.CDLL(str(lib))
    so.host_replay.restype = ctypes.c_long
    so.host_replay.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_long,
                               ctypes.POINTER(ctypes.c_uint32), ctypes.c_long, ctypes.POINTER(ctypes.c_uint8),
                               ctypes.POINTER(ctypes.c_uint32)]
    return so, strict, warn, arm_size(fw, stub, build)


def arm_size(fw, stub, build):
    """Cortex-M4F code + constants of the four files together (clang -Os), or None without a cross compiler"""
    clang, size = shutil.which("clang"), shutil.which("llvm-size") or shutil.which("size")
    if not clang or not size:
        return None
    inc = build / "arm_include"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "math.h").write_text("".join(f"#define {f}(x) __builtin_{f}(x)\n" for f in ("fabsf", "expf", "logf", "sqrtf")))
    (inc / "string.h").write_text("#include <stddef.h>\nvoid* memset(void* s, int c, size_t n);\n")
    obj = build / "firmware_tu_m4.o"
    r = subprocess.run([clang, "--target=thumbv7em-none-eabihf", "-mcpu=cortex-m4", "-mfloat-abi=hard",
                        "-mfpu=fpv4-sp-d16", "-Os", "-ffreestanding", "-std=c99", "-DLEAN_LITE_HOST", "-I", str(inc),
                        "-I", str(fw), "-I", str(stub), "-c", str(build / "firmware_tu.c"), "-o", str(obj)],
                       capture_output=True, text=True)
    if r.returncode:
        return dict(error=(r.stderr or r.stdout)[-1500:])
    out = subprocess.run([size, str(obj)], capture_output=True, text=True).stdout.split("\n")
    vals = out[1].split() if len(out) > 1 else []
    return dict(text=int(vals[0]), data=int(vals[1]), bss=int(vals[2])) if len(vals) >= 3 else None


def held_out(files, max_files):
    if not max_files or len(files) <= max_files:
        return list(files)
    rng = np.random.default_rng(0)
    return [files[i] for i in sorted(rng.choice(len(files), max_files, replace=False))]


def parity(so, choice, model, fields, names, pick, log):
    """clicks of the C files vs the Python back test, recording by recording; tree nodes per model run"""
    import backtest_tap_f1 as BT
    import build_tap_f1_dataset as BUILD
    import evaluate_tap_f1 as EV
    import tap_f1_features as F
    import tap_gestures as TG
    hid = choice.get("mode", "deferred") == "hid"
    cfg = TG.Config(fire=choice["fire_q20"], second=choice["second_q20"], dip=choice["dip_q20"],
                    min_gap_ms=choice["min_gap_ms"], window_ms=choice["window_ms"], lockout_ms=choice["lockout_ms"],
                    immediate=hid, chain=hid, confirm_runs=confirm_runs(choice))
    same = rows = q_same = n_c = n_py = 0
    differ, nodes_all = [], []
    for p in pick:
        rel = f"DATA_TAP/{p.parent.name}/{p.name}"
        df = pd.read_csv(BUILD._source(rel), low_memory=False)
        B, cols = BUILD.base_fields(df, rel, F.needs_lite(names) or any("cload_lite" in f for f in fields))
        ci = {c: i for i, c in enumerate(cols)}
        Xc = np.ascontiguousarray(B[:, [ci[f] for f in fields]], np.float32)
        t = np.round(df["Timestamp"].to_numpy(np.float64) - float(df["Timestamp"].iloc[0])).astype(np.uint32)
        n = len(df)
        buf = np.zeros(2 * n + 8, np.uint32); qc = np.zeros(n, np.uint8); nodes = np.zeros(n, np.uint32)
        k = so.host_replay(Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n,
                           buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(buf),
                           qc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                           nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        c_clicks = [int(v) for v in buf[:k]]
        q = BT.levels(EV._predict(model, F.FeatureMaker(cols, names)(B)))
        py_clicks = [int(round(v)) for v in BT.clicks(q, t.astype(np.float64), cfg)]
        same += int(c_clicks == py_clicks); rows += n; q_same += int((qc == q).sum())
        n_c += len(c_clicks); n_py += len(py_clicks)
        if c_clicks != py_clicks:
            differ.append(dict(file=p.name, c=len(c_clicks), py=len(py_clicks), first_c=c_clicks[:4],
                               first_py=py_clicks[:4], q_rows_differ=int((qc != q).sum())))
        nodes_all.append(nodes[nodes > 0])
    nodes_all = np.concatenate(nodes_all) if nodes_all else np.zeros(1)
    out = dict(files=len(pick), identical_files=same, rows=rows, q_identical_rows=q_same, clicks_c=n_c,
               clicks_python=n_py, differ=differ[:10],
               nodes_mean=float(nodes_all.mean()) if len(nodes_all) else 0.0,
               nodes_p99=float(np.percentile(nodes_all, 99)) if len(nodes_all) else 0.0)
    log(f"[bundle] C replay of {len(pick)} held-out recordings through model_execution(): {same} identical, clicks C "
        f"{n_c} / Python {n_py}; Q20 identical on {q_same} of {rows} rows; {out['nodes_mean']:.0f} tree nodes per "
        f"model run")
    return out


# ================================================================================================ main
def export_bundle(train_folder, data=ROOT / "DATA" / "DATA_TAP_F1", parity_files=None, log=print):
    import backtest_tap_f1 as BT
    train_folder = Path(train_folder)
    choice = json.loads((train_folder / "backtest_choice.json").read_text())
    tag = choice["model"]
    header = Path(choice.get("header") or train_folder / f"{tag}_model.h")
    if not header.is_file():
        header = train_folder / f"{tag}_model.h"
    text = header.read_text()
    facts, fields = model_facts(text)
    wl_fields = [x for x in fields if WL_FIELD.search(x)]
    build_p = Path(data) / "_build" / "build.json"
    wl_on = bool(json.loads(build_p.read_text()).get("wl")) if build_p.is_file() else False
    if wl_fields and not wl_on:                   # WL, WL_head, WL_tail are removed: the firmware must not read them
        raise SystemExit(f"[bundle] {tag} reads {', '.join(wl_fields[:3])} but the data was built with WL off")
    core_t, _ = read_template("core_type_def.h")
    core, lite = core_members(core_t)
    miss = missing_fields(fields, core, lite)
    if miss:
        raise SystemExit(f"[bundle] {tag} reads fields that firmware_templates/core_type_def.h has not: "
                         f"{', '.join(miss[:5])}")
    if choice.get("q20") != "nearest":
        log("[bundle] WARNING: backtest_choice.json is from an older back test (Q20 floor, no warm-up): rerun "
            "backtest_tap_f1.py; the C replay will differ")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fw = train_folder / "firmware"
    if fw.exists():
        shutil.rmtree(fw)                        # no file of an older bundle layout is left behind
    fw.mkdir(parents=True)
    model_file = header.name
    shutil.copyfile(header, fw / model_file)
    shutil.copyfile(TEMPLATES / "core_type_def.h", fw / "core_type_def.h")            # byte for byte
    tg, nl = read_template("tap_gestures.h")
    write_like(fw / "tap_gestures.h", tap_gestures_h(tg, choice, facts, tag, model_file, stamp), nl)
    me, nl = read_template("model_execution.c")
    write_like(fw / "model_execution.c", model_execution_c(me, choice, facts, tag, model_file, fields, stamp), nl)
    models = BT.load_models(train_folder)
    model = next(m for m in models if m["tag"] == tag)
    names = BT.schema_names(train_folder, models)
    files = BT.test_files(data, choice.get("fold", 0), ROOT / "DATA" / "fold_roadmap_files.json")
    n_par = int(parity_files if parity_files is not None else os.environ.get("TAP_F1_PARITY_FILES", 0)) or None
    pick = held_out(files, n_par)
    dims = core_dims([])
    if pick:                                   # the sizes of the stand-in table: from a raw recording
        import build_tap_f1_dataset as BUILD
        rel = f"DATA_TAP/{pick[0].parent.name}/{pick[0].name}"
        dims = core_dims(list(pd.read_csv(BUILD._source(rel), nrows=0).columns))
    with tempfile.TemporaryDirectory() as tmp:
        so, strict, warn, arm = builds(fw, model_file, facts, fields, dims, Path(tmp))
        par = parity(so, choice, model["container"], fields, names, pick, log)
    rep = dict(model=tag, header=str(header), model_file=model_file, choice=choice, facts=facts, fields=fields,
               wl_fields=wl_fields, lite_fields=lite_fields(fields), arm=arm, parity=par, dims=dims,
               strict_warnings_clean=strict, strict_warnings=warn, stamp=stamp)
    (fw / "bundle.json").write_text(json.dumps(rep, indent=1, default=float))
    (fw / "BUNDLE.md").write_text(bundle_md(rep))
    if par["identical_files"] != par["files"]:
        log(f"[bundle] WARNING: {par['files'] - par['identical_files']} recordings click differently in C "
            "(see bundle.json)")
    size = f"{arm['text'] + arm['data']} bytes" if arm and "text" in arm else "?"
    log(f"[bundle] {fw}: core_type_def.h, tap_gestures.h, {model_file}, model_execution.c "
        f"({facts.get('n_trees')} trees, {facts.get('n_inputs')} inputs, Cortex-M4F {size})")
    return rep


def bundle_md(rep):
    c, f, par, arm = rep["choice"], rep["facts"], rep["parity"], rep["arm"] or {}
    n = c["nominal"]
    p = lambda v: f"{100 * v:.1f}%"
    mode = c.get("mode", "deferred")
    lo, hi = (par["nodes_mean"] * k for k in CORTEX_M4_CYCLES_PER_NODE)
    lite = rep["lite_fields"]
    md = [f"# TAP firmware files: `{rep['model']}`", "",
          f"Generated {rep['stamp']} by export_tap_bundle.py from the back test (backtest.md).", "",
          "## Files", "",
          "- `core_type_def.h`: the firmware's core header (t_core, Lean-lite), unchanged. Every field the model reads "
          "is in it, and the model reads no WL, WL_head or WL_tail.",
          f"- `tap_gestures.h`: the tap rule with TG_FIRE_Q20 = {c['fire_q20']} ({c['fire_q20'] / 20:.2f}), "
          f"TG_SECOND_Q20 = {c['second_q20']} ({c['second_q20'] / 20:.2f}) and TG_CONFIRM_RUNS = "
          f"{confirm_runs(c)} (a tap needs the score at / above the threshold on {_runs(confirm_runs(c))}, counted in "
          "model runs, no clock; never one sample), set by the back test.",
          f"- `{rep['model_file']}`: the model as the trainer exported it ({f.get('platform')}, {f.get('n_trees')} trees, "
          f"{f.get('n_inputs')} inputs, {f.get('static_bytes')} bytes of model data). Include it in your model file in "
          "place of the TAP_SWIPE model.",
          f"- `model_execution.c`: replaces model_execution() and test_air_touch_models() in your file; calls "
          f"`{f['prefix']}_probability_q20(&m_feat_core)` and `tg_update()`, "
          + ("HID clicks at once (TG_REPORT_TAP_IMMEDIATELY 1, TG_CHAIN_TAPS 1)." if mode == "hid" else
             "deferred mode (TG_REPORT_TAP_IMMEDIATELY 0)."), "",
          "Keep `lean_lite_features_handler(&m_feat_core)` once per new EMG frame"
          + (f" (the model reads cload_lite {', '.join(lite)})." if lite else " if other models need it (this one reads "
             "no Lean-lite field)."), "",
          "## Back test", "",
          f"Held-out fold {c['fold']}, {c['recordings']} recordings, through the code above: {_mode_text(mode)}, "
          f"nearest-0.05 Q20, from 1.1 s after the stream start. Taps {p(n['taps'])} (soft {p(n['soft'])}, 240 bpm "
          f"{p(n['fast240'])}), false {n['false_pm']:.2f}/min (fist {n['false_fist_pm']:.2f}, finger "
          f"{n['false_finger_pm']:.2f}, tap on hand {_hand(n)}, wrist {n['false_wrist_pm']:.2f}, arm "
          f"{n['false_arm_pm']:.2f}, band "
          f"{n['false_band_pm']:.2f}).", ""]
    if c.get("stress"):
        md += ["| Band change | Taps | False/min | Fist/min | Finger/min | Tap on hand/min |", "|---|---|---|---|---|---|"]
        for k, v in [("clean", n)] + list(c["stress"].items()):
            md.append(f"| {k} | {p(v['taps'])} | {v['false_pm']:.2f} | {v['false_fist_pm']:.2f} | "
                      f"{v['false_finger_pm']:.2f} | {_hand(v)} |")
        md.append("")
    if c.get("rule") == "budget":
        md += [f"FIRE gives the most taps whose false taps with band changes, +{_se(c['se_rule'])}, stay under "
               f"{c['budget']:g} per minute (the mean over the movement kinds, {_twice(n)})"
               + ({2: "", 1: ": met only without the standard-error margin"}).get(
                   c.get("meets_budget"), ": NOT MET by any model, so the FIRE and model of the best U instead")
               + f"; the model is the one with the most taps there, {c.get('prefer') or 'no type'} first among the "
               "ones as good, then the smallest. Every FIRE is in backtest.md; to move along it, define "
               "TG_FIRE_Q20 / TG_SECOND_Q20 at build time.", ""]
    elif "se_rule" in c:
        md += [f"FIRE is the highest within {_se(c['se_rule'])} of the best U with band changes (best at "
               f"{c['fire_best_u_q20'] / 20:.2f}); the model is the best of that U, {c.get('prefer') or 'no type'} first "
               "among the ones as good, then the smallest. Every FIRE is in backtest.md; to move along it, define "
               "TG_FIRE_Q20 / TG_SECOND_Q20 at build time.", ""]
    size = f"{arm['text'] + arm['data']:,} bytes" if "text" in arm else "n/a (no clang)"
    md += ["## Cost", "",
           f"- Flash, Cortex-M4F (clang -Os), the four files together: {size}.",
           f"- Per model run: the full score, {f.get('n_trees')} trees, {par['nodes_mean']:.0f} tree nodes on average "
           f"(p99 {par['nodes_p99']:.0f}), roughly {lo / 1000:.1f}-{hi / 1000:.1f}k cycles, plus {f.get('n_inputs')} "
           f"inputs ({f.get('cache_bytes')} bytes of helper cache on the stack).",
           "- RAM: 12 bytes of tap-rule state (tg_state_t) and ~10 bytes of counters in model_execution.c.", "",
           "## Checks", "",
           f"- C replay of {par['files']} held-out recordings through model_execution() and test_air_touch_models() "
           f"(these files, host build) vs the Python back test: {par['identical_files']} of {par['files']} give "
           f"identical clicks (C {par['clicks_c']}, Python {par['clicks_python']}); the Q20 score is identical on "
           f"{par['q_identical_rows']:,} of {par['rows']:,} rows.",
           f"- Host build of the four files with -Wall -Wextra -Werror: "
           f"{'clean' if rep['strict_warnings_clean'] else 'warnings, see bundle.json'}.",
           "- The two headers core_type_def.h includes (arm_math.h, psd_configuration_table.h) were stand-ins with "
           f"the recordings' sizes (ACC history {rep['dims']['acc_hist']} x {rep['dims']['acc_zones']} zones, EMG "
           f"history {rep['dims']['emg_hist']} x {rep['dims']['emg_zones']} zones); diff() and ratio() as in the "
           "firmware: ref - den saturated to int16, (ref + 1) / (den + 1).", "",
           "Fields the model reads:", "", *[f"- `{x}`" for x in rep["fields"]], ""]
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_folder", nargs="?", default=str(ROOT / "TAP_MODELS_F1_FILEFOLDS"))
    ap.add_argument("--data", default=str(ROOT / "DATA" / "DATA_TAP_F1"))
    ap.add_argument("--parity-files", type=int, default=None,
                    help="held-out recordings replayed in C (default TAP_F1_PARITY_FILES or 0 = all)")
    a = ap.parse_args(argv)
    export_bundle(a.train_folder, a.data, a.parity_files)


if __name__ == "__main__":
    main()
