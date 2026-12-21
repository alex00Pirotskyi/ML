"""Decode loss-detecting bench streams and compare both models at device update times."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import Struct
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .events import compile_handler, event
from .paired import models, predict, V5, V6

PREFIX = Struct("<cBBBII")
LAYOUT = {
    "B": ("108s", ["identity"]),
    "A": ("iii", ["adc1","adc2","adc3"]),
    "I": ("6h", ["ax","ay","az","gx","gy","gz"]),
    "C": ("", []),
    "S": ("I15H2x", ["spectrum"] + [f"ch{c}_z{z}" for c in (1,2,3) for z in range(5)]),
    "P": ("II3f", ["prediction","spectrum","y1","y2","y3"]),
    "T": ("IIBBBB", ["tick","prediction","tap","down","button","reason"]),
    "E": ("", []),
}
PACK = {k: Struct("<"+v[0]) for k, v in LAYOUT.items()}


def identity(header, firmware):
    if not re.fullmatch("[0-9a-f]{40}", firmware):
        raise ValueError("Supply the firmware source commit SHA")
    return (f'#define LP_BENCH_MODEL_SHA "{sha256(header.read_bytes()).hexdigest()}"\n'
            f'#define LP_BENCH_FW_SHA "{firmware}"')


def decode(data):
    streams = {k: [] for k in LAYOUT}
    pos = seq = last = 0
    while pos < len(data):
        if len(data)-pos < PREFIX.size or streams["E"]:
            raise ValueError("Trailing or incomplete record")
        tag, a, b, c, n, us = PREFIX.unpack_from(data, pos)
        key = tag.decode("ascii")
        if key not in PACK or ((key == "B") != (pos == 0)):
            raise ValueError("Invalid capture tag or session boundary")
        pos += PREFIX.size
        if n != seq+1 or us < last or len(data)-pos < PACK[key].size:
            raise ValueError("Dropped, reordered or incomplete record")
        streams[key].append((us, a, b, c, *PACK[key].unpack_from(data, pos)))
        pos += PACK[key].size
        seq, last = n, us
    if not all(streams.values()):
        raise ValueError("Incomplete trial. Need build, ADC, IMU, contact, PSD, scores, ticks and end.")
    tables = {k: pd.DataFrame(v, columns=["us","a","b","c",*LAYOUT[k][1]])
              for k,v in streams.items()}
    ident = tables["B"].identity.iloc[0].rstrip(b"\0").decode("ascii")
    if not re.fullmatch("[0-9a-f]{104}", ident):
        raise ValueError("Invalid build metadata")
    for k, field in [("S","spectrum"), ("P","prediction"), ("T","tick")]:
        if not np.array_equal(tables[k][field], np.arange(1, len(tables[k])+1)):
            raise ValueError(f"Invalid {field} counter")
    for k, source, field in [("P","S","spectrum"), ("T","P","prediction")]:
        ix = tables[k][field].to_numpy()-1
        if (ix.min() < 0 or ix.max() >= len(tables[source]) or (np.diff(ix) < 0).any()
                or (tables[source].us.to_numpy()[ix] > tables[k].us.to_numpy()).any()):
            raise ValueError("Invalid or noncausal "+field+" reference")
    y = tables["P"][["y1","y2","y3"]].to_numpy()
    tick = tables["T"]
    if not np.all((y >= 0) & (y <= 1)) or (tick[["a","b","c"]] > 100).any().any():
        raise ValueError("Out of range activity")
    if (tick.tap > 20).any() or (tick[["down","button"]] > 1).any().any() or (tables["C"].a > 2).any():
        raise ValueError("Invalid TAP, button or contact flag")
    return tables, dict(model_sha=ident[:64], firmware_sha=ident[64:])


def analyze(tables, meta, bank, handler):
    spec, pred, ticks, contact = (tables[k] for k in "SPTC")
    t = ticks.us.to_numpy()/1000
    y = pred[["y1","y2","y3"]].to_numpy(np.float32)
    pi = ticks.prediction.to_numpy()-1
    si = pred.spectrum.to_numpy()-1
    observed = ticks[["a","b","c"]].to_numpy()
    down = np.flatnonzero(ticks.down)
    summary = dict(meta, spectra=len(spec), predictions=len(pred), updates=len(t),
                   repeated_predictions=int((np.diff(si)==0).sum()),
                   unused_spectra=len(spec)-len(np.unique(si)),
                   mismatched_ticks=int(np.any(observed != (100*y[pi]).astype(np.int8), axis=1).sum()),
                   starts=len(down), active_pair_fraction=float(np.mean((observed>=25).sum(axis=1)>=2)))
    for k, label in [("S","spectrum"), ("P","prediction"), ("T","handler")]:
        us = tables[k].us.to_numpy()
        summary[label+"_hz"] = (len(us)-1)*1e6/(us[-1]-us[0]) if us[-1]>us[0] else None
    # Preserve acquisition and prediction clocks. An explicitly repeated
    # input runs the model again exactly as it did on the device.
    raw = spec[LAYOUT["S"][1][1:]].to_numpy(np.uint16).reshape(-1,3,5)
    streams = {"device":observed}
    for key, fn in bank.items():
        ref = predict(fn, raw[si])
        streams[key] = ref[pi]
        if meta["model_sha"] == {"V5":V5, "V6":V6}[key]:
            summary["model_mismatch_predictions"] = int(np.any(ref != (100*y).astype(np.int8),axis=1).sum())
    frame = pd.DataFrame(dict(us=ticks.us, tap=ticks.tap, button=ticks.button, reason=ticks.reason))
    for key, values in streams.items():
        frame[[f"{key}_{c}" for c in (1,2,3)]] = values
    edges = contact[contact.a.ne(contact.a.shift())]
    states = edges.a.tolist()
    summary["contact"] = "ambiguous"
    if states == [0]:
        summary["contact"] = "apart control"
    elif states == [0,1,0] and edges.us.is_monotonic_increasing and edges.us.is_unique:
        pressed, lift = edges.us.to_numpy()[1:]/1000
        if t[0] <= pressed < lift <= t[-1]:
            summary.update(contact="measured", down_us=int(edges.us.iloc[1]), lift_us=int(edges.us.iloc[2]))
    if summary["contact"] != "measured" or len(down) != 1:
        return summary, frame
    start = int(down[0])
    actual = np.flatnonzero((ticks.button.to_numpy()==0) & (np.arange(len(t))>=start))
    summary["button_up_ms"] = float(t[actual[0]]-lift) if len(actual) else None
    summary["actual_reason"] = int(ticks.reason.iloc[actual[0]]) if len(actual) else None
    summary["start_delay_ms"] = float(t[start]-pressed)
    for key, values in streams.items():
        rows = np.column_stack([values, ticks.tap])
        point, _ = event(handler, rows, t-lift, lift-pressed, start)
        # A low score at lift may predate contact loss. Bound this latency
        # to post-lift observations and never assign it to an earlier up.
        low = np.flatnonzero((t>=lift) & (np.median(values,axis=1)<30))
        after = float(t[low[0]]-lift) if len(low) else None
        summary[key] = dict(replay_up_ms=point["delay_ms"], reason=point["reason"],
                            first_low_after_lift_ms=after, support=point["support"])
        if key == "device":
            up = summary["button_up_ms"]
            summary["score_to_up_ms"] = up-after if after is not None and up is not None and up>=after else None
    return summary, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    identify = sub.add_parser("identify")
    identify.add_argument("header", type=Path)
    identify.add_argument("firmware")
    read = sub.add_parser("read")
    for field in ("handler","v5","capture","output"):
        read.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "identify":
        print(identity(args.header, args.firmware))
        return
    tables, meta = decode(args.capture.read_bytes())
    with TemporaryDirectory() as tmp:
        report, frame = analyze(tables, meta, models(Path(tmp), args.v5), compile_handler(args.handler))
    args.output.mkdir(parents=True, exist_ok=True)
    for key, label in zip("AICSPT", ["adc","imu","contact","spectra","predictions","updates"]):
        tables[key].to_csv(args.output/(label+".csv"),index=False)
    frame.to_csv(args.output/"paired.csv",index=False)
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
