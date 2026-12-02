#!/usr/bin/env python3
"""A zip of the labelled TAP and SWIPE recordings, to look at the labels by hand.

    python export_tap_labels.py                      # -> TAP_LABELED_legacy_<date>.zip in this folder
    python export_tap_labels.py out.zip --limit 3    # 3 recordings of TAP and of SWIPE (a quick check)
    make labels-zip                                  # the same with make train's LABELS (ZIP=out.zip to name it)

The zip holds nothing but TAP/<recording>.csv and SWIPE/<recording>.csv. Each is the recording as recorded
(DATA/DATA_TAP: every column, every row, the same text) with one column added at the end:

    tap_label   1  tap: the top of the tap's contact jolt, the rows make train teaches as a tap (a few rows per tap)
                0  not a tap
               -1  not taught; with --labels legacy only a whole recording the labeller does not trust (its pointer
                   and its signal disagree), which make train leaves out

The labels are made here by make train's labeller (build_tap_f1_dataset.py, the same --labels, default legacy) on
every row: the trainer's every-2nd-row thinning of TAP / SWIPE rows is not applied. The recordings are the ones the
fold roadmap (DATA/fold_roadmap_files.json) lists for training, so a copy of another recording is not in the zip.
Where make train's own labels are (DATA/DATA_TAP_F1/_build/labels), every recording is compared with them.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import gzip
import io
import itertools
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_tap_f1_dataset as B  # noqa: E402
import fold_split as FS  # noqa: E402

COLUMN = "tap_label"
FOLDERS = tuple(B.POS_FOLDERS)                   # TAP, SWIPE
CACHE = B.DEFAULT_OUT / "_build" / "labels"      # make train's labels (build_tap_f1_dataset.py, step 1)
ZIP_TIME = (1980, 1, 1, 0, 0, 0)                 # fixed member times: the same recordings and labels give the same zip


def _shown(p):
    p = Path(p)
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def with_column(text, y, name=COLUMN):
    """The CSV text with one column appended and nothing else changed; None when its lines are not one row each
    (a blank or multi-line row: the caller writes the recording through pandas then)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) - 1 != len(y) or any(not line.strip() for line in lines[1:]):
        return None
    if name in lines[0].rstrip("\r").split(","):
        return None
    add = lambda line, v: f"{line[:-1]},{v}\r" if line.endswith("\r") else f"{line},{v}"
    rows = itertools.chain([add(lines[0], name)], map(add, lines[1:], np.asarray(y).tolist()))
    return "\n".join(rows) + "\n"


def labelled_csv(job):
    """(rel, CSV bytes or None, info) of one recording: the recording + tap_label"""
    rel, preset, cache = job
    folder = Path(rel).parent.name
    info = dict(rel=rel, folder=folder)
    try:
        src = B._source(rel)
        raw = src.read_bytes()
        if src.name.endswith(".gz"):
            raw = gzip.decompress(raw)
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        y, q = B.labels(df, folder, src.name, preset, src)       # exactly build_tap_f1_dataset.label_one's call
        y = np.asarray(y, np.int8)
        if len(y) != len(df):
            raise RuntimeError(f"{len(y)} labels for {len(df)} rows")
        text = with_column(raw.decode("utf-8", errors="surrogateescape"), y)
        if text is None:
            df[COLUMN] = y
            text = df.to_csv(index=False)
        same = None
        if cache:
            c = Path(cache) / folder / (Path(rel).name + ".npy")
            if c.exists() and c.stat().st_mtime >= src.stat().st_mtime:
                same = bool(np.array_equal(np.load(c), y))
        starts = (y == 1) & (np.r_[np.int8(0), y[:-1]] != 1)
        info.update(rows=int(len(y)), tap_rows=int((y == 1).sum()), taps=int(starts.sum()),
                    left_out=bool(len(y) and (y < 0).all()), tier=str(q.get("tier", "") or ""), same=same)
        return rel, text.encode("utf-8", errors="surrogateescape"), info
    except Exception as exc:  # reported at the end; the other recordings still go into the zip
        info["error"] = f"{type(exc).__name__}: {exc}"
        return rel, None, info


def _run(jobs, workers):
    """labelled_csv over the jobs in order, with at most 4 x workers recordings in memory"""
    if workers <= 1:
        yield from map(labelled_csv, jobs)
        return
    with ProcessPoolExecutor(workers, mp_context=B._ctx()) as ex:
        it = iter(jobs)
        pending = collections.deque(ex.submit(labelled_csv, j) for j in itertools.islice(it, 4 * workers))
        while pending:
            res = pending.popleft().result()
            for j in itertools.islice(it, 1):
                pending.append(ex.submit(labelled_csv, j))
            yield res


def export(out=None, preset=B.DEFAULT_LABELS, limit=0, workers=None, log=print):
    """Write the zip of the labelled TAP / SWIPE recordings; returns one info dict per recording."""
    t0 = time.time()
    out = Path(out) if out else ROOT / f"TAP_LABELED_{preset}_{dt.date.today():%Y%m%d}.zip"
    client = FS.load_roadmap(B.DATA / "fold_roadmap_files.json", B.DATA)
    recs = [r for r in client.get_records("DATA_TAP") if r.category in FOLDERS]
    if limit:
        seen, keep = collections.Counter(), []
        for r in recs:
            seen[r.category] += 1
            if seen[r.category] <= int(limit):
                keep.append(r)
        recs = keep
    copies = unknown = 0                         # recordings on disk the zip leaves out
    for p in (p for f in FOLDERS for p in sorted((B.DATA / "DATA_TAP" / f).glob("*.csv*"))):
        try:
            copies += bool(client.get_file_info(p, "DATA_TAP").exclude_from_training)
        except FS.RoadmapError:
            unknown += 1
    cache, note = None, ""
    sig = CACHE / "signature.json"
    if sig.exists():
        try:
            current = json.loads(sig.read_text()).get("signature") == B.label_signature(preset)["signature"]
        except (OSError, ValueError):
            current = False
        if current:
            cache = str(CACHE)
        else:
            note = (f"  {_shown(CACHE)} holds labels of other settings or an older labeller: the last make "
                    f"train may have taught other labels than these")

    jobs = [(B._rel(r), preset, cache) for r in recs]
    n = int(workers or min(16, max(1, (os.cpu_count() or 2) - 1)))
    log(f"[labels-zip] {len(jobs)} TAP / SWIPE recordings, labels {preset}, {n} process(es) -> {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    infos = []
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, (rel, data, info) in enumerate(_run(jobs, n), 1):
                infos.append(info)
                if data is not None:
                    zi = zipfile.ZipInfo(f"{info['folder']}/{Path(rel).name}", ZIP_TIME)
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zi.external_attr = 0o644 << 16
                    zf.writestr(zi, data)
                if i % 250 == 0:
                    log(f"  {i}/{len(jobs)} recordings, {time.time() - t0:.0f} s")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    log(summary(out, infos, copies, unknown, cache, note, time.time() - t0))
    return infos


def summary(out, infos, copies, unknown, cache, note, secs):
    ok = [x for x in infos if "error" not in x]
    lines = [f"[labels-zip] {out}: {len(ok)} recordings, {out.stat().st_size / 1e6:.0f} MB, {secs / 60:.1f} min",
             f"  {COLUMN}: 1 tap (the top of its contact jolt) / 0 not a tap / -1 left out"]
    for f in FOLDERS:
        g = [x for x in ok if x["folder"] == f]
        if g:
            tiers = collections.Counter(x["tier"] for x in g if x["tier"])
            lines.append(f"  {f:<6}{len(g):6d} recordings, {sum(x['taps'] for x in g):6d} taps, "
                         f"{sum(x['tap_rows'] for x in g):7d} tap rows of {sum(x['rows'] for x in g):9d}"
                         + (f"; {', '.join(f'{k} {v}' for k, v in tiers.most_common())}" if tiers else ""))
    if any(x["tier"] for x in ok):
        lines.append("  (clean: pointer and signal agree; repaired: the labeller fixed the pointer, a 2nd tap inside one "
                     "press or a tap the pointer missed; weak: they agree on under 60 % of the presses; broken: left out)")
    whole = ["/".join(Path(x["rel"]).parts[-2:]) for x in ok if x["left_out"]]
    if whole:
        lines.append(f"  left out whole ({COLUMN} -1 on every row), {len(whole)}:")
        lines += [f"    {w}" for w in whole[:100]] + (["    ..."] if len(whole) > 100 else [])
    if copies:
        lines.append(f"  not in the zip: {copies} copies of another recording (the roadmap leaves them out of training)")
    if unknown:
        lines.append(f"  not in the zip: {unknown} recordings the fold roadmap does not list yet; run "
                     f"python fold_split.py build (make train does) and export again")
    if cache:
        cmp = [x["same"] for x in ok if x["same"] is not None]
        lines.append(f"  the same labels as make train's ({_shown(cache)}): {sum(cmp)} of {len(cmp)}"
                     + (f" ({len(ok) - len(cmp)} not labelled there yet)" if len(cmp) < len(ok) else ""))
    elif note:
        lines.append(note)
    errs = [x for x in infos if "error" in x]
    if errs:
        lines.append(f"  FAILED, not in the zip: {len(errs)}: "
                     + "; ".join(f"{x['rel']}: {x['error']}" for x in errs[:5]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", help="the zip to write (default: TAP_LABELED_<labels>_<date>.zip in this folder)")
    ap.add_argument("--labels", default=os.environ.get("TAP_F1_LABELS", B.DEFAULT_LABELS), choices=B.LABELLERS,
                    help="make train's LABELS (default legacy)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N recordings of TAP and of SWIPE")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: up to 16)")
    a = ap.parse_args(argv)
    infos = export(a.out, a.labels, a.limit, a.workers or None)
    return 1 if any("error" in x for x in infos) else 0


if __name__ == "__main__":
    sys.exit(main())
