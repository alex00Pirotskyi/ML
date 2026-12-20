"""Replay connected-to-off splices through a compiled LP activity header.

Run python -m event_workstation.activity_contact_replay LP_ACTIVITY.h
with optional --compare old/LP_ACTIVITY.h. These are separate recordings
spliced to test a change of contact, not captured transition timestamps.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import activity_labels as labels, activity_psd as psd, lp_activity as activity
from .activity_replay import compile_replay, THRESHOLD

HOT = .8
KINDS = ("DISCONNECTED", "TABLE")
SPLITS = ("reserved", "dev", "all")


def _orientation(path):
    found = re.search(r"_(horizontal|vertical|reverse)_", path.name, re.I)
    return found[1].lower() if found else None


def _recordings(data, split):
    seen = set()
    for kind, path in activity.source_files(data):
        if kind not in ("CONNECTED", *KINDS):
            continue
        raw = activity.source_bytes(path)
        digest = hashlib.sha256(raw).digest()
        if digest in seen:
            continue
        seen.add(digest)
        user = labels.participant(path)
        if kind == "DISCONNECTED" and split != "all":
            if (labels.participant_fold(user) == 0) != (split == "reserved"):
                continue
        fields = set(psd.RAW) | {"Timestamp", "MonotonicTimeUs", "psd_mean_applied"}
        df = pd.read_csv(io.BytesIO(raw), usecols=fields.__contains__, low_memory=False)
        if "psd_mean_applied" in df and not pd.to_numeric(df["psd_mean_applied"], errors="coerce").eq(0).all():
            raise ValueError("Expected original log PSD codes for replay: " + path.name)
        codes = psd.codes(df)
        ix = psd.transitions(codes)
        t = activity._time_ms(df)[ix]
        yield kind, user, _orientation(path), t - t[0], codes[ix]


def _window(records, start):
    maxima = []
    hot = 0
    for _, _, t, scores in records:
        keep = t >= start
        active = scores[keep] >= HOT
        hot += int(np.any(active[1:] & active[:-1] & (np.diff(t[keep]) <= 65)[:, None]))
        maxima.append(scores[keep].max(axis=1))
    values = np.concatenate(maxima) if maxima else np.empty(0)
    return dict(frames=len(values), two_frame_hot_recordings=hot,
                median_max=float(np.median(values)) if len(values) else None,
                pct_at_least_080=float(100 * np.mean(values >= HOT)) if len(values) else None,
                pct_at_least_015=float(100 * np.mean(values >= THRESHOLD)) if len(values) else None)


def _summary(records):
    matched = Counter(match for _, match, _, _ in records)
    return dict(recordings=len(records), participant_groups=len({user for user, *_ in records}),
                matched_person_orientation=matched["both"], matched_person_only=matched["person"],
                unmatched_person=matched["fallback"],
                worst_first_250ms=max((float(s[t < 250].max()) for _, _, t, s in records), default=None),
                after_250ms=_window(records, 250), after_1s=_window(records, 1000))


def evaluate_contact(header, data=activity.DATA, split="reserved"):
    """Splice the full quiet prelude and off sequence with no intervening reset."""
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS}")
    header = Path(header)
    connected, groups = {}, {kind: [] for kind in KINDS}
    with TemporaryDirectory() as tmp:
        run = compile_replay(header, Path(tmp))
        # source_files yields CONNECTED first and sorts filenames for repeatable fallback.
        for kind, user, orientation, t, codes in _recordings(data, split):
            if kind == "CONNECTED":
                connected.setdefault((user, orientation), codes)
                continue
            if not connected:
                raise ValueError("Contact replay needs a CONNECTED prelude")
            if orientation and (user, orientation) in connected:
                prelude, match = connected[user, orientation], "both"
            else:
                same_user = next((v for (u, _), v in connected.items() if u == user), None)
                if same_user is None:
                    prelude, match = next(iter(connected.values())), "fallback"
                else:
                    prelude, match = same_user, "person"
            stream = np.concatenate((prelude, codes))
            scores = np.empty((len(stream), 3), np.float32)
            run(len(stream), stream, scores)
            if not np.all((scores >= 0) & (scores <= 1)):
                raise ValueError("Invalid output in compiled activity contact replay")
            groups[kind].append((user, match, t, scores[len(prelude):]))
    return dict(header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(), split=split,
                protocol="Synthetic splice from CONNECTED to a separate recording without reset. "
                         "Split applies to DISCONNECTED only, where at least one channel is off. "
                         "TABLE uses all fully off recordings. Percentages pool frame maxima over three channels. "
                         "Hot pairs require the same electrode at or above 0.80 twice within 65 ms.",
                groups={k: _summary(records) for k, records in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="reserved")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    result = evaluate_contact(args.header, split=args.split)
    if args.compare:
        result = dict(current=result, previous=evaluate_contact(args.compare, split=args.split))
    print(json.dumps(result, indent=2, allow_nan=False))
