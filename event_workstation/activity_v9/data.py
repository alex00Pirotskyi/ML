"""Original spectra, native time and provenance. No downstream scores or states."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import re
import numpy as np
import pandas as pd

from .. import activity_labels as old, lp_activity as lp
from ..activity_v8.inventory import BAD_BAND, STRESS, signatures, fingerprint, read
from . import SCHEMA, TEACHER, FEATURES, SEED


def sources(repo):
    for name in (
        "DATA/DATA_LONG_PRESS",
        "DATA/DATA_TAP",
        "TAP_DATA_VALID",
        "TAP_DATA",
        "DATA_UNMATCHED",
    ):
        for p in sorted((repo / name).rglob("*.csv.gz")):
            if "__MACOSX" in p.parts:
                continue
            if name.startswith("DATA/"):
                kind = p.relative_to(repo / name).parts[0]
            else:
                kind = next(
                    (
                        k
                        for k in ("DISCONNECTED", "LOOSE", "TABLE", "BAND", "CONNECTED", "NOTHING")
                        if "_" + k + "_" in p.name.upper()
                    ),
                    "ARCHIVE",
                )
            yield p, kind


def inventory(folder, repo=lp.ROOT, progress=lambda *a: None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    overlap = set()
    sessions = set()
    records = []
    excluded = []
    files = list(sources(repo))
    for i, (p, kind) in enumerate(files):
        if i % 100 == 0:
            progress("Index original spectra", i, len(files))
        path = p.relative_to(repo).as_posix()
        try:
            raw = lp.source_bytes(p)
            if BAD_BAND in re.sub(b"[:-]", b"", path.encode().lower()) or any(
                x in raw.lower() for x in (b"de:ae:26:bc:cd:23", b"de-ae-26-bc-cd-23", BAD_BAND)
            ):
                raise ValueError("excluded band")
            key = sha256(raw).hexdigest()
            if key in seen:
                raise ValueError("duplicate content")
            seen.add(key)
            user = old.participant(p)
            match = re.search(r"20\d\d-\d\d-\d\d_\d\d-\d\d-\d\d", p.name)
            session = match[0] if match else key[:16]
            if (user, session) in sessions:
                raise ValueError("duplicate wearer session")
            meta, arrays = read(p, raw, spectra_only=True)
            sig = signatures(arrays["raw"])
            if any(v in overlap for v in sig):
                raise ValueError("overlap")
            overlap.update(sig[::8])
            sessions.add((user, session))
            hand = re.search(r"(left|right)hand", p.name, re.I)
            pose = re.search(r"_(horizontal|vertical|reverse)_", p.name, re.I)
            r = dict(
                meta,
                sha=key,
                user=user,
                session=session,
                fold=old.participant_fold(user),
                path=path,
                hand=hand[1].lower() if hand else None,
                pose=pose[1].lower() if pose else None,
                kind=kind,
                stress=kind in STRESS,
                quiet=kind in ("CONNECTED", "NOTHING"),
            )
            records.append(r)
            np.savez(folder / (key + ".npz"), **arrays)
        except (KeyError, OSError, EOFError, ValueError, pd.errors.ParserError) as exc:
            excluded.append(dict(path=path, reason=str(exc).split(":")[0][:120]))
    if not records:
        raise ValueError("No compatible original PSD recordings")
    inv = dict(
        schema=SCHEMA,
        teacher=TEACHER,
        features=FEATURES,
        seed=SEED,
        records=records,
        files=len(files),
        exclusions=dict(Counter(r["reason"] for r in excluded)),
    )
    inv["id"] = fingerprint(inv)
    lp.atomic_json(folder / "excluded.json", excluded)
    lp.atomic_json(folder / "inventory.json", inv)
    return inv
