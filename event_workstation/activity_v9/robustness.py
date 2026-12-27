"""Optional post-selection checks of two compiled headers on a frozen V12 snapshot."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import lp_activity as lp
from . import export, labels, regression, stability, timing, train, versions
from .rest import Exposure


def shift(raw, db):
    """Change the power of each channel before log encoding. Preserve sentinel codes."""
    step = np.log(10) / 10000
    factor = 10 ** (np.asarray(db, dtype=float)[:, None] / 10)
    scaled = np.log1p(np.expm1(raw * step) * factor) / step
    return np.where(
        (raw == 0) | (raw == 65535), raw, np.clip(np.rint(scaled), 1, 65534)
    ).astype("u2")


def transitions(events, scores):
    """Changes across 50 and 75 per second of hold interior, file-balanced."""
    peak = scores.max(axis=1)
    output = {}
    for name in ("soft", "mid", "strong"):
        if name not in events.groups:
            continue
        ids, weights = events.groups[name]
        rates = []
        for i in ids:
            span = slice(events.start[i], events.end[i])
            values = peak[events.take[span][events.core[span]]]
            flips = sum(np.count_nonzero(np.diff(values >= cut)) for cut in (50, 75))
            rates.append(flips * events.hz / max(1, len(values) - 1))
        output[name] = float(np.average(rates, weights=weights))
    return output


def run(snapshot, candidate):
    manifest, arrays = labels.load(snapshot)
    report = lp.read_json(candidate / "report.json")
    frozen = lp.read_json(candidate / "manifest.json")
    if (
        manifest["id"] != report["snapshot"]
        or manifest["queue_id"] != frozen["queue_sha"]
    ):
        raise ValueError("Rebuild the original snapshot for this run")
    arrays = labels.adjudicate(
        manifest, arrays, lp.read_json(candidate / "reviews.json")
    )
    meta = train.index(manifest, arrays)
    idx = np.flatnonzero((meta["fold"] == 0) & ~meta["stress"])
    markers, skipped = timing.load_markers(manifest, test=True)
    raw = arrays["raw"][idx]
    parts = {}
    output = {"snapshot": manifest["id"], "cases": parts}
    with TemporaryDirectory() as tmp:
        runners = []
        for version, folder in (
            (versions.V111, versions.V111.reference),
            (versions.V12, candidate),
        ):
            sub = Path(tmp) / version.mode
            sub.mkdir()
            path = regression.validate(folder, version)
            runners.append(export.compile_stream(path, sub))
        for name, db in (
            ("original", None),
            ("lower", (-3, -3, -3)),
            ("higher", (3, 3, 3)),
            ("uneven", (-3, 0, 3)),
        ):
            signal = raw if db is None else shift(raw, db)
            outputs = [
                f(signal, meta["reset"][idx], meta["counted"][idx])[1] for f in runners
            ]
            if db is None:
                valid = np.zeros((len(arrays["t"]), 3), bool)
                valid[idx] = outputs[1] >= 0
                events = timing.prepare(
                    manifest, arrays, valid, markers, test=True, skipped=skipped
                )
                if (
                    not events.windows
                    or len(events.windows)
                    != report["models"]["v12"]["timing"]["events"]
                ):
                    raise ValueError("Missing source recordings for replay")
                loc = idx.searchsorted(events.frames)
                np.testing.assert_array_equal(idx[loc], events.frames)
                check = stability.Stability(events)
            part = {"gain_db": db, "changes": stability.changes(*outputs)}
            for version, scores in zip(("v11.1", "v12"), outputs):
                # Freeze interval membership before perturbation. Lost validity
                # contributes zero activity, just as in the public firmware API.
                q = np.maximum(scores[loc], 0)
                stats = check.measure(q)
                groups = events.measure(q)["groups"]
                for k, rate in transitions(events, q).items():
                    stats[k].update(
                        crossings_per_s=rate, coverage=groups[k]["coverage"]
                    )
                exposure = Exposure(arrays, meta, idx, scores >= 0)
                quiet = exposure.measure(scores)["quiet"]
                part[version] = {"holds": stats, "quiet": quiet}
                if db is None:
                    original = report["models"][version]
                    if quiet != original["exposure"]["quiet"]:
                        raise ValueError("Quiet exposures changed before gain sweep")
                    for k, row in stats.items():
                        if (
                            row["coverage"]
                            != original["timing"]["groups"][k]["coverage"]
                        ):
                            raise ValueError("Hold coverage changed before gain sweep")
            if (
                db is None
                and part["changes"] != report["models"]["v11.1"]["changes_in_v12"]
            ):
                raise ValueError(
                    "Compiled headers did not reproduce the original comparison"
                )
            parts[name] = part
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--run", type=Path, default=versions.V12.reference)
    args = parser.parse_args()
    print(json.dumps(run(args.snapshot, args.run), indent=2, allow_nan=False))
