"""Compare trained models at thresholds chosen exclusively on development files."""

import numpy as np

from .. import lp_activity as lp
from ..activity_v8.inventory import fingerprint
from . import MODEL_SCHEMA, BINARY_SCHEMA, evaluate, metrics, orientation

TARGETS = (75, 80, 85, 90, 95)


def freeze(bench, scores):
    """Highest positive integer cutoff meeting BOTH coverage floors in OOF replay."""
    cov = evaluate.fixed_cutoffs(bench, scores, bench.frame_file)["coverage"]
    points = {}
    for target in TARGETS:
        for t in range(100, 0, -1):
            pair = {k: cov[k][t] if k in cov else None for k in ("mid", "strong")}
            if all(v is not None and v >= target / 100 for v in pair.values()):
                points[str(target)] = dict(threshold=t, development=pair)
                break
    return points


def measure(local, q, points, fixed):
    """Held-out C replay. Treat missing scores as gaps in an observed hold."""
    values = q.T.ravel()
    position = local.file_pose[local.frame_file]
    moving = np.flatnonzero(local.motion_rest)
    move_pose = position[moving % local.n]
    holds = {}
    core = np.zeros_like(local.b, bool)
    for kind, mask in local.effort.items():
        use = mask & (local.duration >= 500)
        if kind in ("mid", "strong"):
            core |= use
        holds[kind] = np.flatnonzero(local.pos)[np.repeat(use, local.length)]

    def rate(live, indices):
        w = local.dt[indices]
        return float(w[live[indices]].sum(dtype="f8") / w.sum(dtype="f8")) if w.sum() else None

    result = {}
    for target, point in points.items():
        t = point["threshold"]
        live = values >= t
        # Longest consecutive below-cutoff gap per mid/strong electrode interval.
        gaps = np.zeros(len(local.b))
        start, end = metrics.edges(local.pos & ~live, local.gap)
        duration = local.t[end - 1] - local.t[start] + local.dt[end - 1]
        np.maximum.at(gaps, local.b.searchsorted(start, side="right") - 1, duration)
        poses = {}
        for i, pose in enumerate(orientation.POSES):
            mv = moving[move_pose == i]
            cells = {k: ix[position[ix % local.n] == i] for k, ix in holds.items()}
            poses[pose] = dict(
                coverage={k: rate(live, ix) for k, ix in cells.items()},
                files={k: len(np.unique(local.frame_file[ix % local.n])) for k, ix in cells.items()},
                motion_rest_high=float(live[mv].mean()) if len(mv) else None,
                motion_files=len(np.unique(local.frame_file[mv % local.n])),
            )
        result[target] = dict(
            **point,
            coverage={k: curve[t] for k, curve in fixed["coverage"].items()},
            motion_rest_high=fixed["motion_rest_high"][t],
            motion_samples=len(moving),
            quiet_high=fixed["occupancy"][t],
            gap_p90_ms=float(np.percentile(gaps[core], 90)) if core.any() else None,
            holds=int(core.sum()),
            poses=poses,
        )
    return result


def identity(folder, report):
    """Labels, actual fold assignments, eligible samples and evaluation must agree."""
    manifest = lp.read_json(folder / "manifest.json")
    snap = report["snapshot"]
    return dict(
        snapshot=snap["id"], manifest=fingerprint([manifest["columns"], manifest["records"]]),
        reviews=manifest["review_sha256"], labels=snap["target_sha256"],
        queue=snap["queue_sha"], features=report["features"], seed=report["seed"],
        sample=report["sampling"]["selection_sha256"], training_rows=report["training_rows"],
        evidence=report["selection_evidence"], test=report["historical"]["frame_sha256"],
    )


def pair(regression, binary):
    runs = []
    reference = None
    for folder, schema in ((regression, MODEL_SCHEMA), (binary, BINARY_SCHEMA)):
        report = lp.read_json(folder / "report.json")
        if report["schema"] != schema or "matched" not in report:
            raise ValueError("This run predates matched comparisons. Train both from one snapshot.")
        key = identity(folder, report)
        if reference is not None and key != reference:
            changed = ", ".join(k for k in key if key[k] != reference[k])
            raise ValueError(f"Different {changed}. Choose matching runs or train both together.")
        reference = key
        runs.append(dict(
            model=report["winner"], run="reference" if folder.name == "binary_reference" else folder.name,
            trials=report["trials"],
            completed=report["completed"], best=report["chosen"]["number"],
            arm=report["parity"]["arm"], points=report["matched"],
            orientation=report["historical"]["orientation"], field=report["field"],
            test_files=report["historical"]["files"],
        ))
    return dict(identity=reference, models=runs)
