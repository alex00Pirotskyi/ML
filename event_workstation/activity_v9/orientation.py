"""Orientation-aware validation on whole files. Pose is never a model input."""

import numpy as np

POSES = ("horizontal", "vertical", "reverse")
CUTOFFS = (25, 40, 60)
WEIGHTS = dict(soft=0.10, mid=0.25, strong=0.25, hold_rest=0.15, motion_rest=0.25)
MIN_FILES = 2
WORST_SHARE = 0.50
GAP_COST = 0.15
POSE_SHARE = 0.70


def balance(files, pose, protocol):
    """Optional bounded weight adjustment from the current training files alone."""
    unique, inverse = np.unique(files, return_inverse=True)
    factors = np.ones(len(unique))
    for kind in np.unique(protocol[unique]):
        mask = (protocol[unique] == kind) & (pose[unique] >= 0)
        ids = pose[unique[mask]]
        counts = np.bincount(ids, minlength=len(POSES))
        if counts.min() > 0:
            factors[mask] = np.clip(counts.mean() / counts[ids], 0.5, 2.0)
    return factors[inverse]


def summarize(measures):
    """Combine like protocols at the same cutoffs. Reward a higher performance floor."""
    sums = np.zeros(3)
    total = 0.0
    for name, row in measures.items():
        if min(row["files"].values()) < MIN_FILES:
            continue
        rates = np.array([row["rates"][pose] for pose in POSES])
        low = rates.min(axis=0)
        high = rates.max(axis=0)
        sums += WEIGHTS[name] * np.array([rates.mean(), low.mean(), (high - low).mean()])
        total += WEIGHTS[name]
    result = dict(cutoffs=list(CUTOFFS), measures=measures, mean=None, worst=None, gap=None, score=None)
    if total:
        mean, worst, gap = (sums / total).tolist()
        # GAP_COST < (1 - WORST_SHARE) / 3, so lowering a strong position
        # cannot improve the score merely by making positions more alike.
        score = mean - WORST_SHARE * (mean - worst) - GAP_COST * gap
        result.update(mean=mean, worst=worst, gap=gap, score=score)
    return result


def prepare(bench):
    """Precompute sample indices and equal-file weights once before the Optuna loop."""
    parts = []
    groups = []
    cursor = 0
    for name in WEIGHTS:
        if name in ("hold_rest", "motion_rest"):
            cells = np.flatnonzero(getattr(bench, name))
        elif name in bench.effort:
            long = bench.effort[name] & (bench.duration >= 500)
            cells = np.flatnonzero(bench.pos)[np.repeat(long, bench.length)]
        else:
            cells = np.empty(0, dtype=int)
        files = bench.frame_file[cells % bench.n]
        poses = bench.file_pose[files]
        weight = np.ones(len(cells)) if name == "motion_rest" else bench.dt[cells]
        for i, pose in enumerate(POSES):
            use = (poses == i) & (weight > 0)
            ids, inverse = np.unique(files[use], return_inverse=True)
            w = weight[use].astype("f8")
            if len(ids):
                w /= np.bincount(inverse, weights=w)[inverse] * len(ids)
            parts.append(cells[use])
            groups.append((name, pose, len(ids), slice(cursor, cursor + len(w)), w))
            cursor += len(w)

    def score(q):
        measures = {name: dict(files={}, rates={}) for name in WEIGHTS}
        for name, pose, count, sl, w in groups:
            measures[name]["files"][pose] = count
            rates = None
            if count:
                v = q[sl]
                rates = []
                for t in CUTOFFS:
                    # Unavailable scores cannot earn either kind of credit.
                    good = ((v >= 0) & (v < t)) if name.endswith("_rest") else (v >= t)
                    rates.append(float(w[good].sum()))
            measures[name]["rates"][pose] = rates
        return summarize(measures)

    return np.concatenate(parts), score


def loss(rmse, utility, oriented):
    """Fall back to pooled utility when no measure supports all three positions."""
    if oriented["score"] is not None:
        utility = (1 - POSE_SHARE) * utility + POSE_SHARE * oriented["score"]
    return rmse + 0.65 * (1.0 - utility)
