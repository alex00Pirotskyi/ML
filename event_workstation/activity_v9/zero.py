"""Train the optional V10.2 quiet filter. All parameter selection uses file folds 1 to 4."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .. import lp_activity as lp
from . import (
    ROOT,
    LITE_OBJECTIVE,
    encoder,
    export,
    labels,
    metrics,
    oracle,
    replay,
    soft,
    timing,
    train,
    zero_runtime,
)

from .versions import EXPERIMENTAL

SCHEMA = EXPERIMENTAL.schema
BASE_TRIAL = 246
EFFORT = ("strong", "mid", "soft")
SEED = 9103


def fit_base(m, a, meta, x, valid, plan, folder, progress):
    reference = lp.read_json(ROOT / "lite_reference" / "report.json")
    chosen = reference["chosen"]
    if reference["objective"] != LITE_OBJECTIVE or chosen["number"] != BASE_TRIAL:
        raise ValueError("Expected the V10.2 trial 246 configuration")
    sample = soft.select(m, a, plan)
    fold = meta["fold"][sample // 3]
    if set(np.unique(fold)) != set(train.FOLDS) or meta["stress"][sample // 3].any():
        raise ValueError("Need labelled recordings in all four development folds")
    selections = {}
    for f in train.FOLDS:
        progress("V10.2 · RFE on training files", f, len(train.FOLDS))
        cells = sample[fold != f]
        y = plan["target"][cells]
        w = train.weights(y, meta["file"][cells // 3], plan, cells)
        choices = train.common.eliminate(
            x.reshape(-1, x.shape[-1])[cells], y, w, train.WIDTHS, train.threads(), binary=True
        )
        selections[str(f)] = {str(width): indices.tolist() for width, indices in choices.items()}
    lp.atomic_json(folder / "fold_rfe.json", selections)
    study = dict(completed=[chosen], objective=LITE_OBJECTIVE)
    fitted = train.refit(m, a, meta, x, valid, plan, folder, study, progress, binary=True)
    return fitted, chosen["params"], soft.audit(m, plan, sample)


def examples(m, a, meta, x, valid, intervals):
    """Classify supported active interiors vs provisional quiet and a sample of local rest."""
    allowed = (meta["fold"] > 0) & ~meta["stress"]
    eligible = valid.astype(bool) & (allowed & (a["t"] >= 1000))[:, None]
    interior = np.zeros(len(x), bool)
    for fid, kind, _, down, up, *_ in intervals.windows:
        if kind not in (*EFFORT, "drag"):
            continue
        record = m["records"][fid]
        start = record["offset"]
        left, right = a["t"][start : start + record["frames"]].searchsorted([down + 200, up - 180])
        interior[start + left : start + right] = True
    positive = interior[:, None] & (a["y"] == labels.ACTIVE)
    quiet = meta["quiet"][:, None]
    resting = np.isin(
        meta["protocol"], [i for i, k in enumerate(meta["kinds"]) if k in (*soft.HOLDS, *soft.MOVING)]
    )
    rest = resting[:, None] & (a["y"] == labels.REST)
    # Preserve the original draws in recording order. Only eligible development rows can be selected.
    sampled = np.random.default_rng(831).random(valid.shape) < 0.20
    use = positive | quiet | (rest & sampled)
    manual = a.get("manual")
    if manual is not None:
        use = np.where(manual, np.isin(a["y"], [labels.ACTIVE, labels.REST]), use)
        positive |= manual & (a["y"] == labels.ACTIVE)
    cells = np.flatnonzero(use & eligible)
    files = meta["file"][cells // 3]
    y = positive.ravel()[cells]
    is_quiet = meta["quiet"][cells // 3] & ~y
    matrix = zero_runtime.features(x[cells // 3, cells % 3])
    augmented = matrix.copy()
    augmented[is_quiet, :3] += 2.25
    augmented[is_quiet, 4:6] += 1.3
    augmented[is_quiet, 13:15] += 1.3
    augmented[y, :15] *= 0.72
    return matrix, np.clip(augmented, -6, 8), y, files, is_quiet, meta["fold"][cells // 3]


def fit_linear(data, meta, x, progress):
    matrix, augmented, y, files, quiet, folds = data
    if not np.isin(folds, train.FOLDS).all():
        raise ValueError("A reserved file entered the quiet classifier")
    ids = files * 2 + y
    w = 1 / np.bincount(ids)[ids]
    for mask, mass, label in [(y, 1.0, "active"), (quiet, 1.0, "quiet"), (~(quiet | y), 0.18, "rest")]:
        if not mask.any():
            raise ValueError(f"Missing {label} examples in the development snapshot")
        w[mask] *= 100.0 / w[mask].sum() * mass
    oof = np.zeros(x.shape[:2], dtype="f4")
    # Exclude each validation fold from fitting. Fold zero denotes the final refit on all development rows.
    for i, fold in enumerate((*train.FOLDS, 0), 1):
        progress("Fit experimental quiet classifier", i, 5)
        tr = folds != fold
        if not quiet[tr].any() or not y[tr].any():
            raise ValueError("Need quiet and hold examples across multiple development folds")
        clf = LogisticRegression(C=0.3, max_iter=300, tol=0.00001)
        with threadpool_limits(limits=1, user_api="blas"):
            clf.fit(
                np.vstack([matrix[tr], augmented[tr]]), np.tile(y[tr], 2), sample_weight=np.tile(w[tr], 2)
            )
        coef = clf.coef_[0].astype("f4")
        bias = np.float32(clf.intercept_[0])
        if fold:
            rows = np.flatnonzero((meta["fold"] == fold) & ~meta["stress"])
            for j in range(0, len(rows), 30000):
                sl = rows[j : j + 30000]
                oof[sl] = zero_runtime.score(x[sl], coef, bias)
    return oof, coef, bias


class Exposure:
    """Equal weight per file, observed time per frame. Exclude warm-up, gaps and incomplete channels."""

    def __init__(self, a, meta, rows, valid):
        dt = np.diff(a["t"][rows], append=0)
        usable = (a["t"][rows] >= 1000) & valid.all(axis=1) & (dt > 0) & (dt <= 60)
        usable &= np.r_[~a["gap"][rows][1:], False]
        usable &= np.r_[np.diff(meta["file"][rows]) == 0, False]
        protocols = np.isin(
            meta["protocol"][rows], [i for i, k in enumerate(meta["kinds"]) if k in soft.HOLDS]
        )
        self.groups = {}
        quiet = meta["quiet"][rows].copy()
        if "manual" in a:
            quiet &= ~(a["manual"][rows] & (a["y"][rows] != labels.REST)).any(axis=1)
        for label, mask in (
            ("quiet", quiet),
            ("between", protocols & (a["y"][rows] == labels.REST).all(axis=1)),
        ):
            cells = np.flatnonzero(usable & mask)
            _, groups = np.unique(meta["file"][rows[cells]], return_inverse=True)
            weights = dt[cells] / np.bincount(groups, weights=dt[cells])[groups]
            self.groups[label] = (cells, groups, weights)

    def measure(self, q):
        result = {}
        for name, (cells, groups, weights) in self.groups.items():
            if not len(cells):
                result[name] = None
                continue
            # A score of zero is exact since the gate closes before falling below 5/100.
            high = q[cells].max(axis=1)
            zero = np.bincount(groups, weights=weights * (high == 0))
            above = np.bincount(groups, weights=weights * (high >= 25))
            result[name] = dict(
                files=len(zero),
                zero=float(zero.mean()),
                high=float(above.mean()),
                worst=float(np.sort(zero)[: (len(zero) + 3) // 4].mean()),
            )
        return result


def worst_coverage(q, replay):
    """Average coverage in the weakest quarter of files for each hold strength."""
    active = (q.max(axis=1) >= 25)[replay.take]
    duration = np.maximum(1, np.add.reduceat(replay.core, replay.start))
    covered = np.add.reduceat(active & replay.core, replay.start) / duration
    result = {}
    for kind in EFFORT:
        indices = replay.groups[kind][0]
        _, ids = np.unique(replay.files[indices], return_inverse=True)
        avg = np.bincount(ids, weights=covered[indices]) / np.bincount(ids)
        result[kind] = float(np.sort(avg)[: (len(avg) + 3) // 4].mean())
    return result


def objective(exposure, groups, worst, drift, weak):
    """Bench study v1. This utility is not a probability and can exceed 1."""
    quiet = exposure["quiet"]
    value = 0.25 * (0.50 * quiet["zero"] + 0.30 * (1 - quiet["high"]) + 0.20 * quiet["worst"])
    rest = exposure["between"]
    if rest:
        value += 0.13 * (0.45 * rest["zero"] + 0.55 * (1 - rest["high"]))
    for k, weight, target, survive in (
        ("strong", 0.235, 0.945, 0.69),
        ("mid", 0.235, 0.94, 0.68),
        ("soft", 0.05, 0.76, 0.18),
    ):
        g = groups[k]
        value += weight * (
            0.32 * g["coverage"] + 0.25 * g["survival"] + 0.33 * g["timely"] + 0.10 * g["quiet_200_400"]
        )
        value -= weight * (1.8 * max(0, target - g["coverage"]) + 0.8 * max(0, survive - g["survival"]))
    for k in ("drag", "swipe"):
        g = groups[k]
        value += 0.09 * (0.85 * g["timely"] + 0.15 * g["quiet_200_400"])
    value += 0.15 * (worst["strong"] + worst["mid"]) + 0.07 * worst["soft"]
    value += 0.19 * drift
    for k in ("strong", "mid"):
        value -= 0.30 * max(0, 0.90 - weak[k]["coverage"]) + 0.10 * max(0, 0.60 - weak[k]["survival"])
    value -= 0.13 * max(0, 0.65 - weak["soft"]["coverage"])
    return float(value)


def search(a, meta, x, valid, dev, oof, logits, intervals, trials, progress):
    files = np.unique(np.r_[intervals.files, meta["file"][dev][meta["quiet"][dev]]])
    select = np.flatnonzero(np.isin(meta["file"][dev], files))
    rows = dev[select]
    if not np.isin(meta["fold"][rows], train.FOLDS).all() or meta["stress"][rows].any():
        raise ValueError("Non-development recording entered filter tuning")
    at = rows.searchsorted(intervals.frames)
    np.testing.assert_array_equal(rows[at], intervals.frames)
    streams = zero_runtime.pack(
        x[rows], a["raw"][rows], meta["reset"][rows], meta["counted"][rows], oof[select], logits[rows]
    )
    exposure = Exposure(a, meta, rows, valid[rows])
    cells, _, weight = exposure.groups["quiet"]
    if not len(cells):
        raise ValueError("Need valid quiet data after the first second")
    # These are feature-level sensitivity checks. Neither changes the recording or the frozen labels.
    low = streams.copy()
    low[:, :, 1:5] *= 0.65
    quiet_rows = np.flatnonzero(meta["quiet"][rows])
    drifted = streams[quiet_rows].copy()
    drifted[:, :, 1:5] += np.minimum(1.0, a["t"][rows[quiet_rows]] / 3500)[:, None, None] * 3.0
    check = quiet_rows.searchsorted(cells)

    def trial(t):
        params = {name: t.suggest_float(name, *limits) for name, limits in zero_runtime.PARAMETERS.items()}
        q = zero_runtime.apply(streams, params)
        g = intervals.measure(q[at])["groups"]
        observed = exposure.measure(q)
        worst = worst_coverage(q[at], intervals)
        drift = float(
            np.average(zero_runtime.apply(drifted, params)[check].max(axis=1) == 0, weights=weight)
        )
        weak = intervals.measure(zero_runtime.apply(low, params)[at])["groups"]
        t.set_user_attr("exposure", observed)
        t.set_user_attr("timing", g)
        t.set_user_attr("drift_zero", drift)
        t.set_user_attr("worst", worst)
        t.set_user_attr(
            "attenuated",
            {k: dict(coverage=weak[k]["coverage"], survival=weak[k]["survival"]) for k in EFFORT},
        )
        return objective(observed, g, worst, drift, weak)

    def status(study, t):
        progress(
            f"Experimental filter · Optuna · best utility {study.best_value:.5f}", t.number + 1, trials
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(trial, n_trials=trials, callbacks=[status])
    log = [
        dict(number=t.number + 1, utility=t.value, params=t.params, **t.user_attrs) for t in study.trials
    ]
    return log[study.best_trial.number], log


def prepare(m, a, meta, x, valid, plan, intervals, folder, trials, progress):
    if not 1 <= trials <= 100000:
        raise ValueError("Invalid filter trial count")
    missing = set((*EFFORT, "drag", "swipe")) - set(intervals.groups if intervals.windows else ())
    if missing:
        raise ValueError(
            f"Missing development pointer intervals for {', '.join(sorted(missing))}. Rebuild from original PSD recordings."
        )
    if not (meta["quiet"] & (meta["fold"] > 0)).any():
        raise ValueError("Experimental training requires CONNECTED or NOTHING files")
    fitted, config, sampling = fit_base(m, a, meta, x, valid, plan, folder, progress)
    model, cols, count, dev, oof = fitted
    data = examples(m, a, meta, x, valid, intervals)
    logits, coef, bias = fit_linear(data, meta, x, progress)
    chosen, log = search(a, meta, x, valid, dev, oof, logits, intervals, trials, progress)
    lp.atomic_json(
        folder / "trials.json", dict(schema=SCHEMA, seed=SEED, direction="maximize", completed=log)
    )
    y, quiet = data[2], data[4]
    selection = dict(
        schema=SCHEMA,
        base_trial=BASE_TRIAL,
        base_params=config,
        inputs=cols,
        training_rows=count,
        sampling=sampling,
        trials=trials,
        chosen=chosen,
        linear=dict(
            columns=list(zero_runtime.COLUMNS),
            weights=coef.tolist(),
            bias=float(bias),
            active=int(y.sum()),
            quiet=int(quiet.sum()),
            rest=int((~(y | quiet)).sum()),
        ),
    )
    lp.atomic_json(folder / "selection.json", selection)
    return model, selection


PROBE = """
#include "LP_ACTIVITY.h"
uint8_t update(const t_core *core,float *out,int counted,int reset){
    if(reset)lp_activity_reset();
    lp_activity_v10_update(core,counted,out);
    return lp_activity_get_zero_candidate(out+3);
}
"""


def finish(m, a, meta, x, valid, folder, model, selection, rows, progress):
    """Selection is complete. Both scores must agree with the generated firmware on fold 0."""
    if lp.read_json(folder / "selection.json") != selection:
        raise ValueError("Experimental selection changed before replay")
    progress("Export and verify both outputs", 0, 1)
    cols = selection["inputs"]
    params = selection["chosen"]["params"]
    linear = selection["linear"]
    coef = np.asarray(linear["weights"], "f4")
    bias = np.float32(linear["bias"])
    payload = export.write_header(
        folder, model, cols, binary=True, timed=True, lite=True, experimental=(coef, bias, params)
    )
    model.booster_.save_model(str(folder / "model.txt"))
    header = folder / "LP_ACTIVITY.h"
    test = np.flatnonzero((meta["fold"] == 0) & ~meta["stress"])
    if not len(test):
        raise ValueError("No test recordings in fold 0")
    tx = x[test]
    measured = valid[test].astype(bool)
    raw = a["raw"][test]
    reset = meta["reset"][test]
    counted = meta["counted"][test]
    matrix = np.ascontiguousarray(tx.reshape(-1, tx.shape[-1])[:, cols])
    p = oracle.probability(oracle.predict(model, matrix)).reshape(-1, 3)
    scores = np.where(measured, p, -1.0)
    inputs = zero_runtime.pack(tx, raw, reset, counted, scores, zero_runtime.score(tx, coef, bias))
    expected = {"base": metrics.quantize(scores), "candidate": zero_runtime.apply(inputs, params)}
    progress("Compare quiet time and whole holds on fold 0", 0, 1)
    markers, skipped = timing.load_markers(m, test=True)
    events = timing.prepare(m, a, valid, markers, test=True, skipped=skipped)
    at = test.searchsorted(events.frames)
    np.testing.assert_array_equal(test[at], events.frames)
    exposure = Exposure(a, meta, test, measured)
    result = {}
    for key, reference in expected.items():
        with TemporaryDirectory() as tmp:
            build = Path(tmp)
            run = export.compile_stream(header, build, candidate=key == "candidate")
            y, q = run(raw, reset, counted)
            np.testing.assert_array_equal(q, reference)
            if key == "base":
                np.testing.assert_array_equal(y, np.maximum(0.0, scores))
                arm = export.previous.size(build, probe=PROBE)
            if not np.all((y >= 0) & (y <= 1)):
                raise ValueError("Invalid activity score")
            result[key] = dict(
                exposure=exposure.measure(q),
                timing=events.measure(q[at], details=True),
                poses=replay.checks(run, joint=True),
            )
    if arm["verified"] and not 0 < arm["linked_bytes"] <= train.MAX_BYTES:
        raise ValueError("Paired firmware exceeds the 20 KiB flash budget")
    report = dict(
        schema=SCHEMA,
        base_trial=selection["base_trial"],
        trials=selection["trials"],
        chosen=selection["chosen"]["number"],
        snapshot=m["id"],
        reviews=len(rows),
        inputs=[encoder.LITE_NAMES[i] for i in cols],
        tree_bytes=payload,
        files=int(len(np.unique(meta["file"][test]))),
        frames=len(test),
        arm=arm,
        header_sha256=sha256(header.read_bytes()).hexdigest(),
        integer_mismatches=0,
        **result,
    )
    lp.atomic_json(folder / "report.json", report)
    return report


def validate(folder):
    path = folder / "LP_ACTIVITY.h"
    header = path.read_bytes()
    report = lp.read_json(folder / "report.json")
    arm = report["arm"]
    if (
        report["schema"] != SCHEMA
        or report["base_trial"] != BASE_TRIAL
        or not 1 <= report["chosen"] <= report["trials"] <= 100000
        or report["integer_mismatches"] != 0
        or not report["frames"]
        or b"#define LP_ACTIVITY_RUNTIME_VERSION 10" not in header.splitlines()
        or b"#define LP_ACTIVITY_BINARY_REVISION 3" not in header.splitlines()
        or report["header_sha256"] != sha256(header).hexdigest()
        or b"#define LP_ACTIVITY_ZERO_CANDIDATE 1" not in header.splitlines()
        or b"lp_activity_get_zero_candidate(" not in header
        or not 0 < report["tree_bytes"] <= train.TREE_BUDGET
        or (arm["verified"] and not 0 < arm["linked_bytes"] <= train.MAX_BYTES)
    ):
        raise ValueError("Incompatible experimental header")
    return path
