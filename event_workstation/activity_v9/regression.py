"""File-only V11 regression. Select on quiet time, continuous holds and release timing."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna

from .. import activity_training as common
from .. import lp_activity as lp
from . import (
    effort,
    encoder,
    export,
    labels,
    level,
    metrics,
    orientation,
    replay,
    soft,
    stability,
    timing,
    train,
    versions,
)
from .rest import EFFORT, Exposure, worst_coverage
from .versions import V11

SEED = 11024
WIDTHS = (12, 24, 40, 64)
CAPS = dict(
    CONNECTED=260,
    NOTHING=260,
    STRONG_LONG_PRESS=320,
    MID_LONG_PRESS=240,
    SOFT_LONG_PRESS=160,
    LONG_PRESS=128,
    DRAG_AND_DROP=96,
    ARM=24,
    WRIST=24,
)
MASS = dict(
    STRONG_LONG_PRESS=15.0,
    MID_LONG_PRESS=10.0,
    LONG_PRESS=5.0,
    SOFT_LONG_PRESS=4.0,
    CONNECTED=24.0,
    NOTHING=24.0,
    DRAG_AND_DROP=3.0,
    TAP=0.24,
    SWIPE=0.5,
    FINGER=0.55,
)


def training_rows(m, a, meta, valid, plan):
    """Restore only plausible quiet negatives. Leave the scoring labels and human decisions intact."""
    target = plan["target"].copy().reshape(-1, 3)
    selected = []
    quiet_added = 0
    for r in m["records"]:
        if not r["fold"] or r["stress"]:
            continue
        start = r["offset"]
        sl = slice(start, start + r["frames"])
        yr = target[sl]
        manual = a["manual"][sl] if "manual" in a else np.zeros_like(yr, bool)
        if r["quiet"]:
            # Warmup, invalid spectra, large excursions and abrupt contact transitions do not vote.
            good = (
                valid[sl].astype(bool)
                & (a["y"][sl] == labels.UNCERTAIN)
                & ~manual
                & (a["t"][sl] >= 1000)[:, None]
                & ~a["gap"][sl, None]
                & (np.abs(a["z"][sl]) < 2.4)
                & (np.abs(a["rise"][sl]) < 4.0)
            )
            good[1:] &= np.abs(np.diff(a["rise"][sl], axis=0)) < 2.5
            if plan.get("refinement") is not None:
                # Missing offline references leave z and rise identically zero.
                # Do not manufacture quiet examples from them or from an
                # isolated observation next to a transition or invalid window.
                evidence = valid[sl].astype(bool) & (a["rise"][sl] != 0)
                good &= evidence.sum(axis=0) >= 20
                good[1:-1] &= good[:-2] & good[2:]
                good[[0, -1]] = False
            yr[good] = 0.0
            quiet_added += int(good.sum())
        keep = (yr >= 0) & valid[sl].astype(bool)
        selected.append(3 * start + np.flatnonzero(keep & manual))
        eligible = (keep & ~manual).ravel()
        cap = CAPS.get(r["kind"], 10)
        rng = np.random.default_rng([SEED, int(r["sha"][:16], 16)])
        n = 0
        for mask, quota in (
            (plan["release"].reshape(-1, 3)[sl].ravel(), cap // 6),
            (yr.ravel() > 0, cap // 3),
            (yr.ravel() == 0, cap // 3),
            (eligible, cap),
        ):
            pool = np.flatnonzero(eligible & mask)
            picked = rng.choice(pool, min(len(pool), quota, cap - n), replace=False)
            selected.append(3 * start + picked)
            eligible[picked] = False
            n += len(picked)
    if not selected:
        raise ValueError("Missing development samples")
    ids = np.sort(np.concatenate(selected))
    files = meta["file"][ids // 3]
    fold = meta["fold"][ids // 3]
    if set(np.unique(fold)) != set(train.FOLDS) or meta["stress"][ids // 3].any():
        raise ValueError("Need labelled recordings in every development fold")
    y = target.ravel()[ids]
    quiet = meta["quiet"][ids // 3] & (y == 0)
    if len(np.unique(fold[quiet])) < 2:
        raise ValueError("Need usable CONNECTED or NOTHING recordings in multiple development folds")
    summary = dict(
        rows=len(ids),
        quiet_added=quiet_added,
        quiet_rows=int(quiet.sum()),
        files=len(np.unique(files)),
        quiet_files=len(np.unique(files[quiet])),
        reviewed=int(a["manual"].ravel()[ids].sum()) if "manual" in a else 0,
        selection_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest(),
        target_sha256=sha256(y.astype("<f4").tobytes()).hexdigest(),
    )
    return ids, y, summary


class Design:
    def __init__(self, meta, plan, sample, y, ix):
        cells = sample[ix]
        file = meta["file"][cells // 3]
        self.y = y[ix]
        self.release = plan["release"][cells]
        self.positive = self.y > 0
        if not self.positive.any() or self.positive.all():
            raise ValueError("Need rest and activity in every training split")
        self.quiet = meta["quiet"][cells // 3] & ~self.positive
        self.pose = orientation.balance(file, meta["file_pose"], meta["file_kind"])
        masses = np.array([MASS.get(k, 1.0) for k in meta["kinds"]])
        self.base = masses[meta["file_kind"][file]] / np.bincount(file)[file]
        self.soft = plan["soft_file"][file]
        self.weak = plan["weak"][cells]

    def weights(self, quiet_mass=1.0, soft_mass=1.0, weak=1.0, recovery=2.0, balance=0.7, rest=1.0):
        w = self.base * self.pose**balance
        w[self.quiet] *= quiet_mass
        w[self.soft] *= soft_mass
        w[self.weak] *= weak
        w[self.release] *= recovery
        w[self.positive] /= w[self.positive].sum()
        w[~self.positive] *= rest / w[~self.positive].sum()
        return (w / w.mean()).astype("f4")

    def fit(self, x, p, threads):
        w = self.weights(
            **{k: p[k] for k in ("quiet_mass", "soft_mass", "weak", "recovery", "balance", "rest")}
        )
        return common._fit(x, self.y, w, threads, train.parameters(p))


def evaluation(a, meta, valid, events):
    """Whole files preserve the exact causal model state. Subsample swipes only for search."""
    missing = set((*EFFORT, "swipe", "drag")) - set(events.groups if events.windows else ())
    if missing:
        raise ValueError(
            "Missing development pointer intervals for "
            + ", ".join(sorted(missing))
            + ". Use the original PSD files."
        )
    swipe = np.unique(events.files[events.kind == "swipe"])
    if len(swipe) > 72:
        chosen = np.random.default_rng(SEED).choice(swipe, 72, replace=False)
        windows = [r for r in events.windows if r[1] != "swipe" or r[0] in chosen]
        events = timing.Replay(windows, a["t"], events.excluded)
    holds = np.isin(meta["protocol"], [i for i, k in enumerate(meta["kinds"]) if k in soft.HOLDS])
    rows = np.flatnonzero(
        (meta["fold"] > 0) & ~meta["stress"] & (meta["quiet"] | holds | np.isin(meta["file"], events.files))
    )
    exposure = Exposure(a, meta, rows, valid[rows])
    if not len(exposure.groups["quiet"][0]):
        raise ValueError("No valid relaxed windows")
    return rows, exposure, events


def version(summary):
    if "refinement" in summary:
        return versions.V12
    return versions.V111 if "effort_counts" in summary else V11


def prepare(m, a, meta, x, valid, plan, events, folder, progress):
    rows, exposure, events = evaluation(a, meta, valid, events)
    sample, y, summary = training_rows(m, a, meta, valid, plan)
    if "effort_counts" in plan:
        summary["effort_counts"] = plan["effort_counts"]
    if "refinement" in plan:
        summary["refinement"] = plan["refinement"]
    fold = meta["fold"][sample // 3]
    sx = x.reshape(-1, x.shape[-1])[sample]
    stream = level.Stream(
        a["raw"][rows],
        meta["reset"][rows],
        meta["counted"][rows],
        valid[rows],
        x[rows, :, 7],
        x[rows, :, 23],
    )
    design = []
    rfe = {}
    for f in train.FOLDS:
        progress(f"{version(summary).label} regression · RFE on training files", f, len(train.FOLDS))
        tr = np.flatnonzero(fold != f)
        va = np.flatnonzero(meta["fold"][rows] == f)
        d = Design(meta, plan, sample, y, tr)
        choices = common.eliminate(sx[tr], d.y, d.weights(), WIDTHS, train.threads())
        rfe[str(f)] = {str(width): idx.tolist() for width, idx in choices.items()}
        design.append((tr, va, d, choices))
    lp.atomic_json(folder / "fold_rfe.json", rfe)
    return dict(
        rows=rows,
        exposure=exposure,
        events=events,
        stream=stream,
        sample=sample,
        y=y,
        summary=summary,
        sx=sx,
        design=design,
    )


def propose(t, graded=False):
    t.suggest_categorical("width", WIDTHS)
    t.suggest_int("num_leaves", 17, 31)
    t.suggest_float("capacity", 0.68, 1.0)
    t.suggest_float("learning_rate", 0.065, 0.20, log=True)
    t.suggest_int("min_child_samples", 20, 160, log=True)
    t.suggest_float("reg_lambda", 0.2, 30.0, log=True)
    t.suggest_float("colsample_bytree", 0.62, 1.0)
    t.suggest_float("quiet_mass", 0.45, 4.0, log=True)
    t.suggest_float("soft_mass", 0.45, 1.8, log=True)
    t.suggest_float("weak", 0.45, 2.8, log=True)
    t.suggest_float("recovery", 1.0, 5.0, log=True)
    t.suggest_float("balance", 0.0, 1.0)
    t.suggest_float("rest", 0.6, 2.2, log=True)
    ranges = level.RANGES
    if graded:
        # Stay near the tested V11 response while allowing a softer onset.
        ranges = dict(
            ranges,
            attack=(0.22, 0.50),
            release=(0.065, 0.18),
            on=(0.34, 0.58),
            off_ratio=(0.28, 0.58),
            gain=(0.90, 1.36),
            tracking=(0.30, 0.55),
            trend=(0.03, 0.08),
            linear=(0.16, 0.30),
            curve=(6.0, 15.0),
            rise_rate=(0.16, 0.42),
            rise_db=(3.7, 5.5),
        )
    for key, bounds in ranges.items():
        t.suggest_float(key, *bounds)
    return t.params


def score(exposure, groups, worst, poses, mae):
    """Minimize high relaxed scores and early releases. Soft holds carry less weight."""
    quiet = exposure["quiet"]
    loss = 0.14 * (1 - quiet["zero"]) + 0.15 * quiet["high"] + 0.05 * (1 - quiet["worst"])
    loss += 0.50 * max(0.0, quiet["high"] - 0.05) + 0.20 * max(0.0, 0.90 - quiet["zero"])
    between = exposure["between"]
    if between:
        loss += 0.055 * (1 - between["zero"]) + 0.09 * between["high"]
    for k, mass, minimum, survival in (
        ("strong", 0.21, 0.95, 0.85),
        ("mid", 0.21, 0.94, 0.80),
        ("soft", 0.052, 0.68, 0.40),
    ):
        g = groups[k]
        loss += mass * (
            1
            - (
                0.25 * g["coverage"]
                + 0.32 * g["survival"]
                + 0.25 * g["timely"]
                + 0.08 * g["recovered"]
                + 0.10 * worst[k]
            )
        )
        loss += mass * (1.6 * max(0.0, minimum - g["coverage"]) + 0.95 * max(0.0, survival - g["survival"]))
    for k in ("drag", "swipe"):
        loss += 0.055 * (1 - 0.8 * groups[k]["timely"] - 0.2 * groups[k]["speed"])
    if poses:
        rates = list(poses.values())
        loss += 0.085 * (1 - min(rates)) + 0.02 * (max(rates) - min(rates))
    return float(loss + 0.065 * mae)


def validation(a, meta, prepared):
    """Compute all selection metrics from development predictions only."""
    rows = prepared["rows"]
    events = prepared["events"]
    stream = prepared["stream"]
    exposure = prepared["exposure"]
    at = rows.searchsorted(events.frames)
    np.testing.assert_array_equal(rows[at], events.frames)
    if not np.isin(meta["fold"][rows], train.FOLDS).all() or meta["stress"][rows].any():
        raise ValueError("Reserved file entered selection")
    positions = {}
    for pose in orientation.POSES:
        windows = [r for r in events.windows if r[2] == pose and r[1] in ("mid", "strong")]
        if windows:
            replay = timing.Replay(windows, a["t"], {})
            positions[pose] = (replay, rows.searchsorted(replay.frames))
    y = a["y"][rows]
    positive = (y == labels.ACTIVE) & (stream.mode >= 0)
    rest = (y == labels.REST) & (stream.mode >= 0)
    target = -np.expm1(-0.5 * np.maximum(0.0, a["z"][rows][positive]))
    if "manual" in a:
        target[a["manual"][rows][positive]] = 1.0

    spec = version(prepared["summary"])
    bands = effort.Zones(events) if spec in (versions.V111, versions.V12) else None
    stable = stability.Stability(events) if spec is versions.V12 else None

    def measure(pred, p):
        values = stream.apply(pred, p)
        q = metrics.quantize(values)
        g = events.measure(q[at])["groups"]
        exp = exposure.measure(q)
        worst = worst_coverage(q[at], events)
        poses = {k: rep.measure(q[idx])["score"] for k, (rep, idx) in positions.items()}
        mae = float(np.mean(abs(values[positive] - target))) if len(target) else 0.0
        if rest.any():
            mae = 0.5 * (mae + float(values[rest].mean()))
        result = dict(
            groups=g, exposure=exp, worst=worst, poses=poses, mae=mae, loss=score(exp, g, worst, poses, mae)
        )
        if bands is not None:
            result["zones"] = bands.measure(q[at])
            result["loss"] = effort.objective(result["loss"], exp, g, result["zones"])
        if stable is not None:
            result["stability"] = stable.measure(q[at])
            result["relaxed"] = effort.relaxed(exposure, q)
            result["loss"] = stability.loss(
                result["loss"], result["stability"], result["zones"], result["relaxed"]
            )
        return result

    return measure


def search(a, meta, x, prepared, folder, trials, progress):
    if not 1 <= trials <= 100000:
        raise ValueError("Invalid trial count")
    sx, rows = prepared["sx"], prepared["rows"]
    measure = validation(a, meta, prepared)
    # Materialize each fold's largest RFE subset once. All smaller sets are nested.
    splits = []
    for tr, va, d, features in prepared["design"]:
        cols = features[max(WIDTHS)]
        grid = x[np.ix_(rows[va], np.arange(3), cols)].reshape(-1, len(cols))
        splits.append((tr, va, d, features, grid, cols))
    workers = min(train.threads(), len(splits))
    threads = max(1, train.threads() // workers)

    spec = version(prepared["summary"])
    graded = spec is versions.V111

    def fit(t):
        p = propose(t, graded)
        pred = np.empty((len(rows), 3), "f4")

        def evaluate(split):
            tr, va, d, features, grid, cols = split
            keep = features[p["width"]]
            model = d.fit(sx[np.ix_(tr, keep)], p, threads)
            out = common._predict(model, grid[:, cols.searchsorted(keep)], threads)
            pred[va] = out.reshape(-1, 3)

        list(pool.map(evaluate, splits))
        result = measure(pred, p)
        loss = result.pop("loss")
        for k, v in result.items():
            t.set_user_attr(k, v)
        return loss

    def callback(study, t):
        winner = study.best_trial
        g = winner.user_attrs["groups"]
        quiet = winner.user_attrs["exposure"]["quiet"]
        progress(
            f"{spec.label} · Optuna · best loss {winner.value:.5f} · zero {quiet['zero']:.1%} · mid survival {g['mid']['survival']:.1%} · strong {g['strong']['survival']:.1%}",
            t.number + 1,
            trials,
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    if graded:
        seed = lp.read_json(V11.reference / "selection.json")["calibration"]["params"]
        study.enqueue_trial(seed)
        study.enqueue_trial(dict(seed, on=0.43, gain=1.15, rise_db=4.8, soft_mass=1.8, weak=1.6))
    else:
        study.enqueue_trial(
            dict(
                width=24,
                num_leaves=25,
                capacity=0.93,
                learning_rate=0.125,
                min_child_samples=40,
                reg_lambda=3.0,
                colsample_bytree=0.8,
                quiet_mass=1.8,
                soft_mass=1.0,
                weak=1.0,
                recovery=2.0,
                balance=0.8,
                rest=1.05,
                attack=0.39,
                release=0.135,
                fall=3.0,
                fast=0.58,
                on=0.32,
                off_ratio=0.34,
                offset_ratio=0.35,
                gain=1.25,
            )
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        study.optimize(fit, n_trials=trials, callbacks=[callback])
    log = [dict(number=t.number + 1, loss=t.value, params=t.params, **t.user_attrs) for t in study.trials]
    lp.atomic_json(folder / "trials.json", dict(seed=SEED, direction="minimize", completed=log))
    return log[study.best_trial.number]


def eligible(candidate, original):
    """Tighten the quiet baseline only if major hold and release metrics are preserved."""
    quiet = candidate["exposure"]["quiet"]
    base = original["exposure"]["quiet"]
    if quiet["high"] > base["high"] or quiet["zero"] < base["zero"]:
        return False
    between = candidate["exposure"]["between"]
    if between and between["high"] > original["exposure"]["between"]["high"] + 0.005:
        return False
    tracking = candidate.get("params", {}).get("tracking")
    if tracking and (not between or between["high"] >= original["exposure"]["between"]["high"]):
        return False
    for k in ("strong", "mid", "soft", "swipe", "drag"):
        g, ref = candidate["groups"][k], original["groups"][k]
        if g["timely"] < ref["timely"] - 0.015:
            return False
        if k != "swipe":
            tol = 0.02 if k in ("soft", "drag") else 0.005
            if g["survival"] < ref["survival"] - tol:
                return False
            # Only accept a coverage trade for a real reduction in high rest readings.
            coverage_tol = tol
            if tracking:
                coverage_tol = 0.08 if k == "soft" else 0.03
            if g["coverage"] < ref["coverage"] - coverage_tol:
                return False
    return True


def calibrate(a, meta, x, prepared, chosen, progress):
    """A small bounded calibration grid on the winning model's out-of-fold scores."""
    spec = version(prepared["summary"])
    progress(f"{spec.label} · check operating thresholds on validation files", 0, 1)
    rows = prepared["rows"]
    pred = np.empty((len(rows), 3), "f4")
    p = chosen["params"]
    for tr, va, d, features in prepared["design"]:
        keep = features[p["width"]]
        model = d.fit(prepared["sx"][np.ix_(tr, keep)], p, train.threads())
        grid = x[np.ix_(rows[va], np.arange(3), keep)].reshape(-1, len(keep))
        pred[va] = common._predict(model, grid, train.threads()).reshape(-1, 3)
    measure = validation(a, meta, prepared)
    initial = measure(pred, p)
    best = dict(params=p, **initial)
    # Change only entry, exit and decay. Retain the Optuna settings on ties.
    for enter in (0.0, 0.03, 0.06, -0.03):
        for leave in (0.0, -0.025, 0.025):
            for factor in (1.0, 0.8, 1.25):
                if enter == leave == 0.0 and factor == 1.0:
                    continue
                on = p["on"] + enter
                off = p["on"] * p["off_ratio"] + leave
                if not 0.1 < on < 0.8 or not 0.04 < off < on:
                    continue
                params = dict(p, on=on, off_ratio=off / on, release=min(p["fast"], p["release"] * factor))
                result = measure(pred, params)
                if result["loss"] < best["loss"] and eligible(result, initial):
                    best = dict(params=params, **result)
    # A slow gate can remain active for too long in rest intervals. Evaluate a
    # separate fast estimate without changing the trees or the survival guard.
    if initial["exposure"]["between"]:
        progress(f"{spec.label} · calibrate return to rest on validation files", 0, 1)
        for entry, tracking, trend, linear, curve in product(
            (0.0, 0.03), (0.3, 0.4, 0.5), (0.05, 0.09), (0.18, 0.26), (4.0, 8.0, 12.0)
        ):
            on = p["on"] + entry
            params = dict(
                p,
                on=on,
                attack=p["attack"] + (0.025 if entry else 0.0),
                off_ratio=p["on"] * p["off_ratio"] / on,
                tracking=tracking,
                trend=trend,
                linear=linear,
                curve=curve,
            )
            candidate = dict(params=params, **measure(pred, params))
            if candidate["loss"] < best["loss"] and eligible(candidate, initial):
                best = candidate
    # Test whether requiring a sustained rise above the local PSD reference
    # allows a more responsive regression threshold without adding false starts.
    progress(f"{spec.label} · check sustained activation on validation files", 0, 1)
    base = best["params"]
    off = base["on"] * base["off_ratio"]
    for reduction, rate, rise in product(
        (0.0, 0.04, 0.08, 0.12, 0.16, 0.20), (0.09, 0.15, 0.25, 0.35), (3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    ):
        on = base["on"] - reduction
        if on <= max(0.1, off):
            continue
        params = dict(base, on=on, off_ratio=off / on, rise_rate=rate, rise_db=rise)
        candidate = dict(params=params, **measure(pred, params))
        if candidate["loss"] < best["loss"] and eligible(candidate, initial):
            best = candidate
    if spec is versions.V111:
        progress("V11.1 · calibrate effort scale on validation files", 0, 1)
        best = effort.calibrate(measure, pred, best)
    return best


def refit(plan, meta, prepared, chosen, folder, progress):
    spec = version(prepared["summary"])
    progress(f"{spec.label} · final RFE on development files", 0, 1)
    sx, y, sample = prepared["sx"], prepared["y"], prepared["sample"]
    d = Design(meta, plan, sample, y, np.arange(len(y)))
    p = chosen["params"]
    final = common.eliminate(sx, y, d.weights(), WIDTHS, train.threads())
    inputs = final[p["width"]].tolist()
    rfe = dict(
        feature_names=list(encoder.LITE_NAMES),
        by_validation_fold=lp.read_json(folder / "fold_rfe.json"),
        final={str(k): v.tolist() for k, v in final.items()},
        selected=inputs,
    )
    if spec is versions.V12:
        rfe["recipes"] = prepared["recipes"]
    lp.atomic_json(folder / "rfe_report.json", rfe)
    progress(f"{spec.label} · refit selected regression", 0, 1)
    model = d.fit(sx[:, inputs], p, train.threads())
    return model, inputs


def stress_hold(m, a, meta, ev, run):
    """Repeat a complete central interval for 60 s to test adaptation in firmware."""
    result = {}
    for name in EFFORT:
        first, last = [], []
        for fid, kind, _, down, up, *_ in ev.windows:
            if kind != name:
                continue
            record = m["records"][fid]
            base = record["offset"]
            t = a["t"][base : base + record["frames"]]
            start, end = t.searchsorted([down + 300, up - 300])
            period = t[end] - t[start]
            if period < 500 or meta["reset"][base + start : base + end].any():
                continue
            body = np.arange(base + start, base + end)
            copies = int(np.ceil(60000 / period)) + 1
            sequence = np.r_[base : base + start, np.tile(body, copies)]
            _, q = run(a["raw"][sequence], meta["reset"][sequence], meta["counted"][sequence])
            if (q[start:] < 0).any():
                continue
            high = q[start:].max(1) >= 25
            dt = np.diff(t[start : end + 1])
            first.append(float(np.average(high[: len(dt)], weights=dt)))
            last.append(float(np.average(high[-len(dt) :], weights=dt)))
        if first:
            result[name] = dict(n=len(first), initial=float(np.mean(first)), end=float(np.mean(last)))
    return result


def duration_checks(events, q):
    """Separate a gap in activity evidence from the two-channel release rule."""
    scores = events.measure(q, details=True)
    if not events.windows:
        return scores
    strongest = q.max(axis=1)[events.take]
    for name, (ids, _) in events.groups.items():
        if name == "swipe":
            continue
        gaps = []
        for i in ids:
            sl = slice(events.start[i], events.end[i])
            low = events.core[sl] & (strongest[sl] < 25)
            edges = np.flatnonzero(np.diff(np.r_[0, low, 0])).reshape(-1, 2)
            gaps.append(int(np.max(edges[:, 1] - edges[:, 0], initial=0)))
        scores["groups"][name].update(
            gaps_100ms=int((np.asarray(gaps) * 1000 >= events.hz * 100).sum()),
            median_gap_ms=float(np.median(gaps) * 1000 / events.hz),
        )
    return scores


def score_test(m, a, meta, valid, idx, q, field, folder, progress, current=V11):
    markers, skipped = timing.load_markers(m, test=True)
    events = timing.prepare(m, a, valid, markers, test=True, skipped=skipped)
    exposure = Exposure(a, meta, idx, valid[idx])
    comparisons = {}
    tests = {
        150: events,
        **{hz: timing.Replay(events.windows, a["t"], events.excluded, hz) for hz in (46, 50)},
    }
    compared = {
        V11: (versions.V95, versions.V102, V11),
        versions.V111: (versions.V102, V11, versions.V111),
        versions.V12: (V11, versions.V111, versions.V12),
    }[current]
    for step, spec in enumerate(compared, 1):
        progress("Compare exported activity headers", step, 3)
        where = folder if spec is current else spec.reference
        header = where / "LP_ACTIVITY.h"
        if spec is not current:
            export.validate(where, binary=spec.binary, timed=spec.timed, lite=spec.lite, graded=spec is versions.V111)
        with TemporaryDirectory() as tmp:
            run = export.compile_stream(header, Path(tmp))
            if spec is current:
                out, poses = q, field
            else:
                _, out = run(a["raw"][idx], meta["reset"][idx], meta["counted"][idx])
                poses = replay.checks(run, joint=True)
            np.testing.assert_array_equal(out >= 0, q >= 0)
            extended = stress_hold(m, a, meta, events, run)
            if spec is versions.V12:
                bends = replay.bent_wrist_checks(run)
        scores = {}
        for hz, e in tests.items():
            loc = idx.searchsorted(e.frames)
            np.testing.assert_array_equal(idx[loc], e.frames)
            scores[str(hz)] = duration_checks(e, out[loc])
            if current in (versions.V111, versions.V12):
                scores[str(hz)]["zones"] = effort.Zones(e).measure(out[loc])
            if current is versions.V12:
                scores[str(hz)]["stability"] = stability.Stability(e).measure(out[loc])
                scores[str(hz)]["hold_poses"] = stability.by_pose(e, out[loc])
        comparisons[spec.view] = dict(
            header_sha256=sha256(header.read_bytes()).hexdigest(),
            poses=poses,
            exposure=exposure.measure(out),
            timing=scores["150"],
            other_rates={k: scores[k] for k in ("46", "50")},
            simulated_60s=extended,
        )
        if current in (versions.V111, versions.V12):
            comparisons[spec.view]["relaxed"] = effort.relaxed(exposure, out)
        if spec is versions.V12:
            comparisons[spec.view]["bent_wrist"] = bends
        if current is versions.V12 and spec is versions.V111:
            comparisons[spec.view]["changes_in_v12"] = stability.changes(out, q)
    return comparisons


def finish(m, a, meta, x, valid, plan, prepared, chosen, folder, trials, progress, *, calibration=None):
    spec = version(prepared["summary"])
    graded = spec is versions.V111
    stable = spec is versions.V12
    if stable != (calibration is not None):
        raise ValueError("Missing or unexpected V12 validation results")
    if calibration is None:
        calibration = calibrate(a, meta, x, prepared, chosen, progress)
    model, inputs = refit(plan, meta, prepared, calibration, folder, progress)
    p = calibration["params"]
    selection = dict(
        schema=spec.schema,
        objective=spec.objective,
        snapshot=m["id"],
        trials=trials,
        chosen=chosen,
        calibration=calibration,
        inputs=inputs,
        sampling=prepared["summary"],
        validation_frames=len(prepared["rows"]),
        validation_intervals=len(prepared["events"].windows),
    )
    lp.atomic_json(folder / "selection.json", selection)
    progress(f"{spec.label} · export LP_ACTIVITY.h and verify C predictions", 0, 1)
    payload = export.write_header(folder, model, inputs, timed=True, lite=True, envelope=p, graded=graded, stable=stable)
    model.booster_.save_model(str(folder / "model.txt"))
    if selection != lp.read_json(folder / "selection.json"):
        raise ValueError(f"{spec.label} settings changed after selection")
    idx = np.flatnonzero((meta["fold"] == 0) & ~meta["stress"])
    if not len(idx):
        raise ValueError("Need test recordings in fold 0")
    matrix = x[np.ix_(idx, np.arange(3), inputs)].reshape(-1, len(inputs))
    q, parity = export.verify(
        folder,
        model,
        inputs,
        a,
        meta,
        idx,
        matrix,
        valid[idx].astype(bool),
        envelope=p,
        change=x[idx, :, 7],
        rise=x[idx, :, 23],
    )
    arm = parity["arm"]
    if arm["verified"] and not 0 < arm["linked_bytes"] <= train.MAX_BYTES:
        raise ValueError(f"{spec.label} linked code exceeds 20 KiB")
    measurements = score_test(m, a, meta, valid, idx, q, parity["field"], folder, progress, spec)
    info = dict(
        schema=spec.schema,
        inputs=inputs,
        input_names=[encoder.LITE_NAMES[i] for i in inputs],
        parameters=train.parameters(p),
        envelope=level.coefficients(p),
        model_bytes=payload,
    )
    lp.atomic_json(folder / "model.json", info)
    report = dict(
        **selection,
        parity=parity,
        tree_bytes=payload,
        frames=len(idx),
        files=len(np.unique(meta["file"][idx])),
        models=measurements,
        features=spec.features,
        input_names=info["input_names"],
    )
    lp.atomic_json(folder / "report.json", report)
    return report


def run(m, a, meta, x, valid, plan, events, folder, trials, progress):
    obj = prepare(m, a, meta, x, valid, plan, events, folder, progress)
    chosen = search(a, meta, x, obj, folder, trials, progress)
    return finish(m, a, meta, x, valid, plan, obj, chosen, folder, trials, progress)


def validate(folder, spec=V11):
    path = folder / "LP_ACTIVITY.h"
    header = path.read_bytes()
    lines = header.splitlines()
    report = lp.read_json(folder / "report.json")
    model = lp.read_json(folder / "model.json")
    arm = report["parity"]["arm"]
    chosen = report["chosen"]
    indices = model["inputs"]
    if (
        spec not in (V11, versions.V111, versions.V12)
        or report["schema"] != spec.schema
        or model["schema"] != spec.schema
        or report["objective"] != spec.objective
        or not 1 <= chosen["number"] <= report["trials"] <= 100000
        or report["features"] != spec.features
        or report["inputs"] != indices
        or any(i < 0 or i >= len(encoder.LITE_NAMES) for i in indices)
        or model["input_names"] != [encoder.LITE_NAMES[i] for i in indices]
        or model["envelope"] != level.coefficients(report["calibration"]["params"])
        or model["parameters"] != train.parameters(chosen["params"])
        or report["parity"]["integer_mismatches"] != 0
        or report["frames"] <= 0
        or report["parity"]["header_sha256"] != sha256(header).hexdigest()
        or f"#define LP_ACTIVITY_RUNTIME_VERSION {12 if spec is versions.V12 else 11}".encode() not in lines
        or f"#define LP_ACTIVITY_{spec.revision}".encode() not in lines
        or b"ma11_step(&s->activity" not in header
        or b"LP_ACTIVITY_ZERO_CANDIDATE" in header
        or (spec is versions.V12 and (
            b"lp_activity_v12_update(" not in header
            or "steady" not in model["envelope"]
            or report["models"]["v12"]["header_sha256"] != report["parity"]["header_sha256"]
            or (report["sampling"]["refinement"] is not None) != chosen["params"]["refine"]
            or report["calibration"]["groups"] != chosen["groups"]
            or report["calibration"]["exposure"] != chosen["exposure"]
            or report["calibration"]["loss"] > chosen["loss"] + 1e-7
        ))
        or report["tree_bytes"] != model["model_bytes"]
        or not 0 < report["tree_bytes"] <= train.TREE_BUDGET
        or (arm["verified"] and not 0 < arm["linked_bytes"] <= train.MAX_BYTES)
    ):
        raise ValueError(f"Incompatible {spec.label} regression header")
    return path
