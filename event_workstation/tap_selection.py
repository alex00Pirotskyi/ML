"""Select binary TAP models by out-of-fold firmware replay on development recordings.

Training rows are augmented, thinned and shuffled. Replay instead uses original
sample order, including unlabeled context, with a reset at each logger gap.
No fold 4 predictions or final-test recordings participate in the search.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import engine as E, student as S, tap_contacts as C

VERSION = "tap-event-cv-1"
MODES = ("nominal", "placement")
PROTECTED = ("finger", "fist", "hand", "band")
F1_MARGIN = .015
RECALL_MARGIN = .02
CHUNK = 65536


def centers(t, labels, answers):
    """One center per resolved positive run. Explicit peak edits take precedence."""
    positive = np.flatnonzero(labels == 1)
    if not len(positive):
        return np.empty(0)
    edits = {a["row"] for a in answers if a["label"] == 1}
    cuts = np.flatnonzero((np.diff(positive) > 1) | (np.diff(t[positive]) >= C.GAP_MS)) + 1
    peaks = []
    for block in np.split(positive, cuts):
        confirmed = sorted(edits.intersection(block))
        peaks.extend(confirmed or [int(block[(len(block)-1)//2])])
    return t[peaks]


@dataclass
class Recording:
    subtype: str
    negative: bool
    start: int
    stop: int
    times: np.ndarray
    rejected: np.ndarray
    refs: np.ndarray
    observable: np.ndarray
    pairs: list
    minutes: float


class Timeline:
    """Keep only uninterrupted runs long enough for a click, never join runs."""

    def __init__(self):
        self.records = []
        self.ends = []
        self.size = 0

    def add(self, t, y, row, answers):
        if (t.shape != y.shape or t.ndim != 1 or not np.isfinite(t).all() or
                not np.isin(y, [-1, 0, 1]).all()):
            raise ValueError("Invalid development replay rows")
        # A logger clock reversal starts a new timeline. Searching or matching
        # across it could assign an earlier click to a later physical impact.
        breaks = np.flatnonzero(np.diff(t) < 0) + 1
        if len(breaks):
            pieces = []
            for start, stop in zip([0, *breaks], [*breaks, len(t)]):
                local = [dict(a, row=a["row"]-start, lo=max(0, a["lo"]-start),
                              hi=min(stop-1, a["hi"])-start)
                         for a in answers if a["lo"] < stop and a["hi"] >= start]
                pieces.append(start + self.add(t[start:stop], y[start:stop], row, local))
            return np.concatenate(pieces)
        negative = row["kind"] in E.NEG
        if negative and np.any(y != 0):
            raise ValueError("Locked recording has a non-negative-class label")
        groups = S.observed_runs(t)
        idx = np.concatenate(groups) if groups else np.empty(0, dtype=int)
        valid = np.concatenate([g[3:] for g in groups]) if groups else idx
        times = t[valid]
        start = self.size
        for group in groups:
            self.size += len(group)
            self.ends.append(self.size)
        minutes = float(sum(t[g[-1]] - t[g[0]] for g in groups) / 60000)
        refs = centers(t, y, answers)
        refs = refs[refs >= 1100]
        # A click can only happen at the end of an actual four-row window.
        left = np.searchsorted(times, refs-100)
        right = np.searchsorted(times, refs+250, side="right")
        observable = left < right
        pairs = []
        if row["subtype"] == "double":
            i = 0
            while i+1 < len(refs):
                if 100 <= refs[i+1]-refs[i] <= 450:
                    # Require two distinct possible endpoints, even when the
                    # two matching neighborhoods overlap.
                    if observable[i] and observable[i+1] and left[i] < right[i+1]-1:
                        pairs.append((i, i+1))
                    i += 2
                else:
                    i += 1
        rejected = np.zeros(len(y), bool)
        for a in answers:
            if a["label"] == 0:
                rejected[a["lo"]:a["hi"]+1] = True
        self.records.append(Recording(row["subtype"], negative, start, self.size,
                                      t[idx], (rejected & (y == 0))[idx], refs,
                                      observable, pairs, minutes))
        return idx

    def seal(self):
        self.ends = np.asarray(self.ends, dtype=np.int64)
        self.starts = np.r_[0, self.ends[:-1]]
        self.warmup = (self.starts[:, None] + np.arange(3)).ravel()

    def clicks(self, p):
        """Fast reject quiet runs. Replay each active run with the firmware twin."""
        if p.shape != (self.size,) or not np.isfinite(p).all():
            raise ValueError("Incomplete TAP replay predictions")
        if not self.size:
            return np.empty(0, dtype=int)
        cfg = S.TG.FIRMWARE
        if cfg.window != 4 or cfg.fire != 17:
            raise RuntimeError("TAP event search expects four runs at Q20 17")
        q = np.floor(np.clip(p, 0, 1)*20+.5).astype(np.int16)
        sums = S.TG.window_sums(q, cfg.window)
        sums[self.warmup] = 0
        # The first tap after each reset must pass the primary threshold.
        # A later one may use the lower secondary threshold.
        strong = np.flatnonzero(sums >= cfg.fire * cfg.window)
        active = np.unique(np.searchsorted(self.ends, strong, side="right"))
        clicks = []
        for i in active:
            a, b = self.starts[i], self.ends[i]
            clicks.extend(a + S.TG.simulate(q[a:b], cfg))
        return np.asarray(clicks, dtype=int)

    def score(self, p):
        clicks = self.clicks(p)
        out = Counter()
        for rec in self.records:
            i, j = np.searchsorted(clicks, [rec.start, rec.stop])
            local = clicks[i:j] - rec.start
            kind = rec.subtype
            if rec.negative:
                out["fp/"+kind] += len(local)
                out["min/"+kind] += rec.minutes
                continue
            veto = rec.rejected[local]
            out["human_no"] += int(veto.sum())
            matches = S.one_to_one(rec.refs, rec.times[local[~veto]])
            found = {i for i, _ in matches}
            out["ref/"+kind] += len(rec.refs)
            out["available/"+kind] += int(rec.observable.sum())
            out["hit/"+kind] += len(found)
            out["pairs"] += len(rec.pairs)
            out["both"] += sum(i in found and j in found for i,j in rec.pairs)
        return out


def summarize(counts):
    def group(prefix):
        return {k.split("/")[1]:v for k,v in counts.items() if k.startswith(prefix+"/")}
    fp, hits, possible = group("fp"), group("hit"), group("available")
    n = sum(possible.values())
    if n == 0 or not sum(group("min").values()):
        raise ValueError("Event CV needs observed development taps and negative recordings")
    recall = {k:hits.get(k,0)/v for k,v in possible.items() if v}
    if counts["pairs"]:
        recall["double_both"] = counts["both"]/counts["pairs"]
    return dict(recall=sum(hits.values())/n, matched=sum(hits.values()), available=n,
                references=sum(group("ref").values()), by_kind=recall,
                pairs=counts["pairs"], both=counts["both"], rejected_clicks=counts["human_no"],
                fp=fp, false_clicks=sum(fp.values()), observed_minutes=group("min"))


def combine(folds):
    """Pool counts across validation folds, then compare both conditions."""
    if set(folds) != set(E.DEV):
        raise ValueError("Event CV requires exactly development folds 1, 2 and 3")
    modes = {}
    for mode in MODES:
        counts = Counter()
        for f in E.DEV:
            counts.update(folds[f][mode])
        modes[mode] = summarize(counts)
    # Never average away poor placement. The counts are comparable because
    # every trial sees the identical frozen set of recordings and timestamps.
    robust = {k:min(m["by_kind"][k] for m in modes.values())
              for k in modes["nominal"]["by_kind"]}
    worst = {k:max(m["fp"][k] for m in modes.values()) for k in modes["nominal"]["fp"]}
    risk = sum(worst.values()) + max(m["rejected_clicks"] for m in modes.values())
    return dict(**modes, risk=risk, worst_fp=worst,
                event_score=float(np.mean(list(robust.values()))))


def guard_reasons(row, anchor):
    """Protect response before minimizing false clicks. A silent model cannot win."""
    reasons = []
    if row["f1"] < anchor["f1"] - F1_MARGIN:
        reasons.append("row_f1")
    for mode in MODES:
        candidate, base = row["event"][mode], anchor["event"][mode]
        if not candidate["matched"] or candidate["recall"] < base["recall"] - RECALL_MARGIN:
            reasons.append(mode+"/recall")
        for k in ("normal", "soft", "swipe", "double_both"):
            if candidate["by_kind"].get(k,0) < base["by_kind"].get(k,0) - RECALL_MARGIN:
                reasons.append(mode+"/"+k)
        for k in ("false_clicks", "rejected_clicks"):
            if candidate[k] > base[k]:
                reasons.append(mode+"/"+k)
    for k in PROTECTED:
        if row["event"]["worst_fp"].get(k,0) > anchor["event"]["worst_fp"].get(k,0):
            reasons.append(k)
    return reasons


def rank_trials(rows):
    """Freeze one joint ranking across both families before fitting finalists."""
    responsive = [r for r in rows if all(r["event"][k]["matched"] for k in MODES)]
    if not responsive:
        raise RuntimeError("No trial detected a development contact in both replay conditions")
    anchor = min(responsive, key=lambda r:(-r["f1"], r["bytes"], r["family"], r["trial"]))
    def key(r):
        e = r["event"]
        fails = r["guard_failures"]
        return (bool(fails), -r["f1"] if fails else 0,
                sum(e["worst_fp"].get(k,0) for k in PROTECTED),
                e["risk"], -e["event_score"], -r["f1"], r["bytes"], r["family"], r["trial"])
    for r in rows:
        r["guard_failures"] = guard_reasons(r, anchor)
    return sorted(rows, key=key), anchor


class EventSearch:
    """Read-only packed feature banks shared by concurrent Optuna workers."""

    directions = ("maximize", "minimize", "maximize", "minimize")

    def __init__(self, names, timelines, banks):
        self.names = list(names)
        self.timelines = timelines
        self.banks = banks

    def bind(self, names, folds):
        if (sorted(folds) != sorted(E.DEV) or set(names) != set(self.names)
                or len(set(names)) != len(self.names) or len(names) != len(self.names)):
            raise ValueError("TAP replay schema or fold mismatch")
        self.columns = np.array([self.names.index(n) for n in names])

    def enqueue(self, study, family, trials):
        """Start with a comparable pair inside the existing search space.

        Fit each configuration from scratch. Spending one/two of the requested
        trials on the same trees at different class balances lets even a short
        run compare their response under the fixed 0.85 threshold.
        """
        from train_tap_f1 import estimator_limit
        trees = min(96, estimator_limit(family))
        common = dict(preprocessing="none", n_features=min(64, len(self.names)))
        weights = (10.,) if trials < 4 else (10., 4.)
        for weight in weights:
            if family == "XGBoost":
                params = dict(xgb_n_estimators=trees, xgb_max_depth=6, xgb_leaf_budget_fraction=.82,
                              xgb_learning_rate=.15, xgb_min_child_weight=4., xgb_gamma=.5,
                              xgb_reg_alpha=1., xgb_reg_lambda=3., xgb_subsample=.9,
                              xgb_colsample_bytree=.9, xgb_max_bin=128, xgb_scale_pos_weight=weight)
            elif family == "LightGBM":
                params = dict(lgb_n_estimators=trees, lgb_max_depth=6, lgb_leaf_budget_fraction=.82,
                              lgb_learning_rate=.12, lgb_min_child_samples=10,
                              lgb_lambda_l1=1., lgb_lambda_l2=3., lgb_subsample=.9,
                              lgb_subsample_freq=1, lgb_colsample_bytree=.9,
                              lgb_min_split_gain=.01, lgb_scale_pos_weight=weight)
            else:
                raise ValueError(f"Unknown TAP family {family}")
            study.enqueue_trial({**common, **params})
        return len(weights)

    def evaluate(self, fold, model, pre, indices):
        from train_tap_f1 import predict_positive_probability
        columns = self.columns[indices]
        timeline = self.timelines[fold]
        result = {}
        for mode in MODES:
            bank = self.banks[fold, mode]
            p = np.empty(len(bank), np.float64)
            for i in range(0, len(bank), CHUNK):
                # Scalers may transform in place. Never hand them a shared view.
                x = np.take(bank[i:i+CHUNK], columns, axis=1)
                if pre is not None:
                    x = np.asarray(pre.transform(x), np.float32)
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite TAP replay after preprocessing")
                p[i:i+CHUNK] = predict_positive_probability(model, x)
            result[mode] = timeline.score(p)
        return result

    def finish(self, trial, folds):
        event = combine(folds)
        trial.set_user_attr("event_cv", event)
        return event["event_score"], event["risk"]

    def shortlist(self, studies, limit):
        rows = []
        trials = {}
        for family, completed in studies.items():
            for trial in completed:
                t = trial.user_attrs
                rows.append(dict(family=family, trial=trial.number, f1=float(trial.values[0]),
                                 bytes=t["mean_size_bytes"], event=t["event_cv"]))
                trials[family,trial.number] = trial
        ordered, anchor = rank_trials(rows)
        self.policy = dict(version=VERSION, folds=list(E.DEV), threshold=S.FIRE,
                           f1_margin=F1_MARGIN, recall_margin=RECALL_MARGIN,
                           tested=len(rows), eligible=sum(not row["guard_failures"] for row in rows),
                           reference=anchor, protected=list(PROTECTED))
        # Always keep the row-F1 comparator for the validation report.
        shortlist = ordered[:limit]
        if limit > 1 and anchor not in shortlist:
            shortlist[-1] = anchor
        self.plan = {(r["family"],r["trial"]):dict(order=i+1, **r) for i,r in enumerate(shortlist)}
        return [(key[0],trials[key]) for key in self.plan]


def prepare(records, label_dir, names, work, progress):
    """Build once from full development timelines. The caller deletes work after the run."""
    from . import binary_f1 as BF
    timelines = {f:Timeline() for f in E.DEV}
    paths = {(f,m):work/f"events-{f}-{m}.bin" for f in E.DEV for m in MODES}
    seen = set()
    progress("development_replay", files=0, file_total=len(records))
    with ExitStack() as stack:
        files = {k:stack.enter_context(path.open("wb")) for k,path in paths.items()}
        for i, (row, summary) in enumerate(records,1):
            f, sha = row["fold"], row["sha"]
            if f not in E.DEV or sha in seen or sha != summary["sha"] or summary["fold"] != f:
                raise ValueError("Invalid or repeated development recording")
            seen.add(sha)
            rel = row["path"].removesuffix(".gz")
            df,_ = E.read_df(E.data_path(row["path"]),sha)
            labels = np.load(label_dir/row.get("source_kind", row["kind"])/(Path(rel).name+".npy"),allow_pickle=False)
            t = E.TS.signals(df)["t"]
            idx = timelines[f].add(t, labels, row, summary.get("contact_answers",[]))
            if len(idx):
                frame = BF.B.no_wl_frame(df)
                for mode in MODES:
                    aug = BF.B.AUG.stress(Path(rel).name,"placement") if mode == "placement" else None
                    x = BF.feature_matrix(frame,rel,names,aug)[idx]
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite TAP replay feature")
                    np.ascontiguousarray(x,np.float32).tofile(files[f,mode])
            if i%50 == 0 or i == len(records):
                print("TAP DEVELOPMENT REPLAY", i, len(records), flush=True)
                progress("development_replay", files=i, file_total=len(records))
    banks = {}
    for f, timeline in timelines.items():
        if not timeline.size:
            raise ValueError(f"No uninterrupted development windows in fold {f}")
        timeline.seal()
        for mode in MODES:
            banks[f,mode] = np.memmap(paths[f,mode], mode="r", dtype=np.float32,
                                       shape=(timeline.size,len(names)))
    return EventSearch(names,timelines,banks)
