"""Reproduce the V12 single-change diagnostics outside the Optuna competition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import effort, encoder, labels, regression, soft, stability, timing, train, v12


def run(snapshot):
    """Use the automatic ledger, identical training parameters and new fold-local RFE for each change."""
    m, a = labels.load(snapshot)
    meta = train.index(m, a)
    x, valid = encoder.encode(a["raw"], meta["reset"], meta["counted"], lite=True)
    markers, skipped = timing.load_markers(m)
    events = timing.prepare(m, a, valid, markers, skipped=skipped)
    plan = soft.prepare(m, a, valid, train.targets(a, valid))
    original = dict(effort.relabel(m, a, plan, valid, events), refinement=None)
    refined = stability.refine(m, a, original, valid, events)
    recipes = {
        "control": original,
        "deboost": dict(original, release=refined["release"]),
        "target": dict(original, target=refined["target"]),
        "quiet": dict(original, refinement=refined["refinement"]),
    }
    # Trial 1 fits the V11.1 settings, using the single supplied recipe.
    # Apply penalties relative to the common control after each fit.
    rows = {}

    def silent(*args):
        pass

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, recipe in recipes.items():
            data = regression.prepare(
                m, a, meta, x, valid, recipe, events, folder, silent
            )
            chosen, pred, _ = v12.search(a, meta, x, {False: data}, folder, 1, silent)
            measure = regression.validation(a, meta, data)
            metrics = measure(pred, chosen["params"])
            if name == "control":
                anchor = metrics.copy()
            rows[name] = {
                "sampling": data["summary"],
                "scores": v12.compare(metrics, anchor),
                "with_smoothing": v12.compare(
                    measure(pred, dict(chosen["params"], steady=0.72)), anchor
                ),
            }
    return {"snapshot": m["id"], "settings": next(v12.seeds()), "recipes": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    print(json.dumps(run(parser.parse_args().snapshot), indent=2, allow_nan=False))
