"""Independent leaf traversal and float32 accumulation for the embedded check."""

import export_plus as EX
import numpy as np
from . import train


def predict(model, x):
    """Route with LightGBM itself, sum leaves using firmware float32 arithmetic."""
    booster = model.booster_
    dump = booster.dump_model()
    initial = EX._lgbm_init_score(model, dump)
    leaves = []

    def visit(node, values):
        if "leaf_value" in node:
            values[node.get("leaf_index", 0)] = node["leaf_value"]
        else:
            visit(node["left_child"], values)
            visit(node["right_child"], values)

    for tree in dump["tree_info"]:
        values = np.zeros(tree["num_leaves"], "f4")
        visit(tree["tree_structure"], values)
        leaves.append(values)
    out = np.full(len(x), initial, "f4")
    for j in range(0, len(x), 32768):
        sl = slice(j, j + 32768)
        ix = booster.predict(x[sl], pred_leaf=True, num_threads=train.threads()).reshape(-1, len(leaves))
        for i, table in enumerate(leaves):
            out[sl] += table[ix[:, i]]
    return out
