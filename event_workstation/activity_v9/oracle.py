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


def probability(margin):
    """Float32 mirror of the portable binary link in LP_ACTIVITY.h."""
    x = np.asarray(margin, "f4")
    z = np.minimum(abs(x), np.float32(16)) * np.float32(0.0625)
    z2 = z * z
    even = 1680 + z2 * (180 + z2)
    odd = z * (840 + 20 * z2)
    e = (even - odd) / (even + odd)
    for _ in range(4):
        e = e * e
    return np.where(x < 0, e, np.float32(1)) / (1 + e)
