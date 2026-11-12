"""Parent x path cross table for the RQ4 diagnostic.

The claim under test: fine-tunability is a stability property of the inherited
initialization, not predicted by post-prune accuracy. The diagnostic is cheap:
fine-tune the same pruned weights under 3 data orders; if the outcomes diverge,
the initialization sits at a bifurcation and fine-tuning is a lottery.

This script builds the (parent, data-order) -> best-val-accuracy table for
structured p60, computes each parent's divergence across data orders {0,1,2},
classifies parents as robust / weak-but-stable / unstable, and -- if post-prune
accuracy is available -- tests whether it predicts the outcome.

Data-order convention: data order d == shuffle with seed d. A run with
--seed d and --base-ckpt seed p is therefore (parent p, data order d). The
diagonal (parent p, data order p) lives in history_*_p60_finetune_seed{p};
off-diagonal cells live in history_*_p60_ft_par{p}_path{d}.

Usage:  python analyze_parpath.py
"""
from __future__ import annotations

import glob
import json
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
COLLAPSE = 0.15


def best_val(path):
    with open(path, encoding="utf-8") as f:
        h = json.load(f)
    return max(h["val_acc"])


def load_cell():
    """Return {(parent, data_order): best_val} for structured p60."""
    cells = {}

    # off-diagonal: history_structured_p60_ft_par{parent}_path{d}_seed{d}.json
    for p in glob.glob(os.path.join(OUT, "history_structured_p60_ft_par*_path*.json")):
        name = os.path.basename(p)
        m = re.match(r"history_structured_p60_ft_par(\d+)_path(\d+)_seed(\d+)\.json",
                     name)
        if not m:
            continue
        parent, d, seed = int(m.group(1)), int(m.group(2)), int(m.group(3))
        cells[(parent, d)] = best_val(p)

    # diagonal: history_structured_p60_finetune_seed{p}.json
    for p in glob.glob(os.path.join(OUT, "history_structured_p60_finetune_seed*.json")):
        name = os.path.basename(p)
        m = re.match(r"history_structured_p60_finetune_seed(\d+)\.json", name)
        if not m:
            continue
        parent = int(m.group(1))
        cells[(parent, parent)] = best_val(p)

    return cells


def post_prune():
    """{seed: acc_post} for structured p60, from prune_eval.json."""
    path = os.path.join(OUT, "prune_eval.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        pe = json.load(f)
    out = {}
    for r in pe:
        if r["method"] == "structured" and abs(r["ratio"] - 0.6) < 1e-6:
            if r.get("acc_post") is not None:
                out[r["seed"]] = r["acc_post"]
    return out


def classify(vals):
    """vals = outcomes across the three data orders."""
    n = len(vals)
    collapsed = [v for v in vals if v < COLLAPSE]
    rng = max(vals) - min(vals)
    if collapsed:
        return "UNSTABLE", collapsed, rng
    if rng < 0.05 and min(vals) > 0.75:
        return "robust", collapsed, rng
    return "weak", collapsed, rng


def main():
    cells = load_cell()
    pp = post_prune()

    parents = sorted({p for (p, _) in cells})
    print("=" * 92)
    print("structured p60: parent x data-order cross  (best val acc)")
    print("=" * 92)
    header = f"{'parent':>7s} | " + " | ".join(f"order {d}" for d in (0, 1, 2))
    header += f" | {'divergence':>10s} | {'class':>9s}"
    if pp:
        header += f" | {'post-prune':>10s}"
    print(header)
    print("-" * len(header))

    rows = []
    for parent in parents:
        vals = [cells.get((parent, d)) for d in (0, 1, 2)]
        present = [v for v in vals if v is not None]
        if len(present) < 3:
            row = f"{parent:>7d} | " + " | ".join(
                f"{v:.4f}" if v is not None else "   n/a " for v in vals)
            row += " |       n/a  | incomplete"
            if pp and parent in pp:
                row += f" | {pp[parent]:>10.4f}"
            print(row)
            continue
        klass, collapsed, rng = classify(present)
        row = f"{parent:>7d} | " + " | ".join(f"{v:.4f}" for v in vals)
        row += f" | {rng:>10.4f} | {klass:>9s}"
        if pp and parent in pp:
            row += f" | {pp[parent]:>10.4f}"
        print(row)
        rows.append({"parent": parent, "vals": present, "divergence": rng,
                     "class": klass, "n_collapsed": len(collapsed),
                     "post_prune": pp.get(parent)})

    # ---- post-prune vs divergence / collapse -----------------------------
    complete = [r for r in rows if r["post_prune"] is not None]
    if len(complete) >= 3:
        print("\n[post-prune accuracy as a predictor]")
        pp_vals = [r["post_prune"] for r in complete]
        div_vals = [r["divergence"] for r in complete]
        col_vals = [r["n_collapsed"] for r in complete]
        print("  parent  post-prune  divergence  collapsed")
        for r in sorted(complete, key=lambda x: x["post_prune"]):
            print(f"  {r['parent']:>6d}  {r['post_prune']:>10.4f}  "
                  f"{r['divergence']:>10.4f}  {r['n_collapsed']:>9d}")
        # rank correlation (Spearman) between post-prune and divergence
        if len(complete) >= 4:
            import statistics
            def rank(xs):
                order = sorted(range(len(xs)), key=lambda i: xs[i])
                r = [0] * len(xs)
                for i, idx in enumerate(order):
                    r[idx] = i + 1
                return r
            rp = rank(pp_vals)
            rd = rank(div_vals)
            d2 = sum((a - b) ** 2 for a, b in zip(rp, rd))
            n = len(complete)
            rho = 1 - 6 * d2 / (n * (n * n - 1))
            print(f"\n  Spearman(post-prune, divergence) = {rho:+.3f}  (n={n})")
            print("  NOTE: n is small; this is descriptive, not confirmatory.")

    print(f"\nparent count = {len(rows)}")


if __name__ == "__main__":
    main()
