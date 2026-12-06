"""Test-set evaluation, with the analysis fixed BEFORE the numbers are seen.

Why this file must be written first: every accuracy reported so far is a
validation number, and that same validation set chose the checkpoint
(best_val_acc). Reported accuracy is therefore the maximum over ~100 epochs,
biased upward by 0.1-0.4pp (measured as best-val minus final-val). The test
split has never been touched, so it can correct that -- but only once. If we
look at test and then choose which pair to feature, the split is burned.

So the rules are fixed here, in code:

  R1  every checkpoint in checkpoints/best_*.pt is evaluated; nothing is
      selected after the fact
  R2  the headline number is test top-1 accuracy; validation is reported only
      to quantify the selection gap
  R3  a test number below its validation number is EXPECTED, not a failure:
      the gap estimates the selection bias
  R4  matched-accuracy pairs use the same 0.5pp threshold as on validation
  R5  if no pair survives on test, the report presents the efficiency frontier
      and states that the pair did not replicate. We do NOT re-search for a
      pair at a new threshold.

Usage:
    python eval_test.py [--threads 32]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict

import torch

from config import Config
from data import build_dataloaders
from eval import evaluate
from model import AlexNetCIFAR
from prune import prune_unstructured, structured_keep_indices, build_compact
from train import get_device, set_threads
from utils import load_checkpoint_state

PAIR_THRESHOLD = 0.005  # 0.5 accuracy points, same as the validation analysis


def parse_tag(fname):
    """best_{tag}_seed{N}.pt -> (tag, seed)."""
    m = re.match(r"best_(.+)_seed(\d+)\.pt$", fname)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def resolve(tag, seed):
    """tag -> (method, ratio, parent_seed).

    The architecture is rebuilt from the PARENT dense checkpoint, not from the
    training seed: in the parent x path cross the two differ, and for
    scratch runs the training seed never touched the architecture at all.
    """
    if tag == "baseline":
        return "dense", 0.0, seed
    m = re.search(r"_par(\d+)_path(\d+)$", tag)
    parent = int(m.group(1)) if m else seed
    m = re.search(r"_p(\d+)_", tag)
    ratio = int(m.group(1)) / 100.0
    method = "unstructured" if tag.startswith("unstructured") else "structured"
    return method, ratio, parent


def build_arch(method, ratio, parent_dense):
    if method == "structured":
        keep = structured_keep_indices(parent_dense, ratio)
        return build_compact(parent_dense, keep)
    model, _ = prune_unstructured(parent_dense, ratio)
    return model


def main():
    ap = argparse.ArgumentParser(description="Test-set evaluation (pre-registered)")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    base = os.path.dirname(os.path.abspath(__file__))
    cfg = Config()
    cfg.data.root = args.data_dir or base
    meta_path = os.path.join(base, "outputs", "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg.data.mean = tuple(meta["mean"])
        cfg.data.std = tuple(meta["std"])

    _, _, test_loader = build_dataloaders(
        cfg.data.root, os.path.join(base, "outputs", "indices.npz"),
        cfg.data.mean, cfg.data.std, cfg.train.batch_size, seed=0)

    device = get_device()
    ckpt_dir = os.path.join(base, "checkpoints")
    print(f"device={device}")

    # parent dense models, keyed by seed
    parents = {}
    for p in sorted(glob.glob(os.path.join(ckpt_dir, "best_baseline_seed*.pt"))):
        seed = int(re.search(r"seed(\d+)\.pt$", p).group(1))
        m = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
        m.load_state_dict(load_checkpoint_state(p, device))
        parents[seed] = m.to(device)

    rows = []
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "best_*.pt"))):
        fname = os.path.basename(path)
        tag, seed = parse_tag(fname)
        if tag is None:
            continue
        method, ratio, parent = resolve(tag, seed)
        if parent not in parents:
            print(f"  skip {fname}: parent seed {parent} missing")
            continue

        if method == "dense":
            model = parents[seed]
        else:
            model = build_arch(method, ratio, parents[parent]).to(device)

        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
        model = model.to(device)
        test_acc = evaluate(model, test_loader, device)["accuracy"]
        val_acc = float(ckpt.get("val_acc", float("nan")))

        rows.append({"tag": tag, "seed": seed, "method": method,
                     "ratio": ratio, "parent": parent,
                     "val_acc": val_acc, "test_acc": test_acc,
                     "gap": val_acc - test_acc})
        print(f"  {tag:44s} s{seed}  val={val_acc:.4f}  test={test_acc:.4f}  "
              f"gap={val_acc - test_acc:+.4f}")

    out = {"pair_threshold": PAIR_THRESHOLD,
           "rules": ["all best_* evaluated", "test is the headline number",
                     "test < val is expected (selection bias)",
                     "pairs at 0.5pp; no re-search if none survives"],
           "rows": rows}
    out_path = os.path.join(base, "outputs", "test_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    gaps = [r["gap"] for r in rows if r["gap"] == r["gap"]]
    if gaps:
        print(f"\nselection gap: mean {sum(gaps) / len(gaps):+.4f} "
              f"min {min(gaps):+.4f} max {max(gaps):+.4f}  (n={len(gaps)})")

    # ---- R4/R5: report test accuracy of PRE-REGISTERED validation pairs -----
    # Pairs are fixed on validation in outputs/matched_pairs_val.json; here we
    # only look up test accuracy of those fixed arms. We never search for a pair
    # using test accuracy, so the test set cannot drive pair selection.
    print("\n[pre-registered pairs (validation), test accuracy reported]")
    pairs_path = os.path.join(base, "outputs", "matched_pairs_val.json")
    if not os.path.exists(pairs_path):
        print("  matched_pairs_val.json missing -> run save_matched_pairs.py first")
    else:
        pre = json.load(open(pairs_path, encoding="utf-8"))["pairs"]
        acc = defaultdict(list)
        for r in rows:
            if r["tag"].endswith("_finetune"):
                acc[(r["method"], round(r["ratio"], 2))].append(r["test_acc"])
        for p in pre:
            uk, sk = (p["u_method"], p["u_ratio"]), (p["s_method"], p["s_ratio"])
            if uk in acc and sk in acc:
                ut, st = statistics.median(acc[uk]), statistics.median(acc[sk])
                print(f"  u-p{int(p['u_ratio'] * 100)} ({ut:.4f}) vs "
                      f"s-p{int(p['s_ratio'] * 100)} ({st:.4f})  {100 * (ut - st):+.2f}pp")

    print(f"\nwritten -> {out_path}")


if __name__ == "__main__":
    main()
