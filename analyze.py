"""Aggregate all experiment results into tables and CSV for the report.

Reads outputs/*.json (baseline / finetune / scratch histories, prune_eval,
latency) and prints, per research question:
  - RQ1: accuracy vs pruning ratio (post-prune and post-finetune, both methods)
  - RQ2: efficiency trade-offs (params / dense MACs / nominal MACs / latency)
  - RQ3: nominal compression vs measured speedup
  - RQ4: scratch vs fine-tune on the same compact architectures

Also writes outputs/analysis_summary.json and outputs/analysis_tables.csv.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics

import torch  # noqa: F401  (ensures the env has torch; not strictly needed)

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
RATIOS = (0.2, 0.4, 0.6, 0.8)
METHODS = ("unstructured", "structured")
SEEDS = (0, 1, 2)


def mean_std(vals):
    vals = list(vals)
    if not vals:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def load_history(pattern):
    out = {}
    for p in glob.glob(os.path.join(OUT, pattern)):
        name = os.path.basename(p)
        h = json.load(open(p, encoding="utf-8"))
        out[name] = h
    return out


def best_of(histories, method, ratio, mode):
    vals = []
    for seed in SEEDS:
        fname = f"history_{method}_p{int(ratio*100)}_{mode}_seed{seed}.json"
        if fname in histories:
            vals.append(max(histories[fname]["val_acc"]))
    return mean_std(vals)


def main():
    # dense baselines
    base_hist = load_history("history_baseline_seed*.json")
    dense_vals = [max(h["val_acc"]) for h in base_hist.values() if "val_acc" in h]
    dense_mean, dense_std = mean_std(dense_vals)

    ft_hist = load_history("history_*_finetune_seed*.json")
    sc_hist = load_history("history_*_scratch_seed*.json")

    pe = json.load(open(os.path.join(OUT, "prune_eval.json"), encoding="utf-8"))
    lat = json.load(open(os.path.join(OUT, "latency.json"), encoding="utf-8"))
    lat_rows = {r["model"]: r for r in lat["rows"]}

    # helper: efficiency stats per method/ratio from prune_eval
    def eff(method, ratio):
        rows = [r for r in pe if r["method"] == method and abs(r["ratio"] - ratio) < 1e-6]
        if not rows:
            return {}
        r = rows[0]
        return {k: r[k] for k in ("tensor_parameters", "dense_macs", "nominal_macs",
                                  "nonzero_weights_conv")}

    # helper: post-prune / post-finetune accuracy (mean over seeds)
    def acc(method, ratio, key):
        rows = [r for r in pe if r["method"] == method and abs(r["ratio"] - ratio) < 1e-6]
        return mean_std([r[key] for r in rows if r.get(key) is not None])

    print("=" * 78)
    print(f"DENSE BASELINE: {dense_mean:.4f} ± {dense_std:.4f}  (n={len(dense_vals)})")
    print("=" * 78)

    rows_out = []

    # ---- RQ1 ----
    print("\n[RQ1] accuracy vs pruning ratio (val_acc, mean over 3 seeds)")
    print(f"{'method':12s} {'ratio':>6s} {'post':>8s} {'ft':>8s} {'scratch':>8s}")
    for method in METHODS:
        for ratio in RATIOS:
            post_m, post_s = acc(method, ratio, "acc_post")
            ft_m, ft_s = acc(method, ratio, "acc_finetuned")
            sc_m, sc_s = best_of(sc_hist, method, ratio, "scratch") if method == "structured" else (None, None)
            print(f"{method:12s} {int(ratio*100):>4}% "
                  f"{fmt(post_m, post_s):>8s} {fmt(ft_m, ft_s):>8s} {fmt(sc_m, sc_s):>8s}")

    # ---- RQ2 ----
    print("\n[RQ2] efficiency (params, MACs, latency) per method/ratio")
    print(f"{'method':12s} {'ratio':>6s} {'params':>10s} {'denseMAC':>10s} "
          f"{'nomMAC':>10s} {'lat(ms)':>8s} {'spdup':>7s}")
    for method in METHODS:
        for ratio in RATIOS:
            e = eff(method, ratio)
            key = f"{method}_p{int(ratio*100)}"
            lr = lat_rows.get(key, {})
            print(f"{method:12s} {int(ratio*100):>4}% "
                  f"{e.get('tensor_parameters',0):>10,} "
                  f"{e.get('dense_macs',0):>10,} "
                  f"{e.get('nominal_macs',0):>10,} "
                  f"{lr.get('median_ms',0):>8.3f} "
                  f"{lr.get('speedup',0):>6.2f}x")

    # ---- RQ3 ----
    print("\n[RQ3] nominal MAC reduction vs measured speedup (structured)")
    dense_macs = eff("unstructured", 0.2)["dense_macs"]  # dense MACs are shared
    print(f"{'ratio':>6s} {'nomMAC drop':>12s} {'denseMAC drop':>13s} {'speedup':>8s}")
    for ratio in RATIOS:
        e = eff("structured", ratio)
        key = f"structured_p{int(ratio*100)}"
        sp = lat_rows.get(key, {}).get("speedup", 0)
        nom_drop = 1 - e["nominal_macs"] / dense_macs
        dense_drop = 1 - e["dense_macs"] / dense_macs
        print(f"{int(ratio*100):>4}% {nom_drop*100:>11.1f}% {dense_drop*100:>12.1f}% {sp:>7.2f}x")

    # ---- RQ4 ----
    print("\n[RQ4] scratch vs fine-tune on same compact (structured) architecture")
    print(f"{'ratio':>6s} {'scratch':>16s} {'finetune':>16s} {'diff':>8s}")
    for ratio in RATIOS:
        sc_m, sc_s = best_of(sc_hist, "structured", ratio, "scratch")
        ft_m, ft_s = best_of(ft_hist, "structured", ratio, "finetune")
        d = (sc_m - ft_m) if (sc_m is not None and ft_m is not None) else None
        print(f"{int(ratio*100):>4}% {fmt(sc_m, sc_s):>16s} {fmt(ft_m, ft_s):>16s} "
              f"{('' if d is None else f'{d*100:+.1f}pp'):>8s}")

    # ---- matched pairs (RQ2, outline / 04) ----
    print("\n[matched accuracy] cross-method pairs within 0.5pp, comparing latency")
    acc_rows = []
    for method in METHODS:
        for ratio in RATIOS:
            ft_m, _ = acc(method, ratio, "acc_finetuned")
            key = f"{method}_p{int(ratio*100)}"
            ms = lat_rows.get(key, {}).get("median_ms")
            acc_rows.append((method, ratio, ft_m, ms))
    found = False
    for a in acc_rows:
        for b in acc_rows:
            if a[0] == b[0]:
                continue
            if a[2] is None or b[2] is None:
                continue
            if abs(a[2] - b[2]) <= 0.005 and a[3] is not None and b[3] is not None:
                faster = a if a[3] < b[3] else b
                slower = b if a[3] < b[3] else a
                print(f"  {a[0]}p{int(a[1]*100)} ({a[2]:.4f}, {a[3]:.3f}ms)  vs  "
                      f"{b[0]}p{int(b[1]*100)} ({b[2]:.4f}, {b[3]:.3f}ms)  "
                      f"-> {faster[0]} is {slower[3]/faster[3]:.2f}x faster")
                found = True
    if not found:
        print("  no matched-accuracy pairs within 0.5pp")

    print("\n[matched computation] note on dense-MAC matching:")
    print("  unstructured dense MACs are constant (167M); structured max is 107M,")
    print("  so the two methods never match on dense computation. This is itself")
    print("  the RQ3 finding (zeroed weights do not reduce dense execution).")

    # ---- dying-ReLU flag ----
    print("\n[note] structured p60 finetune seeds that collapsed (val_acc ~ 0.10):")
    for seed in SEEDS:
        f = os.path.join(OUT, f"history_structured_p60_finetune_seed{seed}.json")
        if os.path.exists(f):
            h = json.load(open(f, encoding="utf-8"))
            if max(h["val_acc"]) < 0.15:
                print(f"  seed {seed}: best={max(h['val_acc']):.4f} (dying ReLU / collapse)")

    # ---- write CSV ----
    csv_path = os.path.join(OUT, "analysis_tables.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "ratio", "acc_post_mean", "acc_post_std",
                    "acc_ft_mean", "acc_ft_std", "acc_scratch_mean", "acc_scratch_std",
                    "params", "dense_macs", "nominal_macs", "latency_ms", "speedup"])
        for method in METHODS:
            for ratio in RATIOS:
                post_m, post_s = acc(method, ratio, "acc_post")
                ft_m, ft_s = acc(method, ratio, "acc_finetuned")
                sc_m, sc_s = best_of(sc_hist, method, ratio, "scratch") if method == "structured" else (None, None)
                e = eff(method, ratio)
                key = f"{method}_p{int(ratio*100)}"
                lr = lat_rows.get(key, {})
                w.writerow([method, ratio, post_m, post_s, ft_m, ft_s, sc_m, sc_s,
                            e.get("tensor_parameters"), e.get("dense_macs"),
                            e.get("nominal_macs"), lr.get("median_ms"), lr.get("speedup")])
    print(f"\nwritten -> {csv_path}")


def fmt(m, s):
    if m is None:
        return "     n/a"
    if s is None:
        return f"{m:.4f}"
    return f"{m:.4f}±{s:.4f}"


if __name__ == "__main__":
    main()
