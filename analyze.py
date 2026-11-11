"""Aggregate every CPU result into the tables the report needs.

Rewritten because the first version could not see most of the data: it
hard-coded SEEDS = (0, 1, 2) and globbed only ``*_finetune`` / ``*_scratch``,
so the 70-run matrix (scratch20, ft100_lr01, ft20_lr1, ft_ctl, extra seeds,
parent x path, p10/p55) was invisible to it.

Three things this version does differently:

1. **Seed-agnostic.** Every cell reports however many seeds exist.
2. **Bimodal cells are not averaged.** A cell with at least one run at chance
   level and at least one far above it is reported as a collapse count plus
   the survivor median. The mean of {0.100, 0.799, 0.658} describes neither
   mode, and reporting it as "0.519 +- 0.369" hides the only interesting fact.
3. **Realisation is computed explicitly.** realisation = measured latency
   reduction / analytic MAC reduction. The denominator is exact (it follows
   from tensor shapes), the numerator is measured; the ratio is the report's
   central quantity.

Missing inputs are reported as missing rather than crashing, so this can run
before the queue drains.

Usage:  python analyze.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import statistics

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")

# A best-validation accuracy below this is a collapse (chance = 0.10 on ten
# classes), not merely a weak model. Used only to classify cells, never to
# drop data.
COLLAPSE = 0.15
PAIR_THRESHOLD = 0.005  # 0.5 accuracy points, for matched-accuracy pairs

ARM_LABEL = {
    "finetune":   "fine-tune 20ep lr0.01",
    "scratch":    "scratch 100ep lr0.1",
    "scratch20":  "scratch 20ep lr0.1",
    "ft100_lr01": "fine-tune 100ep lr0.01",
    "ft20_lr1":   "fine-tune 20ep lr0.1",
    "ft_ctl":     "fine-tune 100ep lr0.1",
    "ft_lr001":   "fine-tune 20ep lr0.001",
    "ft_repro":   "fine-tune 20ep lr0.01 (repeat)",
    "par_path":   "parent x path cross",
}
ARM_ORDER = ["finetune", "scratch20", "scratch", "ft100_lr01", "ft20_lr1",
             "ft_ctl", "ft_lr001", "ft_repro", "par_path"]

SUFFIX_TO_ARM = {k: k for k in ("finetune", "scratch", "scratch20",
                               "ft100_lr01", "ft20_lr1", "ft_ctl",
                               "ft_lr001", "ft_repro")}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def parse_tag(tag):
    """'structured_p60_finetune' -> ('structured', 60, 'finetune')."""
    if tag == "baseline":
        return ("dense", 0, "dense")
    m = re.match(r"^(unstructured|structured)_p(\d+)_(.+)$", tag)
    if not m:
        return None
    method, pct, suffix = m.group(1), int(m.group(2)), m.group(3)
    if re.match(r"^ft_par\d+_path\d+$", suffix):
        return (method, pct, "par_path")
    arm = SUFFIX_TO_ARM.get(suffix)
    return (method, pct, arm) if arm else None


def load_histories():
    """{(method, pct, arm): {seed: best_val_acc}}"""
    cells = {}
    for path in sorted(glob.glob(os.path.join(OUT, "history_*.json"))):
        name = os.path.basename(path)[len("history_"):-len(".json")]
        m = re.match(r"^(.*)_seed(\d+)$", name)
        if not m:
            continue
        parsed = parse_tag(m.group(1))
        if parsed is None:
            continue
        with open(path, encoding="utf-8") as f:
            h = json.load(f)
        cells.setdefault(parsed, {})[int(m.group(2))] = max(h["val_acc"])
    return cells


def load_json(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def cell_stats(seedmap):
    seeds = sorted(seedmap)
    vals = [seedmap[s] for s in seeds]
    n = len(vals)
    collapsed = [s for s in seeds if seedmap[s] < COLLAPSE]
    survivors = [seedmap[s] for s in seeds if seedmap[s] >= COLLAPSE]
    return {
        "n": n, "seeds": seeds, "vals": vals,
        "collapsed_seeds": collapsed,
        "bimodal": 0 < len(collapsed) < n,
        "median": statistics.median(vals),
        "mean": statistics.fmean(vals),
        "std": statistics.stdev(vals) if n > 1 else 0.0,
        "survivor_median": statistics.median(survivors) if survivors else None,
        "min": min(vals), "max": max(vals),
    }


def fmt(st):
    if st is None:
        return "missing"
    if st["bimodal"]:
        return (f"{len(st['collapsed_seeds'])}/{st['n']} collapsed, "
                f"survivors median {st['survivor_median']:.4f} "
                f"[{st['min']:.4f}-{st['max']:.4f}]")
    return f"{st['mean']:.4f} +/- {st['std']:.4f} (n={st['n']})"


def point(st):
    """Single number for a cell: survivor median if bimodal, else the mean."""
    if st is None:
        return None
    return st["survivor_median"] if st["bimodal"] else st["mean"]


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    cells = load_histories()
    stats = {k: cell_stats(v) for k, v in cells.items()}

    pe = load_json("prune_eval.json") or []
    eff = {}
    for r in pe:
        eff[(r["method"], int(round(r["ratio"] * 100)))] = r

    lat = load_json("latency_protocol.json")
    lat1 = {}
    if lat:
        for row in lat["rows"]:
            if row["batch"] == 1:
                lat1[row["model"]] = row

    summary = {"cells": {}, "rq1": [], "rq2": [], "rq3": [], "rq4": [],
               "pairs_accuracy": [], "pairs_nominal": []}

    # ---- every cell ----------------------------------------------------
    print("=" * 92)
    print("ALL CELLS  (bimodal cells are reported by collapse count, never averaged)")
    print("=" * 92)
    for arm in ARM_ORDER:
        rows = [(k, v) for k, v in stats.items() if k[2] == arm]
        if not rows:
            continue
        print(f"\n[{arm}] {ARM_LABEL[arm]}")
        for (method, pct, _), st in sorted(rows, key=lambda kv: (kv[0][0], kv[0][1])):
            print(f"  {method:12s} p{pct:<3d} {fmt(st)}")
            summary["cells"][f"{method}_p{pct}_{arm}"] = st

    dense_pe = next((r for r in pe if r["method"] == "dense"), None)
    dense_mac = dense_pe["dense_macs"] if dense_pe else None

    # ---- RQ1: post-prune vs post-finetune -------------------------------
    print("\n" + "=" * 92)
    print("RQ1  pruning damage vs what fine-tuning recovers")
    print("=" * 92)
    print(f"{'method':12s} {'ratio':>6s} {'post-prune':>12s} {'fine-tuned':>34s}")
    for method in ("unstructured", "structured"):
        for pct in sorted({k[1] for k in stats if k[0] == method and k[2] == "finetune"}):
            post = [r["acc_post"] for r in pe
                    if r["method"] == method and int(round(r["ratio"] * 100)) == pct
                    and r.get("acc_post") is not None]
            post_m = statistics.fmean(post) if post else None
            st = stats.get((method, pct, "finetune"))
            print(f"{method:12s} {pct:>5d}% "
                  f"{(f'{post_m:.4f}' if post_m is not None else 'n/a'):>12s} "
                  f"{fmt(st):>34s}")
            summary["rq1"].append({"method": method, "ratio": pct / 100,
                                   "post_prune": post_m, "finetuned": st})

    # ---- RQ3: latency, MAC reduction, realisation -----------------------
    if lat1 and dense_mac:
        print("\n" + "=" * 92)
        print("RQ3  analytic MAC reduction vs measured latency reduction (batch 1)")
        print("=" * 92)
        print(f"{'model':20s} {'MAC drop':>9s} {'lat ms':>9s} {'lat drop':>9s} "
              f"{'realisation':>12s} {'speedup':>8s}")
        dense_lat = lat1["dense"]["median_ms"]
        for method in ("unstructured", "structured"):
            for pct in sorted(k[1] for k in eff if k[0] == method):
                key = f"{method}_p{pct}"
                if key not in lat1 or (method, pct) not in eff:
                    continue
                r = eff[(method, pct)]
                mac_drop = 1.0 - r["dense_macs"] / dense_mac
                lr_ = lat1[key]["median_ms"]
                lat_drop = 1.0 - lr_ / dense_lat
                # realisation is undefined when nothing was removed from the
                # dense computation (unstructured): 0/0, not a small number
                real = (lat_drop / mac_drop) if mac_drop > 1e-9 else None
                print(f"{key:20s} {100*mac_drop:>8.1f}% {lr_:>9.4f} "
                      f"{100*lat_drop:>8.1f}% "
                      f"{(f'{real:.3f}' if real is not None else 'n/a'):>12s} "
                      f"{dense_lat/lr_:>7.2f}x")
                summary["rq3"].append({
                    "model": key, "method": method, "ratio": pct / 100,
                    "dense_macs": r["dense_macs"], "mac_drop": mac_drop,
                    "latency_ms": lr_, "latency_drop": lat_drop,
                    "realisation": real, "speedup": dense_lat / lr_})
    else:
        print("\n[RQ3 skipped] latency_protocol.json or prune_eval.json missing")

    # ---- RQ2: the three comparison modes --------------------------------
    print("\n" + "=" * 92)
    print("RQ2  three comparison modes")
    print("=" * 92)

    ft = {k: v for k, v in stats.items() if k[2] == "finetune"}
    u_pts = {k[1]: v for k, v in ft.items() if k[0] == "unstructured"}
    s_pts = {k[1]: v for k, v in ft.items() if k[0] == "structured"}

    print("\n(a) equal per-layer budget parameter (NOT equal compression)")
    for pct in sorted(set(u_pts) | set(s_pts)):
        print(f"  p{pct:<3d} u: {fmt(u_pts.get(pct)):42s} s: {fmt(s_pts.get(pct))}")

    print("\n(b) matched accuracy (|delta| <= 0.5pp)")
    for pct_u, st_u in sorted(u_pts.items()):
        for pct_s, st_s in sorted(s_pts.items()):
            a, b = point(st_u), point(st_s)
            if a is None or b is None or abs(a - b) > PAIR_THRESHOLD:
                continue
            ku, ks = f"unstructured_p{pct_u}", f"structured_p{pct_s}"
            lu = lat1.get(ku, {}).get("median_ms")
            ls = lat1.get(ks, {}).get("median_ms")
            ratio_txt = f"{lu/ls:.2f}x" if lu and ls else "n/a"
            print(f"  u-p{pct_u} ({a:.4f}) vs s-p{pct_s} ({b:.4f})  "
                  f"delta {100*(a-b):+.2f}pp  latency {ratio_txt}")
            summary["pairs_accuracy"].append({
                "u_ratio": pct_u / 100, "s_ratio": pct_s / 100,
                "u_acc": a, "s_acc": b, "delta_pp": 100 * (a - b),
                "u_latency_ms": lu, "s_latency_ms": ls,
                "speedup": (lu / ls) if lu and ls else None})

    print("\n(c) matched nominal computation (analytic; unstructured nominal =/= executed)")
    for pct_u in sorted(k[1] for k in eff if k[0] == "unstructured"):
        ru = eff[("unstructured", pct_u)]
        best = None
        for pct_s in sorted(k[1] for k in eff if k[0] == "structured"):
            rs = eff[("structured", pct_s)]
            gap = abs(ru["nominal_macs"] - rs["dense_macs"]) / ru["nominal_macs"]
            if best is None or gap < best[0]:
                best = (gap, pct_s, rs)
        if best is None:
            continue
        gap, pct_s, rs = best
        st_u, st_s = u_pts.get(pct_u), s_pts.get(pct_s)
        ku, ks = f"unstructured_p{pct_u}", f"structured_p{pct_s}"
        lu = lat1.get(ku, {}).get("median_ms")
        ls = lat1.get(ks, {}).get("median_ms")
        print(f"  u-p{pct_u} ({ru['nominal_macs']/1e6:.1f}M) vs s-p{pct_s} "
              f"({rs['dense_macs']/1e6:.1f}M, gap {100*gap:.1f}%)  "
              f"acc u={point(st_u) if st_u else float('nan'):.4f} "
              f"s={point(st_s) if st_s else float('nan'):.4f}  "
              f"speedup {f'{lu/ls:.2f}x' if lu and ls else 'n/a'}")
        summary["pairs_nominal"].append({
            "u_ratio": pct_u / 100, "s_ratio": pct_s / 100,
            "u_nominal_macs": ru["nominal_macs"], "s_dense_macs": rs["dense_macs"],
            "gap": gap,
            "u_acc": point(st_u) if st_u else None,
            "s_acc": point(st_s) if st_s else None,
            "speedup": (lu / ls) if lu and ls else None})

    # ---- RQ4: the (initialization x budget) matrix ----------------------
    print("\n" + "=" * 92)
    print("RQ4  same compact architecture, four ways to obtain it")
    print("=" * 92)
    print(f"{'ratio':>6s} {'inherited 20ep .01':>24s} {'random 20ep .1':>24s} "
          f"{'random 100ep .1':>24s} {'inherited 100ep .01':>24s}")
    for pct in sorted({k[1] for k in stats if k[0] == "structured"}):
        row = [stats.get(("structured", pct, a))
               for a in ("finetune", "scratch20", "scratch", "ft100_lr01")]
        print(f"{pct:>5d}% " + " ".join(f"{fmt(s):>24s}" for s in row))
        summary["rq4"].append({"ratio": pct / 100,
                               **{a: stats.get(("structured", pct, a))
                                  for a in ("finetune", "scratch20", "scratch",
                                            "ft100_lr01", "ft20_lr1", "ft_ctl")}})

    # ---- write ---------------------------------------------------------
    with open(os.path.join(OUT, "analysis_v2.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    with open(os.path.join(OUT, "analysis_v2.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "method", "ratio", "n", "bimodal", "collapses",
                    "mean", "std", "median", "survivor_median", "min", "max",
                    "seeds"])
        for (method, pct, arm), st in sorted(stats.items()):
            w.writerow([arm, method, pct / 100, st["n"], st["bimodal"],
                        len(st["collapsed_seeds"]), f"{st['mean']:.6f}",
                        f"{st['std']:.6f}", f"{st['median']:.6f}",
                        (f"{st['survivor_median']:.6f}"
                         if st["survivor_median"] is not None else ""),
                        f"{st['min']:.6f}", f"{st['max']:.6f}",
                        " ".join(str(s) for s in st["seeds"])])

    print(f"\nwritten -> {os.path.join(OUT, 'analysis_v2.json')}")
    print(f"written -> {os.path.join(OUT, 'analysis_v2.csv')}")


if __name__ == "__main__":
    main()
