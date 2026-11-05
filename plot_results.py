"""Plot the four RQ figures for the report (NeurIPS-format, vector output).

Figures (each saved to outputs/figures/ as .pdf and .png):
  fig1_rq1_accuracy_vs_ratio   accuracy vs pruning ratio, post-prune vs post-ft
  fig2_rq2_accuracy_latency    accuracy vs measured latency (trade-off)
  fig3_rq3_speedup             nominal MAC reduction vs measured speedup
  fig4_rq4_scratch_vs_ft       scratch vs fine-tune on compact architectures

Colors follow the validated categorical palette (blue/orange as the first two
slots, aqua as the third), so unstructured/structured are distinguishable under
CVD simulation. No rainbow, no dual axes.
"""
from __future__ import annotations

import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

RATIOS = (0.2, 0.4, 0.6, 0.8)
RATIO_LABELS = ("20%", "40%", "60%", "80%")
SEEDS = (0, 1, 2)

# categorical slots (light mode, from the validated default palette)
BLUE = "#2a78d6"      # slot 1 -> unstructured
ORANGE = "#eb6834"    # slot 2 -> structured
AQUA = "#1baf7a"      # slot 3 -> structured scratch
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_history(pattern):
    out = {}
    for p in glob.glob(os.path.join(OUT, pattern)):
        h = json.load(open(p, encoding="utf-8"))
        out[os.path.basename(p)] = h
    return out


def best_mean_std(hist, method, ratio, mode):
    vals = []
    for seed in SEEDS:
        fname = f"history_{method}_p{int(ratio*100)}_{mode}_seed{seed}.json"
        if fname in hist:
            vals.append(max(hist[fname]["val_acc"]))
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)


def load_pe():
    pe = json.load(open(os.path.join(OUT, "prune_eval.json"), encoding="utf-8"))
    # dict: (method, ratio) -> {acc_post: (m,s), acc_ft: (m,s)}
    out = {}
    for method in ("unstructured", "structured"):
        for ratio in RATIOS:
            rows = [r for r in pe if r["method"] == method and abs(r["ratio"] - ratio) < 1e-6]
            post = [r["acc_post"] for r in rows if r.get("acc_post") is not None]
            ft = [r["acc_finetuned"] for r in rows if r.get("acc_finetuned") is not None]
            out[(method, ratio)] = {
                "post": (statistics.mean(post), statistics.stdev(post) if len(post) > 1 else 0.0),
                "ft": (statistics.mean(ft), statistics.stdev(ft) if len(ft) > 1 else 0.0),
            }
    return out


def load_latency():
    lat = json.load(open(os.path.join(OUT, "latency.json"), encoding="utf-8"))
    return {r["model"]: r for r in lat["rows"]}


def save(fig, name):
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"))
    plt.close(fig)
    print(f"saved {name}")


pe = load_pe()
lat = load_latency()
base_hist = load_history("history_baseline_seed*.json")
dense_acc = statistics.mean(max(h["val_acc"]) for h in base_hist.values())
sc_hist = load_history("history_*_scratch_seed*.json")

# ---- Fig 1: RQ1 accuracy vs ratio ----
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for method, color in (("unstructured", BLUE), ("structured", ORANGE)):
    post = [pe[(method, r)]["post"][0] for r in RATIOS]
    ft = [pe[(method, r)]["ft"][0] for r in RATIOS]
    ax.plot(RATIO_LABELS, post, color=color, linestyle="--", marker="o",
            markersize=5, linewidth=1.6, label=f"{method} (post-prune)")
    ax.plot(RATIO_LABELS, ft, color=color, linestyle="-", marker="s",
            markersize=5, linewidth=1.6, label=f"{method} (fine-tuned)")
ax.axhline(dense_acc, color=MUTED, linestyle=":", linewidth=1.2)
ax.text(0.02, dense_acc + 0.003, f"dense {dense_acc:.3f}", color=MUTED, fontsize=8)
ax.set_xlabel("pruning ratio")
ax.set_ylabel("validation accuracy")
ax.set_ylim(0.0, 0.95)
ax.legend(fontsize=7, frameon=False, loc="lower left")
save(fig, "fig1_rq1_accuracy_vs_ratio")

# ---- Fig 2: RQ2 accuracy vs latency trade-off (fair comparison: fine-tuned) ----
fig, ax = plt.subplots(figsize=(4.6, 3.2))
# dense reference point
ax.scatter([lat["dense"]["median_ms"]], [dense_acc], color=INK, marker="*",
           s=90, zorder=5, label="dense")
for method, color in (("unstructured", BLUE), ("structured", ORANGE)):
    xs, ys = [], []
    for ratio in RATIOS:
        key = f"{method}_p{int(ratio*100)}"
        acc = pe[(method, ratio)]["ft"][0]
        xs.append(lat[key]["median_ms"])
        ys.append(acc)
    ax.plot(xs, ys, color=color, marker="o", markersize=5, linewidth=1.6,
            label=method)
ax.set_xlabel("batch-1 latency (ms, 32 threads)")
ax.set_ylabel("validation accuracy")
ax.invert_xaxis()  # faster on the left, so "better" is up-right
ax.legend(fontsize=7, frameon=False, loc="lower left")
save(fig, "fig2_rq2_accuracy_latency")

# ---- Fig 3: RQ3 nominal MAC reduction vs speedup ----
fig, ax = plt.subplots(figsize=(4.6, 3.2))
_pe = json.load(open(os.path.join(OUT, "prune_eval.json"), encoding="utf-8"))
dense_macs = [r for r in _pe if r["method"] == "dense"][0]["dense_macs"]
for method, color in (("unstructured", BLUE), ("structured", ORANGE)):
    nom_drops, sp = [], []
    for ratio in RATIOS:
        key = f"{method}_p{int(ratio*100)}"
        # nominal MAC reduction
        e = [r for r in _pe if r["method"] == method and abs(r["ratio"] - ratio) < 1e-6][0]
        nom_drops.append(1 - e["nominal_macs"] / dense_macs)
        sp.append(lat[key]["speedup"])
    ax.plot([d*100 for d in nom_drops], sp, color=color, marker="o",
            markersize=5, linewidth=1.6, label=method)
ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
ax.set_xlabel("nominal MAC reduction (%)")
ax.set_ylabel("measured speedup (×)")
ax.legend(fontsize=7, frameon=False, loc="upper left")
save(fig, "fig3_rq3_speedup")

# ---- Fig 4: RQ4 scratch vs fine-tune ----
fig, ax = plt.subplots(figsize=(4.6, 3.2))
x = range(len(RATIOS))
ft = [best_mean_std(load_history("history_*_finetune_seed*.json"), "structured", r, "finetune")[0]
      for r in RATIOS]
sc = [best_mean_std(sc_hist, "structured", r, "scratch")[0] for r in RATIOS]
w = 0.38
ax.bar([i - w/2 for i in x], ft, w, color=ORANGE, label="fine-tune (inherited)")
ax.bar([i + w/2 for i in x], sc, w, color=AQUA, label="scratch (random init)")
ax.axhline(dense_acc, color=MUTED, linestyle=":", linewidth=1.2)
ax.set_xticks(list(x))
ax.set_xticklabels(RATIO_LABELS)
ax.set_xlabel("structured pruning ratio")
ax.set_ylabel("validation accuracy")
ax.set_ylim(0.0, 0.95)
ax.legend(fontsize=7, frameon=False)
save(fig, "fig4_rq4_scratch_vs_ft")

# ---- Fig S1: speedup vs batch size (RQ3 supplementary) ----
lb = json.load(open(os.path.join(OUT, "latency_batchsize.json"), encoding="utf-8"))
batches = [1, 8, 32, 128]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for key, color, label in (
        ("structured_p20", "#6da7ec", "structured p20"),
        ("structured_p40", "#5598e7", "structured p40"),
        ("structured_p60", ORANGE, "structured p60"),
        ("structured_p80", AQUA, "structured p80")):
    spd = []
    for b in batches:
        bkey = str(b)
        dense = lb["rows"][bkey]["dense"]
        spd.append(dense / lb["rows"][bkey][key])
    ax.plot(batches, spd, color=color, marker="o", markersize=4,
            linewidth=1.6, label=label)
ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
ax.set_xlabel("batch size")
ax.set_ylabel("measured speedup (×)")
ax.set_xscale("log")
ax.set_xticks(batches)
ax.set_xticklabels([str(b) for b in batches])
ax.legend(fontsize=7, frameon=False, title="structured", title_fontsize=7)
save(fig, "figS1_speedup_vs_batchsize")

print("\nAll figures written to", FIGDIR)
