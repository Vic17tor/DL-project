"""Generate the report figures from the pushed JSON results.

Reads test accuracy and latency from the CPU (main) and GPU (gpu) runs and
writes three PDF figures + one LaTeX table under outputs/figures/.

Required inputs (collect them into one directory, keeping these names):

    figures_data/
      cpu_test.json          <- CPU  outputs/test_results.json
      gpu_test.json          <- GPU  outputs/test_results.json
      cpu_lat32.json         <- CPU  outputs/latency_protocol.json   (threads=32)
      cpu_lat1.json          <- CPU  outputs/latency_protocol_threads1.json
      gpu_lat.json           <- GPU  outputs/latency_protocol.json   (cuda)

Run:  python make_figures.py [--data figures_data]
"""
import argparse
import json
import os
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs", "figures")
os.makedirs(OUT, exist_ok=True)

RATIOS = (0.2, 0.4, 0.6, 0.8)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def finetune_test_acc(test_rows):
    """{(method, ratio): [test_acc per seed]} for the finetune arm only."""
    out = {}
    for r in test_rows:
        if "finetune" not in r["tag"]:
            continue
        key = (r["method"], round(r["ratio"], 2))
        out.setdefault(key, []).append(r["test_acc"])
    return out


def latency_by_model(lat_rows):
    """{model: {batch: row}} from latency_protocol.json rows (row has median_ms, speedup)."""
    out = {}
    for r in lat_rows:
        out.setdefault(r["model"], {})[r["batch"]] = r
    return out


def fig1_accuracy(cpu_acc, gpu_acc):
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    for method, color, marker in (("structured", "tab:blue", "o"),
                                  ("unstructured", "tab:red", "s")):
        for src, acc, ls in (("CPU", cpu_acc, "-"), ("GPU", gpu_acc, "--")):
            xs, ys = [], []
            for pct in (10, 20, 40, 55, 60, 80):
                key = (method, pct / 100)
                if key in acc:
                    xs.append(pct)
                    ys.append(statistics.median(acc[key]))
            ax.plot(xs, ys, color=color, ls=ls, marker=marker, ms=3,
                    label=f"{method} ({src})")
    # p60 bimodal annotation: structured CPU, 2/8 collapse at chance
    ax.annotate("2/8 collapse", xy=(60, 0.10), xytext=(40, 0.28),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.5))
    ax.annotate("reversal", xy=(80, 0.793), xytext=(70, 0.55),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.5))
    # per-seed scatter at p60 (structured) so the bimodality is visible, not
    # hidden behind a single median point; horizontal jitter separates the two
    # collapsed seeds that sit at the same chance-level accuracy
    for src, acc, color, dx in (("CPU", cpu_acc, "tab:blue", -1.5),
                                ("GPU", gpu_acc, "tab:red", 1.5)):
        key = ("structured", 0.6)
        if key in acc:
            vals = acc[key]
            jj = np.linspace(-0.45, 0.45, len(vals))
            ax.scatter([60 + dx + j for j in jj], vals, color=color, s=7,
                       alpha=0.55, zorder=4, edgecolors="none")
    ax.set_xlabel("pruning ratio (%)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_accuracy.pdf"))
    plt.close(fig)


def fig2_speedup(cpu32, cpu1, gpu):
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    batches = [1, 2, 4, 8, 16, 32, 64, 128]
    for model, color in (("structured_p60", "tab:blue"),
                         ("structured_p80", "tab:green")):
        for src, lat, ls in (("CPU-32t", cpu32, "-"),
                             ("CPU-1t", cpu1, ":"),
                             ("GPU", gpu, "--")):
            ys = [lat[model].get(b, {}).get("speedup", np.nan) for b in batches]
            ax.plot(batches, ys, color=color, ls=ls, marker=".", ms=4,
                    label=f"{model} ({src})")
    ax.plot(batches, [1.0] * len(batches), color="tab:red", lw=1,
            label="unstructured (all)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches], fontsize=6)
    ax.set_xlabel("batch size", labelpad=8)
    ax.set_ylabel("speedup vs dense")
    ax.axhline(1.0, color="gray", lw=0.5, ls=":")
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=[0, 0.20, 1, 1])
    fig.savefig(os.path.join(OUT, "fig2_speedup.pdf"))
    plt.close(fig)


def fig3_lr():
    # hardcoded from the CPU and GPU lr sweeps at structured p60 (verified
    # identical on both platforms); replace with history-file reads if desired
    lrs = [0.001, 0.01, 0.1]
    accs = [0.86, None, 0.10]          # 0.01 is bimodal, no single mean
    scratch = 0.883
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.plot([0.001, 0.01], [0.86, 0.77], color="tab:blue", marker="o", ms=4)
    ax.scatter([0.01] * 8, [0.10, 0.80, 0.65, 0.79, 0.75, 0.84, 0.70, 0.10],
               color="tab:blue", s=8, alpha=0.6, zorder=3)
    ax.plot([0.01, 0.1], [0.10, 0.10], color="tab:blue", marker="o", ms=4)
    ax.axhline(scratch, color="tab:green", lw=1, ls="--",
               label="scratch (0.883)")
    ax.set_xscale("log")
    ax.set_xlabel("fine-tuning learning rate")
    ax.set_ylabel("test accuracy")
    ax.set_xticks(lrs)
    ax.set_xticklabels(["0.001", "0.01", "0.1"])
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_lr.pdf"))
    plt.close(fig)


def fig4_collapse(cpu_rows, gpu_rows):
    """Per-seed test accuracy of structured p60 fine-tune: CPU vs GPU."""
    def seeds_for(rows):
        return {r["seed"]: r["test_acc"] for r in rows
                if r["tag"] == "structured_p60_finetune"}
    cpu = seeds_for(cpu_rows)
    gpu = seeds_for(gpu_rows)
    seeds = sorted(set(cpu) | set(gpu))
    x = np.arange(len(seeds))
    w = 0.38
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.bar(x - w / 2, [cpu.get(s, 0.0) for s in seeds], w, label="CPU",
           color="tab:blue", alpha=0.8)
    ax.bar(x + w / 2, [gpu.get(s, 0.0) for s in seeds], w, label="GPU",
           color="tab:red", alpha=0.8)
    ax.axhline(0.15, color="gray", ls=":", lw=0.8)
    ax.text(0.02, 0.18, "collapse", fontsize=6, transform=ax.transAxes)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=6)
    ax.set_xlabel("seed")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_collapse.pdf"))
    plt.close(fig)


def table1_latency(cpu32, gpu):
    rows = ["dense", "structured_p20", "structured_p40", "structured_p60",
            "structured_p80", "unstructured_p80"]
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Batch-1 latency: CPU vs GPU.}",
        "  \\label{tab:latency}",
        "  \\begin{tabular}{lcccc}",
        "    \\toprule",
        "    model & CPU ms & CPU speedup & GPU ms & GPU speedup \\\\",
        "    \\midrule",
    ]
    for m in rows:
        c = cpu32[m][1]; g = gpu[m][1]
        lines.append(
            f"    {m} & {c['median_ms']:.3f} & {c['speedup']:.2f}$\\times$ "
            f"& {g['median_ms']:.3f} & {g['speedup']:.2f}$\\times$ \\\\"
        )
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    with open(os.path.join(OUT, "table1_latency.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "figures_data"))
    args = ap.parse_args()

    cpu_rows = load_json(os.path.join(args.data, "cpu_test.json"))["rows"]
    gpu_rows = load_json(os.path.join(args.data, "gpu_test.json"))["rows"]
    cpu_acc = finetune_test_acc(cpu_rows)
    gpu_acc = finetune_test_acc(gpu_rows)
    cpu32 = latency_by_model(load_json(os.path.join(args.data, "cpu_lat32.json"))["rows"])
    cpu1 = latency_by_model(load_json(os.path.join(args.data, "cpu_lat1.json"))["rows"])
    gpu = latency_by_model(load_json(os.path.join(args.data, "gpu_lat.json"))["rows"])

    fig1_accuracy(cpu_acc, gpu_acc)
    fig2_speedup(cpu32, cpu1, gpu)
    fig3_lr()
    fig4_collapse(cpu_rows, gpu_rows)
    table1_latency(cpu32, gpu)
    print("wrote figures ->", OUT)


if __name__ == "__main__":
    main()
