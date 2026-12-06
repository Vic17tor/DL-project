#!/usr/bin/env python3
"""Rebuild the eight pruning figures from the supplied CPU/GPU JSON results.

This script only reads existing evaluation and timing outputs. It does not
retrain models or rerun benchmarks.

Usage:
  python make_figures.py [--data figures_data] [--out figures]

Dependencies: numpy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator

RATIOS = (20, 40, 60, 80)
RATIO_SWEEP = (10, 20, 30, 40, 50, 55, 60, 70, 80, 90)
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
COLLAPSE = 0.15

CPU = "#2166a5"
GPU = "#bb4046"
ONE = "#218269"
COLORS = {"CPU": CPU, "GPU": GPU}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.2,
    "axes.labelsize": 7.8,
    "axes.titlesize": 8.2,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 5.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "lines.linewidth": 1.1,
    "savefig.facecolor": "white",
})


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_branch(data_dir: Path, platform: str):
    """Read test accuracy and measured timing rows for one platform."""
    prefix = "cpu" if platform == "CPU" else "gpu"
    device = "cpu" if platform == "CPU" else "cuda"

    grouped = defaultdict(dict)
    for row in load_json(data_dir / f"{prefix}_test.json")["rows"]:
        tag, seed = row["tag"], int(row["seed"])
        if seed in grouped[tag]:
            raise ValueError(f"Duplicate test result: {platform}/{tag}/{seed}")
        value = float(row["test_acc"])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid test accuracy: {platform}/{row}")
        grouped[tag][seed] = value

    def timing(filename: str, expected_threads: int):
        data = load_json(data_dir / filename)
        if data["device"] != device or int(data["threads"]) != expected_threads:
            raise ValueError(
                f"Unexpected timing environment in {filename}: "
                f"device={data['device']}, threads={data['threads']}"
            )
        result, row_lookup = {}, {}
        for row in data["rows"]:
            key = (row["model"], int(row["batch"]))
            if key in result:
                raise ValueError(f"Duplicate latency cell: {platform}/{key}")
            rounds = np.asarray(row["round_ms"], dtype=float)
            expected_rounds = 5 if key[1] == 1 else 3
            if (len(rounds) != expected_rounds or
                    not np.all(np.isfinite(rounds)) or np.any(rounds <= 0)):
                raise ValueError(f"Invalid timing rounds: {platform}/{key}")
            median = float(np.median(rounds))
            if not np.isclose(median, float(row["median_ms"]), rtol=1e-9, atol=1e-10):
                raise ValueError(f"Latency median mismatch: {platform}/{key}")
            result[key] = median
            row_lookup[key] = row
        for (model, batch), value in result.items():
            dense = result[("dense", batch)]
            recorded = float(row_lookup[(model, batch)]["speedup"])
            if not np.isclose(dense / value, recorded, rtol=1e-8, atol=1e-10):
                raise ValueError(f"Speedup mismatch: {platform}/{model}/{batch}")
        return result, row_lookup

    if platform == "CPU":
        main, main_rows = timing("cpu_lat32.json", 32)
        single, _ = timing("cpu_lat1.json", 1)
    else:
        main, main_rows = timing("gpu_lat.json", 8)
        single = None

    return grouped, main, single, main_rows


def acc(grouped, tag: str, n: int):
    if tag not in grouped:
        raise KeyError(f"Missing result tag: {tag}")
    vals = grouped[tag]
    expected = set(range(n))
    if set(vals) != expected:
        raise ValueError(f"{tag}: expected seeds {sorted(expected)}, got {sorted(vals)}")
    return np.asarray([vals[i] for i in range(n)], dtype=float)


def default_acc(grouped, method: str, ratio: int):
    n = 8 if ((method == "structured" and ratio in (60, 80)) or
              (method == "unstructured" and ratio == 80)) else 3
    return acc(grouped, f"{method}_p{ratio}_finetune", n)


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    preview_dir = out.parent / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, format="pdf")
    fig.savefig(preview_dir / name.replace(".pdf", ".png"), format="png", dpi=320)
    plt.close(fig)


def grid(ax):
    ax.grid(True, alpha=0.17, linewidth=0.48)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.3, pad=2)


def figure_accuracy(groups, out: Path):
    """Median test accuracy and observed seed min--max ranges."""
    fig, ax = plt.subplots(figsize=(3.15, 1.95))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.34, top=0.96)
    shifts = {
        ("CPU", "structured"): -2.1,
        ("GPU", "structured"): -0.7,
        ("CPU", "unstructured"): 0.7,
        ("GPU", "unstructured"): 2.1,
    }
    for platform, grouped in groups.items():
        for method in ("structured", "unstructured"):
            values = [default_acc(grouped, method, ratio) for ratio in RATIOS]
            medians = np.asarray([np.median(v) for v in values])
            lower = medians - np.asarray([np.min(v) for v in values])
            upper = np.asarray([np.max(v) for v in values]) - medians
            x = np.asarray(RATIOS, dtype=float) + shifts[(platform, method)]
            ax.errorbar(
                x, medians, yerr=np.vstack([lower, upper]),
                fmt="o" if method == "structured" else "^",
                linestyle="-" if method == "structured" else "--",
                color=COLORS[platform], markersize=3.0,
                capsize=1.8, elinewidth=0.72, linewidth=0.95,
                markeredgewidth=0.4, zorder=3,
            )

    handles = [
        Line2D([], [], color=CPU, linestyle="-", marker="o", markersize=3.0,
               linewidth=0.95, label="CPU · structured"),
        Line2D([], [], color=CPU, linestyle="--", marker="^", markersize=3.0,
               linewidth=0.95, label="CPU · unstructured"),
        Line2D([], [], color=GPU, linestyle="-", marker="o", markersize=3.0,
               linewidth=0.95, label="GPU · structured"),
        Line2D([], [], color=GPU, linestyle="--", marker="^", markersize=3.0,
               linewidth=0.95, label="GPU · unstructured"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, frameon=False, handlelength=1.35, columnspacing=1.1,
               labelspacing=0.28, fontsize=5.7)

    dense_values = np.concatenate([
        acc(groups["CPU"], "baseline", 8), acc(groups["GPU"], "baseline", 8)
    ])
    dense = float(np.median(dense_values))
    ax.axhline(COLLAPSE, color=".48", linestyle="-.", linewidth=0.72, zorder=0)
    ax.axhline(dense, color=".52", linestyle=":", linewidth=0.72, zorder=0)
    ax.text(85, dense + 0.012, "Dense median", ha="right", va="bottom",
            fontsize=5.2, color=".38")
    ax.text(85, COLLAPSE + 0.012, "Collapse threshold", ha="right", va="bottom",
            fontsize=5.2, color=".38")
    ax.set(
        xlabel="Pruning ratio (%)", ylabel="Test accuracy",
        xticks=RATIOS, xlim=(14, 86), ylim=(0, 1.02),
        yticks=[0, 0.25, 0.5, 0.75, 1.0],
    )
    ax.xaxis.labelpad = 2
    grid(ax)
    save(fig, out, "fig1_accuracy.pdf")


def figure_ratio_speedup(timings, out: Path):
    """Batch-1 speedup vs pruning ratio for structured pruning, three regimes."""
    fig, ax = plt.subplots(figsize=(3.15, 1.9))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.27, top=0.96)
    settings = [("CPU 32t", CPU, timings[0]), ("CPU 1t", ONE, timings[1]),
                ("GPU", GPU, timings[2])]
    for label, color, timing in settings:
        dense = timing[("dense", 1)]
        speeds = [dense / timing[(f"structured_p{r}", 1)] for r in RATIO_SWEEP]
        ax.plot(RATIO_SWEEP, speeds, color=color, marker="o", markersize=2.5,
                linewidth=1.05, label=label, zorder=3)
    ax.set_yscale("log")
    ax.axhline(1, color=".55", linewidth=0.55, zorder=0)
    ax.set(xlabel="Pruning ratio (%)", ylabel="Speedup (×)",
           xlim=(8, 92), ylim=(0.3, 25),
           xticks=[10, 20, 30, 40, 50, 60, 70, 80, 90],
           yticks=[0.5, 1, 2, 5, 10, 20])
    ax.tick_params(axis="x", labelsize=6.3)
    cpu32_dense = timings[0][("dense", 1)]
    p90 = cpu32_dense / timings[0][("structured_p90", 1)]
    if p90 < 1:
        ax.annotate(
            f"CPU 32t p90: {p90:.2f}×",
            xy=(90, p90), xycoords="data",
            xytext=(0.60, 0.16), textcoords="axes fraction",
            fontsize=5.6, color=CPU, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                      edgecolor="none", alpha=0.88),
            arrowprops=dict(arrowstyle="->", lw=0.55, color=CPU),
        )
    ax.legend(fontsize=5.6, frameon=False, loc="upper left", ncol=1,
              handlelength=1.3, labelspacing=0.22)
    grid(ax)
    save(fig, out, "fig1_ratio_speedup.pdf")


def figure_speedup(timings, out: Path):
    """Measured batch-size speedup for S60/S80/U80 in three execution settings."""
    fig, ax = plt.subplots(figsize=(3.15, 2.0))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.34, top=0.96)
    settings = [("CPU 32t", CPU, timings[0]), ("CPU 1t", ONE, timings[1]),
                ("GPU", GPU, timings[2])]
    specs = [("structured_p60", "--", "o", "S60"),
             ("structured_p80", "-", "s", "S80"),
             ("unstructured_p80", ":", "^", "U80")]
    for _, color, timing in settings:
        for model, linestyle, marker, _ in specs:
            values = [timing[("dense", b)] / timing[(model, b)] for b in BATCHES]
            ax.plot(BATCHES, values, color=color, linestyle=linestyle,
                    marker=marker, markersize=2.45, linewidth=1.0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(BATCHES))
    ax.xaxis.set_major_formatter(FixedFormatter([str(b) for b in BATCHES]))
    ax.set(xlabel="Batch size", ylabel="Speedup vs dense (×)",
           ylim=(0.5, 20), yticks=[0.5, 1, 2, 5, 10, 20])
    ax.xaxis.labelpad = 1
    ax.axhline(1, color=".55", linewidth=0.55, zorder=0)

    handles = [Line2D([], [], color=color, linewidth=1.8, label=label)
               for label, color, _ in settings]
    handles += [Line2D([], [], color=".25", linestyle=ls, marker=marker,
                       markersize=3, linewidth=1.0, label=label)
                for _, ls, marker, label in specs]
    order = [0, 3, 1, 4, 2, 5]
    fig.legend(handles=[handles[i] for i in order], loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False,
               handlelength=1.3, columnspacing=0.9, labelspacing=0.28,
               fontsize=5.5)
    grid(ax)
    save(fig, out, "fig2_speedup.pdf")


def figure_paired_lr(groups, out: Path):
    """Paired default-LR vs low-LR p60 accuracy on four shared seeds/platform."""
    fig, ax = plt.subplots(figsize=(3.15, 1.95))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.33, top=0.82)
    styles = {"CPU": ("-", "o", -0.055), "GPU": ("--", "^", 0.055)}
    total_pairs = improved_pairs = 0
    for platform, grouped in groups.items():
        color = COLORS[platform]
        ls, marker, platform_offset = styles[platform]
        default = acc(grouped, "structured_p60_finetune", 8)
        low = acc(grouped, "structured_p60_ft_lr001", 8)
        for seed in range(8):
            jitter = (seed - 3.5) * 0.008
            x0, x1 = platform_offset + jitter, 1 + platform_offset + jitter
            ax.plot([x0, x1], [default[seed], low[seed]], color=color,
                    linestyle=ls, marker=marker, markersize=3.0,
                    linewidth=0.9, alpha=0.68, zorder=3)
            total_pairs += 1
            improved_pairs += int(low[seed] > default[seed])
    ax.axhline(COLLAPSE, color=".5", linestyle="-.", linewidth=0.7, zorder=0)
    ax.set(xticks=[0, 1], xticklabels=["0.01", "0.001"],
           xlim=(-0.22, 1.22), ylim=(0, 1.02),
           yticks=[0, 0.25, 0.5, 0.75, 1.0],
           xlabel="Fine-tuning learning rate", ylabel="Test accuracy")
    ax.set_title(
        f"Structured p60 · 20 epochs · {improved_pairs}/{total_pairs} matched pairs improve",
        fontsize=6.2, pad=4, color=".28"
    )
    handles = [
        Line2D([], [], color=CPU, linestyle="-", marker="o", markersize=3.2,
               lw=0.95, label="CPU (8 matched seeds)"),
        Line2D([], [], color=GPU, linestyle="--", marker="^", markersize=3.2,
               lw=0.95, label="GPU (8 matched seeds)"),
    ]
    fig.legend(handles=handles, fontsize=5.6, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
               handlelength=1.35, columnspacing=1.0)
    grid(ax)
    save(fig, out, "fig2_paired_lr.pdf")


def figure_lr(groups, out: Path):
    """Per-run p60 fine-tuning accuracy with platform-specific scratch references."""
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.15), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.31, top=0.82, wspace=0.13)
    tags = [
        ("structured_p60_ft_lr001", 8),
        ("structured_p60_finetune", 8),
        ("structured_p60_ft20_lr1", 3),
    ]
    scratch_tags = [("structured_p60_scratch20", 3), ("structured_p60_scratch", 3)]
    for ax, platform in zip(axes, ("CPU", "GPU")):
        grouped = groups[platform]
        color = COLORS[platform]
        marker = "o" if platform == "CPU" else "^"
        for x_position, (tag, n) in enumerate(tags):
            values = acc(grouped, tag, n)
            jitter = np.linspace(-0.105, 0.105, n)
            ax.scatter(x_position + jitter, values, color=color, marker=marker,
                       s=15, alpha=0.86, linewidths=0.35,
                       edgecolors="white", zorder=3)
        scratch20 = float(np.median(acc(grouped, scratch_tags[0][0], scratch_tags[0][1])))
        scratch100 = float(np.median(acc(grouped, scratch_tags[1][0], scratch_tags[1][1])))
        ax.axhline(scratch20, color=".48", linestyle="--", linewidth=0.85, zorder=1)
        ax.axhline(scratch100, color=".25", linestyle=":", linewidth=0.9, zorder=1)
        ax.axhline(COLLAPSE, color=".52", linestyle="-.", linewidth=0.7, zorder=0)
        ax.set(xlim=(-0.35, 2.35), ylim=(0, 1.02),
               xticks=[0, 1, 2],
               xticklabels=["0.001\n(n=8)", "0.01\n(n=8)", "0.1\n(n=3)"],
               xlabel="Fine-tuning learning rate")
        ax.set_title(platform, fontsize=8, pad=3)
        ax.tick_params(axis="x", labelsize=6.5)
        grid(ax)
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    handles = [
        Line2D([], [], color=".25", marker="o", linestyle="", markersize=3.1,
               label="Fine-tuning runs"),
        Line2D([], [], color=".48", linestyle="--", linewidth=0.9,
               label="Scratch 20 ep median"),
        Line2D([], [], color=".25", linestyle=":", linewidth=0.9,
               label="Scratch 100 ep median"),
        Line2D([], [], color=".52", linestyle="-.", linewidth=0.8,
               label="Collapse threshold (0.15)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4, frameon=False, handlelength=1.2, columnspacing=1.1,
               fontsize=5.8)
    save(fig, out, "fig3_lr.pdf")


def figure_collapse(groups, out: Path):
    """Per-seed default p60 fine-tuning accuracy on CPU and GPU."""
    fig, ax = plt.subplots(figsize=(3.15, 1.9))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.28, top=0.82)
    x = np.arange(8)
    for platform, grouped in groups.items():
        values = acc(grouped, "structured_p60_finetune", 8)
        ax.bar(x + (-0.19 if platform == "CPU" else 0.19), values,
               width=0.36, color=COLORS[platform], label=platform, zorder=3)
    ax.axhline(COLLAPSE, color=".32", linestyle="--", linewidth=0.8,
               label="Collapse threshold (0.15)", zorder=2)
    ax.set(xlabel="Matched parent/recovery seed", ylabel="Test accuracy",
           xticks=x, ylim=(0, 1.02), yticks=[0, 0.25, 0.5, 0.75, 1.0])
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 0.99),
               frameon=False, ncol=3, handlelength=1.3,
               columnspacing=0.8, fontsize=6.0, borderaxespad=0)
    grid(ax)
    save(fig, out, "fig4_collapse.pdf")


def pareto_front(points):
    """Exact median-point Pareto dominance: higher accuracy, lower latency."""
    return sorted(
        [p for p in points if not any(
            q[0] >= p[0] and q[1] <= p[1] and
            (q[0] > p[0] or q[1] < p[1]) for q in points
        )],
        key=lambda p: p[0],
    )


def figure_pareto(groups, timings, gpu_timing_rows, out: Path):
    """Batch-1 median-point frontiers; the two panels have independent y scales."""
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.25), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.27, top=0.86, wspace=0.38)
    point_colors = {"Dense": ".28", "S": CPU, "U": GPU, "S60*": ONE}
    all_points = {}
    gpu_dense_u60_delta = None

    for ax, (platform, grouped), timing in zip(axes, groups.items(), timings):
        points = [(
            float(np.median(acc(grouped, "baseline", 8))),
            timing[("dense", 1)], "Dense"
        )]
        for method in ("structured", "unstructured"):
            for ratio in RATIOS:
                points.append((
                    float(np.median(default_acc(grouped, method, ratio))),
                    timing[(f"{method}_p{ratio}", 1)],
                    f"{method[0].upper()}{ratio}",
                ))
        points.append((
            float(np.median(acc(grouped, "structured_p60_ft_lr001", 8))),
            timing[("structured_p60", 1)], "S60*",
        ))
        all_points[platform] = points
        frontier = pareto_front(points)
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier],
                linestyle="--", linewidth=1.05, color=ONE, zorder=2)

        for x_value, y_value, label in points:
            key = label if label in ("Dense", "S60*") else label[0]
            marker = {"Dense": "s", "S": "o", "U": "^", "S60*": "*"}[key]
            size = 39 if key == "S60*" else 18 if key == "Dense" else 13
            ax.scatter(x_value, y_value, marker=marker, s=size,
                       facecolors="none" if key == "Dense" else point_colors[key],
                       edgecolors=point_colors[key], linewidths=0.8,
                       zorder=4 if key == "Dense" else 3)

        # Label only the points that remain legible at publication size.
        # The low-LR p60 star is identified by the legend; U20--U60 remain
        # visible as a cluster without an overlapping callout.
        if platform == "CPU":
            offsets = {
                "Dense": (7, 12), "S20": (4, 5), "S40": (4, -9),
                "S60": (4, 4), "S80": (4, 3), "U80": (4, 4),
            }
        else:
            offsets = {
                "Dense": (7, 12), "S20": (6, -10), "S40": (4, 5),
                "S60": (-3, 10), "S80": (4, 4), "U80": (4, 5),
            }

        for x_value, y_value, label in points:
            if label not in offsets:
                continue
            display = "S60 (n=8)" if label == "S60" else label
            ax.annotate(display, (x_value, y_value), xytext=offsets[label],
                        textcoords="offset points", fontsize=5.8,
                        color=".18", zorder=5)

        ax.set(title=f"{platform} · batch 1", xlabel="Median test accuracy",
               xlim=(0.58, 0.95), xticks=[0.6, 0.7, 0.8, 0.9])
        if platform == "CPU":
            ax.set(ylim=(0.27, 0.88), yticks=[0.3, 0.5, 0.7, 0.8])
        else:
            ax.set(ylim=(0.355, 0.442), yticks=[0.36, 0.38, 0.40, 0.42])
            dense_latency = timing[("dense", 1)]
            u60_latency = timing[("unstructured_p60", 1)]
            gpu_dense_u60_delta = abs(dense_latency - u60_latency)
        ax.axvline(0.85, color=".55", linestyle=":", linewidth=0.7, zorder=0)
        grid(ax)

    axes[0].set_ylabel("Median latency (ms)")
    handles = [
        Line2D([], [], marker="s", linestyle="", color=".28",
               markerfacecolor="none", markersize=4.5, label="Dense"),
        Line2D([], [], marker="o", linestyle="", color=CPU,
               markersize=4.5, label="Structured"),
        Line2D([], [], marker="^", linestyle="", color=GPU,
               markersize=4.5, label="Unstructured"),
        Line2D([], [], marker="*", linestyle="", color=ONE,
               markersize=6.5, label="Low-LR p60 (n=8)"),
        Line2D([], [], color=ONE, linestyle="--", linewidth=1.05,
               label="Median-point frontier"),
        Line2D([], [], color=".55", linestyle=":", linewidth=0.8,
               label="0.85 accuracy floor"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=6, frameon=False, handlelength=1.25,
               columnspacing=0.75, borderaxespad=0, fontsize=5.5)
    save(fig, out, "fig5_pareto.pdf")

    dense_range = float(np.ptp(gpu_timing_rows[("dense", 1)]["round_ms"]))
    u60_range = float(np.ptp(gpu_timing_rows[("unstructured_p60", 1)]["round_ms"]))
    return gpu_dense_u60_delta, dense_range, u60_range, all_points


def parpath_matrix(grouped):
    """Return 8x8 test-accuracy matrix and diagonal-default mask."""
    matrix = np.full((8, 8), np.nan, dtype=float)
    default_mask = np.zeros((8, 8), dtype=bool)
    diagonal = acc(grouped, "structured_p60_finetune", 8)
    for parent in range(8):
        for recovery in range(3):
            if parent == recovery:
                matrix[parent, recovery] = diagonal[parent]
                default_mask[parent, recovery] = True
            else:
                tag = f"structured_p60_ft_par{parent}_path{recovery}"
                if tag not in grouped or recovery not in grouped[tag]:
                    raise ValueError(f"Missing parent/recovery cell: {tag}, seed {recovery}")
                matrix[parent, recovery] = grouped[tag][recovery]
        if parent >= 3:
            matrix[parent, parent] = diagonal[parent]
            default_mask[parent, parent] = True
    n_evaluated = int(np.isfinite(matrix).sum())
    if n_evaluated != 29:
        raise ValueError(f"Expected 29 unique parent/recovery cells, found {n_evaluated}")
    return matrix, default_mask


def figure_parpath(groups, out: Path):
    """Crossed parent-checkpoint x recovery-data-order test-accuracy heatmaps."""
    fig = plt.figure(figsize=(6.45, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045],
                          left=0.085, right=0.94, bottom=0.22, top=0.84,
                          wspace=0.28)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e5e7eb")
    image = None
    for ax, platform in zip(axes, ("CPU", "GPU")):
        matrix, default_mask = parpath_matrix(groups[platform])
        masked = np.ma.masked_invalid(matrix)
        image = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1,
                          aspect="equal", interpolation="nearest")
        ax.set(title=platform, xlabel="Recovery seed (data order)",
               xticks=np.arange(8), yticks=np.arange(8))
        ax.set_xticklabels([str(i) for i in range(8)])
        ax.set_yticklabels([str(i) for i in range(8)])
        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(length=0, pad=2)
        for parent in range(8):
            for recovery in range(8):
                value = matrix[parent, recovery]
                if not np.isfinite(value):
                    ax.text(recovery, parent, "—", ha="center", va="center",
                            fontsize=6.1, color="#8a8f98")
                    continue
                rgba = cmap(value)
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                text_color = "#111111" if luminance > 0.60 else "white"
                suffix = "*" if default_mask[parent, recovery] else ""
                ax.text(recovery, parent, f"{value:.2f}{suffix}",
                        ha="center", va="center", fontsize=5.7,
                        color=text_color, fontweight="medium")
                if value < COLLAPSE:
                    ax.add_patch(Rectangle((recovery - 0.48, parent - 0.48),
                                           0.96, 0.96, fill=False,
                                           edgecolor="#d62728", linewidth=1.25))
    axes[0].set_ylabel("Parent checkpoint seed")
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Test accuracy", fontsize=6.8, labelpad=4)
    cbar.ax.tick_params(labelsize=6.1, length=2)

    legend_handles = [
        Patch(facecolor="#e5e7eb", edgecolor="#c5c9d0", label="Not evaluated"),
        Patch(facecolor="white", edgecolor="#d62728", linewidth=1.2,
              label="Collapse (<0.15)"),
        Line2D([], [], marker="$* $", linestyle="", color=".2",
               markersize=7, label="Default run"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015),
               ncol=3, frameon=False, fontsize=6.0, handlelength=1.3,
               columnspacing=1.2)
    fig.suptitle("Structured p60 · 20 epochs · LR 0.01", fontsize=8.0, y=0.97)
    save(fig, out, "fig6_parpath.pdf")


def write_captions(path: Path, pareto_stats):
    delta, dense_range, u60_range, _ = pareto_stats
    captions = (
        "% Figure 1a: figures/fig1_accuracy.pdf\n"
        r"\caption{Median test accuracy after fine-tuning across pruning ratios; error bars show observed seed min--max ranges, not confidence intervals. Colour denotes platform and marker/line style denotes pruning type. The horizontal dotted line is the pooled dense-baseline median; the dash-dot line marks the 0.15 collapse threshold. Sample sizes vary by configuration.}" + "\n\n"
        "% Figure 1b: figures/fig1_ratio_speedup.pdf\n"
        r"\caption{Measured batch-size-1 speedup relative to the dense model across structured pruning ratios for CPU (32 threads), CPU (1 thread), and GPU. The y-axis is logarithmic, the horizontal line marks 1$\times$, and the CPU 32-thread p90 slowdown is annotated.}" + "\n\n"
        "% Figure 2a: figures/fig2_speedup.pdf\n"
        r"\caption{Measured speedup relative to the dense model across batch sizes for structured p60 (S60), structured p80 (S80), and unstructured p80 (U80), under CPU (32 threads), CPU (1 thread), and GPU execution. The horizontal line marks 1$\times$. Both axes use logarithmic scales.}" + "\n\n"
        "% Figure 2b: figures/fig2_paired_lr.pdf\n"
        r"\caption{Paired p60 fine-tuning test accuracy at learning rates 0.01 and 0.001 over 20 epochs. Each line connects the same seed within a platform. Eight matched seeds are available per platform (sixteen platform--seed pairs in total); all sixteen improve at the lower learning rate. The dash-dot line marks the 0.15 collapse threshold.}" + "\n\n"
        "% Figure 3: figures/fig3_lr.pdf\n"
        r"\caption{Individual p60 fine-tuning runs by learning rate, shown separately for CPU and GPU. Fine-tuning uses 20 epochs (n=8 at LR 0.001, n=8 at LR 0.01, and n=3 at LR 0.1). Dashed and dotted horizontal lines show platform-specific scratch-training medians for 20 and 100 epochs, respectively (three seeds each): CPU 0.8479/0.8804 and GPU 0.8501/0.8825. The dash-dot line marks the 0.15 collapse threshold.}" + "\n\n"
        "% Figure 4: figures/fig4_collapse.pdf\n"
        r"\caption{Per-seed default structured p60 fine-tuning test accuracy (eight matched parent/recovery seeds per platform); the dashed line marks the 0.15 collapse threshold. Parent and recovery seeds are identical on this diagonal experiment.}" + "\n\n"
        "% Figure 5: figures/fig5_pareto.pdf\n"
        r"\caption{Batch-1 median-point accuracy--latency plots for dense, structured and unstructured pruning, and low-learning-rate structured p60. The low-LR p60 accuracy uses eight seeds, the same as default p60; the low-LR point uses default p60 latency as a same-shape proxy. Panels have independent latency scales. The vertical dotted line marks an illustrative 0.85 accuracy floor. Frontiers are descriptive median-point frontiers, not statistical dominance tests. The GPU Dense--U60 median-latency difference is "
        + f"{delta:.7f}"
        + r" ms, compared with observed five-round ranges of "
        + f"{dense_range:.5f}/{u60_range:.5f}"
        + r" ms (Dense/U60); their ordering is not practically meaningful.}" + "\n\n"
        "% Figure 6: figures/fig6_parpath.pdf\n"
        r"\caption{Structured p60 parent-checkpoint by recovery-data-order test accuracy. Each panel contains 29 evaluated combinations: the 8$\times$3 crossed design for recovery seeds 0--2 plus the remaining default diagonal runs (overlapping diagonal cells are counted once). Asterisks mark default runs with identical parent and recovery seeds; red outlines mark accuracy below 0.15; grey cells were not evaluated.}" + "\n"
    )
    path.write_text(captions, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("figures_data"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cpu, cpu32, cpu1, _ = load_branch(args.data, "CPU")
    gpu, gpu8, _, gpu_rows = load_branch(args.data, "GPU")
    groups = {"CPU": cpu, "GPU": gpu}

    figure_accuracy(groups, args.out)
    figure_ratio_speedup((cpu32, cpu1, gpu8), args.out)
    figure_speedup((cpu32, cpu1, gpu8), args.out)
    figure_paired_lr(groups, args.out)
    figure_lr(groups, args.out)
    figure_collapse(groups, args.out)
    pareto_stats = figure_pareto(groups, (cpu32, gpu8), gpu_rows, args.out)
    figure_parpath(groups, args.out)
    write_captions(args.out.parent / "figure_captions.tex", pareto_stats)

    print(f"Created 8 figures in {args.out}")
    print(f"GPU Dense--U60 median latency difference: {pareto_stats[0]:.9f} ms")
    print("Paired LR comparisons: eight matched seeds per platform; all sixteen platform-seed pairs improve.")
    print("Parent x recovery heatmaps: 29 unique evaluated cells per platform.")


if __name__ == "__main__":
    main()
