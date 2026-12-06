"""Figure 5: batch-1 accuracy-latency Pareto frontier (median-only), CPU vs GPU.

Reads test accuracy and batch-1 latency from the local figures_data JSON files,
plots median points only (seed/timing ranges are left to Figures 1 and 4), and
draws the median-point Pareto frontier. Low-LR p60 uses the default p60 latency
as a same-architecture proxy (its channel shape is unchanged by fine-tuning).
"""
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "figures_data")

COLORS = {"structured": "#2468a2", "unstructured": "#c44e52",
          "low_lr": "#168477", "dense": ".35"}


def load(path):
    with open(os.path.join(DATA, path), encoding="utf-8") as f:
        return json.load(f)


def median_acc(rows, tag):
    vals = [r["test_acc"] for r in rows if r["tag"] == tag]
    if not vals:
        raise KeyError(tag)
    return statistics.median(vals)


def batch1_lat(rows, model):
    m = [r for r in rows if r["model"] == model and int(r["batch"]) == 1]
    if len(m) != 1:
        raise ValueError(f"{model}: {len(m)} batch-1 rows")
    return m[0]["median_ms"]


def pareto(points):
    """Nondominated median points: higher accuracy, lower latency is better."""
    frontier = []
    for x, y in points:
        if not any((xx >= x and yy <= y and (xx > x or yy < y))
                   for xx, yy in points):
            frontier.append((x, y))
    return sorted(set(frontier), key=lambda p: p[0])


def plot_panel(ax, test_rows, lat_rows, platform):
    pts = []  # (x, y, label, kind)

    pts.append((median_acc(test_rows, "baseline"),
                batch1_lat(lat_rows, "dense"), "Dense", "dense"))
    for r in (20, 40, 60, 80):
        pts.append((median_acc(test_rows, f"structured_p{r}_finetune"),
                    batch1_lat(lat_rows, f"structured_p{r}"), f"S{r}", "structured"))
    for r in (20, 40, 60, 80):
        pts.append((median_acc(test_rows, f"unstructured_p{r}_finetune"),
                    batch1_lat(lat_rows, f"unstructured_p{r}"), f"U{r}", "unstructured"))
    pts.append((median_acc(test_rows, "structured_p60_ft_lr001"),
                batch1_lat(lat_rows, "structured_p60"), "S60*", "low_lr"))

    for x, y, label, kind in pts:
        if kind == "dense":
            ax.scatter(x, y, marker="s", color=COLORS["dense"], s=26, zorder=3)
        elif kind == "structured":
            ax.scatter(x, y, marker="o", color=COLORS["structured"], s=26, zorder=3)
        elif kind == "unstructured":
            ax.scatter(x, y, marker="^", color=COLORS["unstructured"], s=26, zorder=3)
        else:
            ax.scatter(x, y, marker="*", color=COLORS["low_lr"], s=70, zorder=4)

    # frontier line over median points
    fr = pareto([(x, y) for x, y, _l, _k in pts])
    ax.plot([p[0] for p in fr], [p[1] for p in fr], "--",
            color=COLORS["low_lr"], lw=0.9, zorder=2)

    # labels: U20/40/60 merged into one, others individual. Dense and the merged
    # U cluster sit at nearly the same point (unstructured = dense latency), so
    # offset them apart.
    by_label = {l: (x, y) for x, y, l, _k in pts}
    special = {"Dense": (-32, 8), "U20-60": (6, -10),
               "S60": (-12, -10), "S60*": (12, 12)}
    u40 = by_label.get("U40")
    if u40 is not None:
        ax.annotate("U20-60", u40, xytext=special["U20-60"],
                    textcoords="offset points", fontsize=7, color=COLORS["unstructured"])
    for l, (x, y) in by_label.items():
        if l in ("U20", "U40", "U60"):
            continue
        off = special.get(l, (3, 4))
        ax.annotate(l, (x, y), xytext=off, textcoords="offset points", fontsize=7)

    ax.set(title=f"{platform} · batch 1", xlabel="Test accuracy (median)",
           ylabel="Latency (ms, median)", xlim=(0.65, 0.95))
    ax.grid(alpha=0.2)


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9,
                         "legend.fontsize": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    cpu_test = load("cpu_test.json")["rows"]
    gpu_test = load("gpu_test.json")["rows"]
    cpu_lat = load("cpu_lat32.json")["rows"]
    gpu_lat = load("gpu_lat.json")["rows"]

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.4), sharex=True)

    plot_panel(axes[0], cpu_test, cpu_lat, "CPU")
    plot_panel(axes[1], gpu_test, gpu_lat, "GPU")

    handles = [
        Line2D([], [], marker="s", ls="", color=COLORS["dense"], label="Dense"),
        Line2D([], [], marker="o", ls="", color=COLORS["structured"], label="Structured"),
        Line2D([], [], marker="^", ls="", color=COLORS["unstructured"], label="Unstructured"),
        Line2D([], [], marker="*", ls="", color=COLORS["low_lr"], label="Low-LR p60"),
        Line2D([], [], ls="--", color=COLORS["low_lr"], label="Median frontier"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out = os.path.join(BASE, "figures", "fig5_pareto.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    print("wrote", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
