"""Appendix figure: p60 parent x recovery-seed test accuracy heatmap (CPU, GPU).

8x8 grid: rows are parent checkpoint seeds 0-7, columns are recovery seeds 0-7.
Columns 0-2 are the three crossing seeds run for every parent; the cell at
seed == parent is the default fine-tuning run (marked with an asterisk).
Collapse cells (<0.15) get a red border; grey cells are unevaluated
combinations. Colormap is viridis; text colour follows cell luminance.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "figures_data")
OUT = os.path.join(BASE, "figures", "fig6_parpath.pdf")
PREVIEW = os.path.join(BASE, "previews", "fig6_parpath.png")

COLLAPSE = 0.15


def load(pf):
    with open(os.path.join(DATA, f"{pf}_test.json"), encoding="utf-8") as f:
        return json.load(f)["rows"]


def grid(rows):
    g = {}
    for r in rows:
        tag = r["tag"]
        if tag == "structured_p60_finetune" or ("_ft_par" in tag and "_path" in tag):
            g[(int(r["parent"]), int(r["seed"]))] = float(r["test_acc"])
    return g


def text_color(cmap, norm, v):
    r, g, b, _ = cmap(norm(v))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.5 else "black"


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e0e0e0")   # light grey for unevaluated cells
    norm = Normalize(vmin=0, vmax=1)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True,
                             constrained_layout=True)
    im = None
    for ax, pf in zip(axes, ("cpu", "gpu")):
        g = grid(load(pf))
        M = np.full((8, 8), np.nan)
        for (p, s), v in g.items():
            M[p, s] = v
        masked = np.ma.masked_invalid(M)
        im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="equal")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xlabel("Recovery seed")
        ax.set_title(pf.upper())
        for p in range(8):
            for s in range(8):
                v = M[p, s]
                if np.isnan(v):
                    continue
                label = f"{v:.2f}" + ("*" if p == s else "")
                ax.text(s, p, label, ha="center", va="center", fontsize=6.0,
                        color=text_color(cmap, norm, v))
                if v < COLLAPSE:
                    ax.add_patch(plt.Rectangle((s - 0.5, p - 0.5), 1, 1,
                                               fill=False, edgecolor="red", lw=1.5))
    axes[0].set_ylabel("Parent checkpoint seed")
    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="Test accuracy")
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PREVIEW, format="png", dpi=350, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
