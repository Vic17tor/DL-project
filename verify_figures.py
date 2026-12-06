"""Programmatic sanity checks for the generated figures (no eyeballs).

For every figure it regenerates, checks:
  1. axes (incl. colorbar) stay inside the canvas
  2. the colorbar axes does not overlap any data axes (area-based)
  3. text annotations do not run off their axes (clipping)
  4. text annotation bounding boxes do not pairwise collide
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_figures as mf

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "figures_data")
OUT = os.path.join(BASE, "figures")

_results = []


def _overlap_area(b0, b1):
    x0, x1 = max(b0.x0, b1.x0), min(b0.x1, b1.x1)
    y0, y1 = max(b0.y0, b1.y0), min(b0.y1, b1.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def intercept(fig, out, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = []

    axes = fig.axes
    # 1. axes inside canvas
    for ax in axes:
        bb = ax.get_position()
        if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > 1.005 or bb.y1 > 1.005:
            problems.append(f"axes outside canvas: x0={bb.x0:.3f} y0={bb.y0:.3f} "
                            f"x1={bb.x1:.3f} y1={bb.y1:.3f}")

    # 2. colorbar vs data axes overlap
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            a = _overlap_area(axes[i].get_position(), axes[j].get_position())
            ai = axes[i].get_position()
            aj = axes[j].get_position()
            amin = min(ai.width * ai.height, aj.width * aj.height)
            if amin > 0 and a / amin > 0.02:
                problems.append(f"axes overlap {a / amin:.1%}: ax{i} vs ax{j}")

    # 3. text clipping (text bbox runs off its axes bbox)
    for ax in axes:
        axbox = ax.get_window_extent(renderer)
        for t in ax.texts:
            if not t.get_text():
                continue
            tb = t.get_window_extent(renderer)
            if tb.x1 < axbox.x0 - 1 or tb.x0 > axbox.x1 + 1 or \
               tb.y1 < axbox.y0 - 1 or tb.y0 > axbox.y1 + 1:
                problems.append(f"text fully outside axes: '{t.get_text()}'")

    # 4. text collision within an axes
    for ax in axes:
        texts = [t for t in ax.texts if t.get_text()]
        boxes = [(t, t.get_window_extent(renderer)) for t in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    problems.append(f"text collide: '{boxes[i][0].get_text()}' "
                                    f"vs '{boxes[j][0].get_text()}'")

    _results.append((name, problems))

    fig.savefig(out / name, format="pdf", bbox_inches=None)
    fig.savefig(out.parent / "previews" / name.replace(".pdf", ".png"),
                format="png", dpi=350, bbox_inches=None)
    plt.close(fig)


mf.save = intercept

cpu, cpu32, cpu1, _ = mf.load_branch(Path(DATA), "CPU")
gpu, gpu8, _, gpu_rows = mf.load_branch(Path(DATA), "GPU")
groups = {"CPU": cpu, "GPU": gpu}

mf.figure_ratio_speedup((cpu32, cpu1, gpu8), Path(OUT))
mf.figure_accuracy(groups, Path(OUT))
mf.figure_speedup((cpu32, cpu1, gpu8), Path(OUT))
mf.figure_paired_lr(groups, Path(OUT))
mf.figure_lr(groups, Path(OUT))
mf.figure_collapse(groups, Path(OUT))
mf.figure_pareto(groups, (cpu32, gpu8), gpu_rows, Path(OUT))
mf.figure_parpath(groups, Path(OUT))

print("=" * 60)
for name, problems in _results:
    if problems:
        print(f"[PROBLEMS] {name}")
        for p in problems:
            print(f"   - {p}")
    else:
        print(f"[OK] {name}")
print("=" * 60)
