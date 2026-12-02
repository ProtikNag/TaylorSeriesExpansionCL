"""Fig. 2 of the paper: HTCL as a path through weight space (conceptual, not data).

    .venv/bin/python figures/htcl_overview.py

The shaded background is a stylised loss over all tasks seen so far: its low-loss valley is where a model is
good for every task. Each group of k = 2 tasks has its own basin off the valley (coloured rings). For every group
the local model leaves the current hierarchical model w_1^(t-1) and is trained on both orders of the pair; the
order that scores best on the group's validation data is kept (amber square), the other is drawn faintly. The
hierarchical model then moves toward the kept local model along the Taylor step, by the step size that scores
best on validation data of all seen tasks (dots: candidates), and so stays in the valley.

Writes report/figures/htcl_overview/htcl_overview.{pdf,png,svg} and copies the PDF to
paper/figures/htcl_overview.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "report"))
from paperfig import AC, TEXTWIDTH, save, style  # noqa: E402

C_HIER, C_LOCAL = AC["blue"], AC["amber"]
GROUP_COLORS = [AC["green"], AC["violet"], AC["teal"]]
LOSS_CMAP = LinearSegmentedColormap.from_list("loss", ["#FFFFFF", "#F1F4F8", "#D5DCE5", "#A9B5C4"])
HEIGHT = 2.35


def bezier(p0, p1, p2, n: int = 60) -> np.ndarray:
    """Quadratic Bezier curve from p0 to p2 with control point p1."""
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


def main() -> None:
    """Draw and save Fig. 2."""
    style(base=8)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, HEIGHT))
    fig.subplots_adjust(0.005, 0.12, 0.995, 0.995)
    xlim, ylim = (-0.2, 9.4), (-2.2, 2.2)

    # Geometry: each group's kept local lies ahead, off the valley (alternating sides). The Taylor step from
    # w^(t-1) bends from the straight line to the local toward the valley; the search keeps alpha = 3/4 here.
    alpha_kept, bend = 0.75, 0.42
    hier, groups = [np.array([0.35, -0.05])], []
    for g, side in enumerate((1, -1, 1)):
        start = hier[-1]
        local = start + np.array([2.95, 1.25 * side])
        tip = start + (local - start) * np.array([1.0, bend])           # full step, alpha = 1
        hier.append(start + alpha_kept * (tip - start))
        groups.append((start, local, tip, side))
    hx, hy = np.array(hier).T
    knots_x = np.concatenate([[hx[0] - 3], hx, [hx[-1] + 3]])          # valley through the hierarchical path
    knots_y = np.concatenate([[hy[0]], hy, [hy[-1]]])
    valley = CubicSpline(knots_x, knots_y, bc_type="clamped")

    # Joint loss over the seen tasks: low along the valley, rising away from it.
    xs, ys = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 200))
    joint = np.log1p(1.4 * (ys - valley(xs)) ** 2)
    ax.contourf(xs, ys, joint, levels=14, cmap=LOSS_CMAP, zorder=0)
    ax.contour(xs, ys, joint, levels=6, colors="white", linewidths=0.6, alpha=0.9, zorder=0)

    for g, ((start, local, tip, side), color) in enumerate(zip(groups, GROUP_COLORS)):
        centre = local + np.array([0.2, 0.05 * side])
        for r, a in ((0.95, 0.35), (0.62, 0.6), (0.3, 0.9)):
            ax.add_patch(Ellipse(tuple(centre), 2.0 * r, 1.15 * r, angle=-8 * side,
                                 fc=color if r == 0.3 else "none", ec=color, lw=0.9,
                                 alpha=a * (0.25 if r == 0.3 else 1), zorder=1))
        ax.text(centre[0], centre[1] + side * 0.74,
                rf"$\mathrm{{G}}_{g + 1} = \{{\tau_{2 * g + 1}, \tau_{2 * g + 2}\}}$",
                color=color, fontsize=8, ha="center", va="bottom" if side > 0 else "top", fontweight="bold")
        # Order search: two local runs from the current hierarchical model into the group's basin.
        other = centre + np.array([0.5, 0.2 * side])
        for end, kept in ((other, False), (local, True)):
            ctrl = (start + end) / 2 + np.array([-0.5, 0.45 * side]) * (1 if kept else 0.5)
            path = bezier(start, ctrl, end)
            ax.plot(path[:, 0], path[:, 1], color=C_LOCAL if kept else AC["faint"], lw=1.2 if kept else 0.9,
                    ls="-" if kept else (0, (2.5, 1.5)), zorder=3, solid_capstyle="round")
        ax.plot(*other, marker="s", ms=4.5, color="white", mec=AC["faint"], mew=0.9, zorder=4)
        ax.plot(*local, marker="s", ms=6, color=C_LOCAL, mec="white", mew=0.7, zorder=5)
        if g == 0:
            ax.annotate(r"$\tau_1\!\rightarrow\!\tau_2$", local, xytext=(-26, 6), textcoords="offset points",
                        fontsize=7.5, color=C_LOCAL, ha="right", va="center")
            ax.annotate(r"$\tau_2\!\rightarrow\!\tau_1$", other, xytext=(7, 6), textcoords="offset points",
                        fontsize=7.5, color=AC["muted"], ha="left", va="center")
        if g == 1:                                   # straight line to the local, for contrast with the step
            ax.plot(*np.array([start, local]).T, color=C_LOCAL, lw=0.8, ls=(0, (1, 1.5)), alpha=0.9, zorder=2)
        # Merge: candidates on the Taylor step; the kept one is the next hierarchical model.
        ax.plot(*np.array([start, tip]).T, color=C_HIER, lw=0.8, ls=(0, (1.5, 1.5)), alpha=0.8, zorder=3)
        for a in (0.25, 0.5, 1.0):
            ax.plot(*(start + a * (tip - start)), marker="o", ms=2.8, mfc="white", mec=C_HIER, mew=0.8, zorder=4)
        ax.add_patch(FancyArrowPatch(start, hier[g + 1], arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                     color=C_HIER, lw=1.6, shrinkA=5, shrinkB=6, mutation_scale=10, zorder=5))

    for i, p in enumerate(hier):
        ax.plot(*p, marker="o", ms=8.5, color="white", mec=C_HIER, mew=1.6, zorder=6)
        ax.annotate(rf"$\mathbf{{w}}_1^{{({i})}}$", p, xytext=(0, -13 if i % 2 == 0 else 13),
                    textcoords="offset points", ha="center", va="center", fontsize=8.5, color=AC["text"],
                    zorder=7)
    ax.text(xlim[1] - 0.15, float(valley(xlim[1] - 0.15)), "low loss on\nall seen tasks", fontsize=7,
            color=AC["axis"], ha="right", va="center", style="italic")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    handles = [
        Line2D([], [], marker="o", ms=6, color="white", mec=C_HIER, mew=1.4, ls=""),
        Line2D([], [], color=C_HIER, lw=1.6),
        Line2D([], [], marker="o", ms=3, mfc="white", mec=C_HIER, mew=0.7, ls=(0, (1.5, 1.5)), color=C_HIER),
        Line2D([], [], marker="s", ms=5, color=C_LOCAL, mec="white", ls="-", lw=1.2),
        Line2D([], [], marker="s", ms=4, color=AC["faint"], mfc="white", ls=(0, (2.5, 1.5)), lw=0.9),
    ]
    labels = ["hierarchical model (deployed)", "merge", "step-size candidates", "local model, best order",
              "other order"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7.5, handlelength=2.0,
               columnspacing=1.4, handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
    stem = REPO / "report" / "figures" / "htcl_overview" / "htcl_overview"
    save(fig, stem, paper_pdf=REPO / "paper" / "figures" / "htcl_overview.pdf")
    print("wrote", stem)


if __name__ == "__main__":
    main()
