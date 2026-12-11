"""Section III.C figure: HTCL as two timelines, the local and the hierarchical model (conceptual, not data).

    .venv/bin/python figures/htcl_lanes.py

T = 6 tasks in m = 2 groups of k = 3, the example of Section III.C. Time runs downward. On the local timeline
the tasks of a group arrive and are trained on as they come; after the k-th task the local model runs the order
search over all k! orders (drawn like the notation figure: one row per order, one column per position), and the
best order on validation data (amber band) is the local model w_l^(s) of group s. An arrow consolidates it into
the hierarchical model w_1^(s) (for the first group the merge keeps the local model itself), labelled with the number of the
merge equation, which is read from the compiled
paper's .aux file (recompile the paper and rerun this script if the equation numbering changes).

Writes report/figures/htcl_lanes/htcl_lanes.{pdf,png,svg} and copies the PDF to paper/figures/htcl_lanes.pdf.
"""
from __future__ import annotations

import re
import sys
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "report"))
from paperfig import AC, COLWIDTH, save, style  # noqa: E402

TASK_COLORS = {1: AC["teal"], 2: AC["violet"], 3: AC["rose"], 4: AC["green"], 5: AC["sienna"], 6: AC["red"]}
C_LOCAL, C_HIER = AC["amber"], AC["blue"]
GROUPS = [  # (tasks of the group, arrival order, best order on validation, rows shown or None for all)
    ((1, 2, 3), (2, 1, 3), (3, 1, 2), None),
    ((4, 5, 6), (5, 6, 4), (4, 6, 5), [0, 1, None, 5]),   # None in the list draws a row of vertical dots
]
MERGE_LABEL = "eq:merge_abstract"   # w_1^(t) = Merge(w_1^(t-1), w_l^(t))

# Geometry, in inches (the axes use inches as data units).
P = 0.2           # tile pitch, horizontal and in the arrival row
ROW = 0.185       # row pitch of the search matrix
TILE = 0.16       # tile side
X_L, X_H = 1.12, 2.9   # the local and the hierarchical timeline
GAP_SEARCH = 0.25       # from the arrival row to the first search row
GAP_GROUP = 0.22        # between groups


def equation_number(label: str) -> str:
    """Read the printed number of an equation label from the compiled paper's .aux file."""
    aux = (REPO / "paper" / "tnnls_main.aux").read_text()
    match = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{(\d+)\}", aux)
    if not match:
        raise RuntimeError(f"{label} not in tnnls_main.aux; compile the paper first")
    return match.group(1)


def tile(ax: plt.Axes, x: float, y: float, task: int) -> None:
    """One rounded tile holding a task index, tinted by the task's colour (opaque, so lanes pass behind)."""
    color = TASK_COLORS[task]
    corner = (x - TILE / 2, y - TILE / 2)
    box = dict(boxstyle="round,pad=0,rounding_size=0.03")
    ax.add_patch(FancyBboxPatch(corner, TILE, TILE, **box, facecolor=AC["bg"], edgecolor="none", zorder=2))
    ax.add_patch(FancyBboxPatch(corner, TILE, TILE, **box, facecolor=color, alpha=0.13, edgecolor="none", zorder=3))
    ax.add_patch(FancyBboxPatch(corner, TILE, TILE, **box, facecolor="none", edgecolor=color, linewidth=0.8,
                                zorder=4))
    ax.text(x, y, str(task), ha="center", va="center", fontsize=7, fontweight="bold", color=color, zorder=5)


def row_of_tiles(ax: plt.Axes, order: tuple[int, ...], y: float) -> None:
    """A row of k tiles centred on the local timeline."""
    for c, task in enumerate(order):
        tile(ax, X_L + (c - (len(order) - 1) / 2) * P, y, task)


def main() -> None:
    """Draw both timelines and the two groups, and save the figure in all three formats."""
    style()
    plt.rcParams["mathtext.fontset"] = "cm"
    eq = equation_number(MERGE_LABEL)
    k = len(GROUPS[0][0])
    half = (k - 1) / 2 * P + TILE / 2          # half width of a row of tiles

    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])

    # Lane titles.
    y = 0.0
    for x, name, sym, color in ((X_L, "local model", r"$\mathbf{w}_\ell$", C_LOCAL),
                                (X_H, "hierarchical model", r"$\mathbf{w}_1$ (deployed)", C_HIER)):
        ax.text(x, y + 0.13, name, ha="center", va="bottom", fontsize=8, color=color)
        ax.text(x, y, sym, ha="center", va="bottom", fontsize=8.5, color=color)
    y_lane_top = y - 0.08

    # The first hierarchical node, w_1^(0).
    y = -0.28
    nodes = [(y, r"$\mathbf{w}_1^{(0)}$")]

    for t, (tasks, arrival, best, shown) in enumerate(GROUPS, start=1):
        y_top = y + 0.1
        # Arrivals: the tasks of the group, one after another down the local timeline.
        y_arrs = [y - 0.12 - a * P for a in range(len(arrival))]
        for task, ya in zip(arrival, y_arrs):
            tile(ax, X_L, ya, task)
        y_arr = y_arrs[-1]
        y_mid = (y_arrs[0] + y_arr) / 2
        ax.text(X_L - TILE / 2 - 0.08, y_mid, rf"$\mathrm{{G}}_{t}$", ha="right", va="center", fontsize=8,
                color=AC["text"])
        ax.text(X_L + TILE / 2 + 0.08, y_mid, r"$\mathbf{w}_\ell$ trains on each task as it arrives",
                ha="left", va="center", fontsize=7, color=AC["muted"])

        # Order search: every order of the group, one row each, the best one in an amber band.
        all_orders = list(permutations(tasks))
        rows = [all_orders[r] if r is not None else None for r in (shown or range(len(all_orders)))]
        y0 = y_arr - GAP_SEARCH
        ys, yr = [], y0
        for r, order in enumerate(rows):
            if r:
                yr -= ROW
            ys.append(yr)
        r_best = rows.index(best)
        ax.add_patch(FancyBboxPatch((X_L - half - 0.035, ys[r_best] - ROW / 2 + 0.003), 2 * half + 0.07, ROW - 0.006,
                                    boxstyle="round,pad=0,rounding_size=0.04", facecolor="#FEF3C7",
                                    edgecolor=C_LOCAL, linewidth=0.9, zorder=1.5))
        for order, yr in zip(rows, ys):
            if order is None:
                for c in range(k):
                    xc = X_L + (c - (k - 1) / 2) * P
                    ax.plot([xc] * 3, [yr + 0.04, yr, yr - 0.04], linestyle="none", marker="o", markersize=1.1,
                            color=AC["faint"], zorder=5)
            else:
                row_of_tiles(ax, order, yr)
        ax.text(X_L + half + 0.08, (y_arr + y0) / 2, rf"then it searches all ${k}!$ orders",
                ha="left", va="center", fontsize=7, color=AC["muted"])

        # Bracket for the set Sigma_t of orders.
        x_br, top, bot = X_L - half - 0.08, ys[0] + ROW / 2, ys[-1] - ROW / 2
        ax.plot([x_br + 0.03, x_br, x_br, x_br + 0.03], [top, top, bot, bot], color=AC["axis"], linewidth=0.7)
        ax.text(x_br - 0.04, (top + bot) / 2, rf"$\Sigma_{t}$", ha="right", va="center", fontsize=8,
                color=AC["text"])

        # Consolidation: from the best order (the local model) across to the hierarchical timeline.
        yb = ys[r_best]
        y_node = yb
        x_from = X_L + half + 0.06
        ax.text(x_from, yb + 0.012, rf"$\mathbf{{w}}_\ell^{{({t})}}$", ha="left", va="center", fontsize=9,
                color=C_LOCAL)
        ax.add_patch(FancyArrowPatch((x_from + 0.25, yb), (X_H - 0.045, y_node), arrowstyle="-|>", mutation_scale=7,
                                     color=C_HIER, linewidth=1.0, zorder=3))
        ax.text((x_from + 0.25 + X_H) / 2, yb + 0.05, f"consolidation, Eq. ({eq})", ha="center", va="bottom",
                fontsize=7, color=C_HIER)
        nodes.append((y_node, rf"$\mathbf{{w}}_1^{{({t})}}$"))

        y = bot - GAP_GROUP
        # Faint band marking the group across both timelines.
        ax.add_patch(FancyBboxPatch((0.06, y + 0.12), 3.3, y_top - (y + 0.12), boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=AC["surface"], edgecolor=AC["border"], linewidth=0.5, zorder=0))

    # The two timelines, with arrowheads for the direction of time.
    y_end = y + 0.02
    for x, color in ((X_L, C_LOCAL), (X_H, C_HIER)):
        ax.add_patch(FancyArrowPatch((x, y_lane_top), (x, y_end), arrowstyle="-|>", mutation_scale=7, color=color,
                                     linewidth=1.1, zorder=1))
    for yn, label in nodes:
        ax.plot([X_H], [yn], marker="o", markersize=4.2, color=C_HIER, markeredgecolor=AC["bg"],
                markeredgewidth=0.8, zorder=6)
        ax.text(X_H + 0.07, yn, label, ha="left", va="center", fontsize=9, color=C_HIER)
    ax.text(-0.03, (y_lane_top + y_end) / 2, r"time $\longrightarrow$", rotation=-90, ha="center", va="center",
            fontsize=7, color=AC["muted"])

    x0, x1, y0, y1 = -0.1, 3.4, y_end - 0.04, 0.33
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.set_size_inches(x1 - x0, y1 - y0)

    out = REPO / "report" / "figures" / "htcl_lanes" / "htcl_lanes"
    save(fig, out, paper_pdf=REPO / "paper" / "figures" / "htcl_lanes.pdf")
    print(f"wrote {out}.pdf/.png/.svg (merge equation: ({eq}))")


if __name__ == "__main__":
    main()
