"""Section III.A figure: the set of task sequences Pi drawn as a matrix (conceptual, not data).

    .venv/bin/python figures/notation_matrix.py

Rows are sequences pi(i) of T = 5 tasks in lexicographic order (i = 1, ..., 120, with vertical dots for the rows
not shown), columns are the time instances t, and the cell (i, t) holds the task index pi(i)[t]. The highlighted
row is the example of the text, pi(32) = (2, 3, 1, 5, 4), whose learner sees D_2 first and D_4 last.

Writes report/figures/notation_matrix/notation_matrix.{pdf,png,svg} and copies the PDF to
paper/figures/notation_matrix.pdf.
"""
from __future__ import annotations

import sys
from itertools import permutations
from math import factorial
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "report"))
from paperfig import AC, COLWIDTH, save, style  # noqa: E402

N_TASKS = 5
TASK_COLORS = {1: AC["teal"], 2: AC["violet"], 3: AC["rose"], 4: AC["green"], 5: AC["sienna"]}
SHOWN = [1, 2, None, 32, None, 120]   # 1-based sequence indices; None draws a row of vertical dots
EXAMPLE_I = 32                        # pi(32) = (2, 3, 1, 5, 4), the example of the text
EXAMPLE_T = 2                         # the annotated time instance
TILE = 0.8                            # tile side, in cell units
PITCH, DOT_PITCH = 0.95, 0.78         # vertical step of a tile row and of a dots row


def tile(ax: plt.Axes, x: float, y: float, task: int, strong: bool) -> None:
    """Draw one rounded tile holding a task index, tinted by the task's colour."""
    color = TASK_COLORS[task]
    corner = (x - TILE / 2, y - TILE / 2)
    box = dict(boxstyle="round,pad=0,rounding_size=0.13")
    ax.add_patch(FancyBboxPatch(corner, TILE, TILE, **box, facecolor=color,
                                alpha=0.9 if strong else 0.13, edgecolor="none", zorder=2))
    ax.add_patch(FancyBboxPatch(corner, TILE, TILE, **box, facecolor="none", edgecolor=color,
                                linewidth=0.9, zorder=3))
    ax.text(x, y, str(task), ha="center", va="center", fontsize=8, fontweight="bold",
            color=AC["bg"] if strong else color, zorder=4)


def vdots(ax: plt.Axes, x: float, y: float) -> None:
    """Three small stacked dots marking rows that are not drawn."""
    ax.plot([x] * 3, [y + 0.15, y, y - 0.15], linestyle="none", marker="o", markersize=1.3,
            color=AC["faint"])


def main() -> None:
    """Draw the matrix and save it in all three formats."""
    style()
    plt.rcParams["mathtext.fontset"] = "cm"   # math in Computer Modern, as in the paper's text
    sequences = list(permutations(range(1, N_TASKS + 1)))   # lexicographic, pi(1) = (1, 2, 3, 4, 5)
    assert len(sequences) == factorial(N_TASKS) and sequences[EXAMPLE_I - 1] == (2, 3, 1, 5, 4)

    # Vertical position of each shown row, top to bottom.
    ys, y = [], 0.0
    for k, i in enumerate(SHOWN):
        if k:
            y -= (DOT_PITCH if i is None or SHOWN[k - 1] is None else PITCH)
        ys.append(y)
    top, bot = ys[0] + 0.45, ys[-1] - 0.45
    x_label, x_br, x_note = -0.55, -1.72, N_TASKS - 0.2

    fig = plt.figure(figsize=(COLWIDTH, 1.9))
    ax = fig.add_axes([0, 0, 1, 1])

    for i, y in zip(SHOWN, ys):
        if i is None:
            for col in range(N_TASKS):
                vdots(ax, col, y)
            vdots(ax, x_label - 0.5, y)
            continue
        example = i == EXAMPLE_I
        if example:   # band and outline for the example sequence of the text
            ax.add_patch(FancyBboxPatch((-0.5, y - 0.48), N_TASKS, 0.96, boxstyle="round,pad=0,rounding_size=0.16",
                                        facecolor="#EFF6FF", edgecolor=AC["blue"], linewidth=0.9, zorder=1))
        for col, task in enumerate(sequences[i - 1]):
            tile(ax, col, y, task, strong=example and col == EXAMPLE_T - 1)
        ax.text(x_label, y, rf"$\pi({i})$", ha="right", va="center", fontsize=8,
                color=AC["blue"] if example else AC["muted"])

    # Axis headers: the time instance t on top (the sequence index i is labelled vertically on the left).
    y_head = top + 0.2
    for col in range(N_TASKS):
        ax.text(col, y_head, str(col + 1), ha="center", va="bottom", fontsize=8, color=AC["text"])
    ax.text((N_TASKS - 1) / 2, y_head + 0.55, r"time instance $t$", ha="center", va="bottom", fontsize=7.5,
            color=AC["muted"])

    # Bracket for the whole set Pi on the left.
    ax.plot([x_br + 0.1, x_br, x_br, x_br + 0.1], [top, top, bot, bot], color=AC["axis"], linewidth=0.8)
    mid = (top + bot) / 2
    ax.text(x_br - 0.12, mid + 0.22, r"$\Pi$", ha="right", va="center", fontsize=11, color=AC["text"])
    ax.text(x_br - 0.12, mid - 0.32, r"$|\Pi| = 120$", ha="right", va="center", fontsize=7, color=AC["muted"])
    ax.text(-3.5, mid, r"sequence $i$", ha="center", va="center", rotation=90, fontsize=7.5,
            color=AC["muted"])

    # Annotation of the filled cell, in the cell's colour so that no arrow crosses the matrix.
    y_ex = ys[SHOWN.index(EXAMPLE_I)]
    ax.text(x_note + 0.2, y_ex + 0.2, rf"$\pi({EXAMPLE_I})[{EXAMPLE_T}] = 3$", fontsize=8, color=TASK_COLORS[3],
            ha="left", va="center")
    ax.text(x_note + 0.2, y_ex - 0.32, rf"sees $\mathrm{{D}}_3$ at $t = {EXAMPLE_T}$", fontsize=7,
            color=AC["muted"], ha="left", va="center")

    ax.set_xlim(-3.8, N_TASKS + 2.35)
    ax.set_ylim(bot - 0.05, y_head + 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

    out = REPO / "report" / "figures" / "notation_matrix" / "notation_matrix"
    save(fig, out, paper_pdf=REPO / "paper" / "figures" / "notation_matrix.pdf")
    print(f"wrote {out}.pdf/.png/.svg")


if __name__ == "__main__":
    main()
