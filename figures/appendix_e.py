"""Redraw the Appendix E motivation figures from their digitized data.

    .venv/bin/python figures/digitize_appendix_e.py   # once: vector PDFs -> report/figures/appendix_e/*.json
    .venv/bin/python figures/appendix_e.py

Two figures, in the paper's style (academic palette, Helvetica, white background, Tufte spine):
- order_forgetting: average forgetting of EWC, ER, BCL and MER on four domains whose sequences have 5, 7, 10 and
  10 tasks (single column).
- order_boxes: final accuracy (MSE for sine regression) of every task over 50 random task orders, one panel per
  method (rows) and domain (columns) (full width).
The data are the old experiments' values, recovered exactly from the original vector figures.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "report"))
from paperfig import AC, COLWIDTH, TEXTWIDTH, save, style  # noqa: E402

DATA = REPO / "report" / "figures" / "appendix_e" / "appendix_e_data.json"
OUT = REPO / "report" / "figures" / "appendix_e"
PAPER = REPO / "paper" / "figures" / "appendix"
METHODS = ["EWC", "ER", "BCL", "MER"]
COLORS = {"EWC": AC["teal"], "ER": AC["blue"], "BCL": AC["violet"], "MER": AC["amber"]}
DOMAINS = [("image", "Image"), ("text", "Text"), ("graph", "Graph"), ("sine", "Sine regression")]
METRIC = {"image": "accuracy", "text": "accuracy", "graph": "accuracy", "sine": "MSE"}


def fig_forgetting(data: dict) -> None:
    """Grouped bars: average forgetting per domain and method; task count under each domain."""
    forg, tasks = data["forgetting"]["forgetting"], data["forgetting"]["tasks"]
    fig, ax = plt.subplots(figsize=(COLWIDTH, 2.1))
    width = 0.19
    for i, m in enumerate(METHODS):
        xs = np.arange(4) + (i - 1.5) * width
        ax.bar(xs, forg[m], width=width * 0.92, color=COLORS[m], label=m, lw=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{lab.replace(' regression', '')}\n{t} tasks" for (_, lab), t in zip(DOMAINS, tasks)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Average forgetting")
    ax.set_ylim(0, 0.27)
    ax.set_yticks([0, 0.1, 0.2])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper left", frameon=False, handlelength=1.0, columnspacing=1.0, handletextpad=0.4,
              bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    finish(fig, "order_forgetting")


def fig_boxes(data: dict) -> None:
    """4 x 4 grid of per-task box plots: rows are methods, columns are domains."""
    fig, axes = plt.subplots(4, 4, figsize=(TEXTWIDTH, 5.6), sharey="col")
    for c, (dom, dlab) in enumerate(DOMAINS):
        for r, m in enumerate(METHODS):
            ax = axes[r, c]
            boxes = data["boxes"][f"{m}/{dom}"]
            stats = [{"whislo": b["whislo"], "q1": b["q1"], "med": b["med"], "q3": b["q3"], "whishi": b["whishi"],
                      "fliers": []} for b in boxes]
            ax.bxp(stats, positions=range(1, len(stats) + 1), widths=0.6, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COLORS[m] + "33", edgecolor=COLORS[m], lw=0.8),
                   medianprops=dict(color=AC["text"], lw=1.0), whiskerprops=dict(color=COLORS[m], lw=0.8),
                   capprops=dict(color=COLORS[m], lw=0.8))
            n = len(stats)
            ax.set_xticks(range(1, n + 1))
            ax.set_xticklabels([str(i) if (n <= 7 or i % 3 == 1 or i == n) else "" for i in range(1, n + 1)])
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y")
            if r == 0:
                ax.set_title(f"{dlab} ({METRIC[dom]})", fontsize=8.5, fontweight="bold", pad=4)
            if r == 3:
                ax.set_xlabel("Task", labelpad=1)
            if c == 0:
                ax.set_ylabel(m, labelpad=4, fontsize=9, fontweight="bold", color=COLORS[m])
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    finish(fig, "order_boxes")


def finish(fig, fid: str) -> None:
    """Save PDF/PNG/SVG and copy the PDF into the paper."""
    save(fig, OUT / fid / fid, paper_pdf=PAPER / f"{fid}.pdf")
    print("wrote", fid)


def main() -> None:
    """Redraw both Appendix E figures."""
    style(base=8)
    data = json.loads(DATA.read_text())
    fig_forgetting(data)
    fig_boxes(data)
    shutil.copyfile(DATA, OUT / "order_boxes" / "order_boxes_data.json")


if __name__ == "__main__":
    main()
