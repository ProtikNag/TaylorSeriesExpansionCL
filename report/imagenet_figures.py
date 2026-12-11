"""Figures for E9: ImageNet-100 with a ViT-S/16 backbone, Domain-IL, 10 tasks, 20 task orders.

Five base learners (ER, SER, DER, EWC, SR), each alone and wrapped by HTCL (k=2, L=2), on the same
20 orders and the paper's single training seed. Reuses the loader and figure kit of htcl_figures.py.

    .venv/bin/python report/imagenet_figures.py                 # all figures
    .venv/bin/python report/imagenet_figures.py ranges paired

Writes report/figures/imagenet_<id>/ (pdf, png, svg, data json) and a manifest entry per figure.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import htcl_figures as hf
from htcl_figures import AC, C_BASE, C_OURS, COLWIDTH, TEXTWIDTH, Run, cell, holm, legend_marks, style

EXP, DS = "e9_imagenet", "imagenet100"
METHODS = [("er", "ER"), ("ser", "SER"), ("der", "DER"), ("ewc", "EWC"), ("sr", "SR")]
hf.SOURCE = "results/cluster/e9_imagenet_runs (cluster/results 0b9f02c6)"
GROUP = dict(group="e9", group_title="ImageNet-100, ViT-S/16 (E9)", dataset="ImageNet-100 (ViT-S/16)")
VARS = (("base", C_BASE, "Baseline"), ("L2", C_OURS, "Baseline + HTCL"))


def runs_of(method: str, var: str) -> list[Run]:
    """The 20 runs of one cell, sorted by order index so that baseline and HTCL pair by order."""
    rs = cell(RUNS, DS, method, var)
    assert len(rs) == 20, (method, var, len(rs))
    return rs


def task_std(rs: list[Run]) -> float:
    """Std of each task's final accuracy across orders, averaged over tasks."""
    return float(np.array([r.final for r in rs]).std(0, ddof=1).mean())


def seen_curve(r: Run) -> np.ndarray:
    """Mean accuracy over the tasks seen so far, after each arrival."""
    return np.array([r.matrix[t, list(r.order[:t + 1])].mean() for t in range(len(r.order))])


def summary() -> dict:
    """Acc, Std, Std_task and Forg per method and variant, with a paired Wilcoxon test on Acc."""
    out, pvals = {}, []
    for m, _ in METHODS:
        row = {}
        for var, _, _ in VARS:
            rs = runs_of(m, var)
            acc = np.array([r.acc for r in rs])
            row[var] = {"acc": acc.mean(), "std": acc.std(ddof=1), "std_task": task_std(rs),
                        "forg": float(np.mean([r.forgetting for r in rs])),
                        "hours": float(np.mean([r.seconds for r in rs]) / 3600)}
        b, h = (np.array([r.acc for r in runs_of(m, v)]) for v in ("base", "L2"))
        row["wins"] = int((h > b).sum())
        pvals.append(wilcoxon(h, b).pvalue)
        out[m] = row
    for (m, _), p in zip(METHODS, holm(pvals)):
        out[m]["p_holm"] = p
    return out


def fig_ranges() -> None:
    """Single column, the Fig. 1 layout: per method, each order's final accuracy alone and with HTCL."""
    fig, (ax, sx) = plt.subplots(1, 2, figsize=(COLWIDTH, 2.35), sharey=True,
                                 gridspec_kw=dict(width_ratios=[5, 1], wspace=0.05))
    data = {}
    for i, (m, label) in enumerate(METHODS):
        for (var, color, _), dy in zip(VARS, (0.17, -0.17)):
            acc = np.array([r.acc for r in runs_of(m, var)])
            y = i + dy
            ax.plot([acc.min(), acc.max()], [y, y], color=color, lw=1.0, alpha=0.6, solid_capstyle="round")
            ax.scatter(acc, np.full_like(acc, y), s=7, color=color, alpha=0.45, lw=0, zorder=3)
            ax.plot([acc.mean()] * 2, [y - 0.13, y + 0.13], color=color, lw=1.6, zorder=4)
            sx.text(0.5, y, f"{acc.std(ddof=1):.1f}", color=color, ha="center", va="center", fontsize=7.5)
            data.setdefault(m, {})[var] = {"min": acc.min(), "max": acc.max(), "mean": acc.mean(),
                                           "std": acc.std(ddof=1)}
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([lab for _, lab in METHODS])
    ax.invert_yaxis()
    ax.set_xlabel("Final accuracy (%)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    sx.set_xlim(0, 1)
    sx.set_xticks([])
    sx.set_title("Std", fontsize=7.5, pad=3)
    for side in ("left", "bottom"):
        sx.spines[side].set_visible(False)
    sx.tick_params(left=False)
    legend_marks(fig, [(lab, dict(color=c, lw=1.2, marker="o", ms=3)) for _, c, lab in VARS], y=0.93)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.86, bottom=0.18)
    hf.finish(fig, "imagenet_ranges", data, "ImageNet-100: final accuracy over 20 task orders",
              "Each line runs from a method's worst to best order; dots are orders, the tick is the mean, the "
              "right column is the std across orders.", "ViT-S/16, Domain-IL, 10 tasks, 20 orders, one seed.",
              **GROUP)


def fig_metrics(stats: dict) -> None:
    """Full width, 1 x 4: Acc, Std, Std_task and Forg per method, baseline next to HTCL."""
    panels = [("acc", "Final accuracy (%)"), ("std", "Std over orders (pts)"),
              ("std_task", "Per-task std (pts)"), ("forg", "Forgetting (pts)")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.9))
    x = np.arange(len(METHODS))
    for ax, (key, title) in zip(axes, panels):
        for (var, color, _), off in zip(VARS, (-0.19, 0.19)):
            vals = [stats[m][var][key] for m, _ in METHODS]
            ax.bar(x + off, vals, width=0.36, color=color, alpha=0.9, lw=0)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in METHODS], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", pad=3)
        ax.grid(axis="y")
    legend_marks(fig, [(lab, dict(marker="s", color=c, ls="", ms=5)) for _, c, lab in VARS], y=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    hf.finish(fig, "imagenet_metrics", stats, "ImageNet-100: the four metrics of Table I",
              "Final accuracy, std over orders, per-task std over orders and forgetting, per base learner.",
              "ViT-S/16, Domain-IL, 10 tasks, 20 orders, one seed.", **GROUP)


def fig_paired(stats: dict) -> None:
    """Full width, 1 x 5: one dot per order, baseline (x) against the same order with HTCL (y)."""
    fig, axes = plt.subplots(1, 5, figsize=(TEXTWIDTH, 1.75))
    data = {}
    for ax, (m, label) in zip(axes, METHODS):
        b, h = (np.array([r.acc for r in runs_of(m, v)]) for v in ("base", "L2"))
        lo = np.floor(min(b.min(), h.min()) / 5) * 5
        hi = np.ceil(max(b.max(), h.max()) / 5) * 5
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=C_OURS, alpha=0.05, lw=0)
        ax.plot([lo, hi], [lo, hi], color=AC["axis"], lw=0.7, ls=(0, (3, 2)))
        win = h > b
        ax.scatter(b[win], h[win], s=8, color=C_OURS, alpha=0.6, lw=0, zorder=3)
        ax.scatter(b[~win], h[~win], s=8, color=AC["red"], alpha=0.8, lw=0, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(label, loc="left", fontweight="bold", fontsize=8, pad=3)
        ax.set_title(f"{win.sum()}/20", loc="right", fontsize=7.5, color=C_OURS, pad=3)
        ax.set_xlabel("Baseline (%)", labelpad=1)
        data[m] = {"htcl_higher": int(win.sum())}
    axes[0].set_ylabel("+ HTCL (%)", labelpad=1)
    fig.tight_layout(w_pad=0.6)
    hf.finish(fig, "imagenet_paired", data, "ImageNet-100: every order, with and without HTCL",
              "One dot per task order; above the diagonal, HTCL is higher on that order.",
              "ViT-S/16, Domain-IL, 10 tasks, 20 orders, one seed. Count: orders where HTCL is higher.", **GROUP)


def fig_curves() -> None:
    """Single column, 3 x 2 (five learners, legend in the sixth cell): mean accuracy over the seen tasks
    after each arrival, mean +- std over orders.

    HTCL's first point is dropped: htcl/hierarchy.py fills the rows inside the first group with the
    model after the whole group (look-ahead), so its t=1 value has already trained on task 2."""
    fig, grid = plt.subplots(3, 2, figsize=(COLWIDTH, 3.3), sharex=True, sharey=True)
    axes = grid.ravel()
    data = {}
    for ax, (m, label) in zip(axes, METHODS):
        for var, color, _ in VARS:
            c = np.array([seen_curve(r) for r in runs_of(m, var)])
            t = np.arange(1, c.shape[1] + 1)
            if var == "L2":
                c, t = c[:, 1:], t[1:]
            mu, sd = c.mean(0), c.std(0, ddof=1)
            ax.fill_between(t, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
            ax.plot(t, mu, color=color, lw=1.1, marker="o", ms=2)
            data.setdefault(m, {})[var] = dict(zip(t.tolist(), mu.tolist()))
        ax.set_title(label, loc="left", fontweight="bold", fontsize=8, pad=2)
        ax.set_xticks([2, 4, 6, 8, 10])  # group ends
        ax.set_ylim(20, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.grid(axis="y")
    grid[1, 0].set_ylabel("Accuracy on seen tasks (%)", labelpad=2)  # one label, middle row
    for ax in (grid[2, 0], grid[1, 1]):  # bottom panel of each column
        ax.set_xlabel("Tasks learned", labelpad=1)
        ax.tick_params(labelbottom=True)
    key = axes[-1]
    key.axis("off")
    key.legend([plt.Line2D([], [], color=c, lw=1.1, marker="o", ms=2.5) for _, c, _ in VARS],
               [lab for _, _, lab in VARS], loc="center", frameon=False, handlelength=1.6)
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    hf.finish(fig, "imagenet_curves", data, "ImageNet-100: accuracy on the tasks seen so far",
              "Mean accuracy of the deployed model over the tasks learned so far, after each arrival.",
              "Band: +-1 std over the 20 orders. ViT-S/16, Domain-IL, one seed.", **GROUP)


def fig_position() -> None:
    """Single column. Top: final accuracy by arrival position, mean over the 5 learners.
    Bottom: per-task std across orders for each learner."""
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COLWIDTH, 3.1), gridspec_kw=dict(hspace=0.65))
    data = {}
    for var, color, _ in VARS:
        pm = np.array([np.mean([r.final[list(r.order)] for r in runs_of(m, var)], axis=0) for m, _ in METHODS])
        pos = np.arange(1, pm.shape[1] + 1)
        mu, sd = pm.mean(0), pm.std(0, ddof=1)
        ax.fill_between(pos, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
        ax.plot(pos, mu, color=color, lw=1.3, marker="o", ms=2.4)
        data[var] = {"mean_by_position": mu.tolist(), "sd_over_methods": sd.tolist()}
    ax.set_xticks(pos)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Arrival position of the task", labelpad=1)
    ax.set_ylabel("Final acc. (%)", labelpad=1)
    ax.grid(axis="y")
    x = np.arange(len(METHODS))
    for (var, color, _), off in zip(VARS, (-0.19, 0.19)):
        vals = [task_std(runs_of(m, var)) for m, _ in METHODS]
        bx.bar(x + off, vals, width=0.36, color=color, alpha=0.9, lw=0)
        data[var]["task_std"] = vals
    bx.set_xticks(x)
    bx.set_xticklabels([lab for _, lab in METHODS])
    bx.tick_params(axis="x", length=0)
    bx.set_ylabel("Per-task std (pts)", labelpad=1)
    bx.grid(axis="y")
    legend_marks(fig, [(lab, dict(color=c, lw=1.3, marker="o", ms=2.5)) for _, c, lab in VARS], y=0.94)
    fig.subplots_adjust(top=0.9, bottom=0.08, left=0.14, right=0.98)
    hf.finish(fig, "imagenet_position", data, "ImageNet-100: final accuracy by arrival position",
              "Top: final accuracy of a task by its position in the order (mean over 5 learners). Bottom: "
              "std of a task's final accuracy across orders, averaged over tasks.",
              "Band: +-1 std over learners. ViT-S/16, Domain-IL, 20 orders, one seed.", **GROUP)


def fig_heatmap() -> None:
    """Full width, 2 x 5: accuracy of each arrival position (columns) after each arrival (rows),
    averaged over orders; baseline on top, HTCL below."""
    fig, axes = plt.subplots(2, 5, figsize=(TEXTWIDTH, 3.2), sharex=True, sharey=True)
    cmap = plt.get_cmap("Blues")
    data = {}
    for j, (m, label) in enumerate(METHODS):
        for i, (var, _, vlabel) in enumerate(VARS):
            mats = [r.matrix[:, list(r.order)] for r in runs_of(m, var)]  # columns by arrival position
            mean = np.mean(mats, axis=0)
            mask = np.triu(np.ones_like(mean, dtype=bool), k=1)  # tasks not yet seen
            im = axes[i, j].imshow(np.ma.array(mean, mask=mask), cmap=cmap, vmin=0, vmax=100)
            data.setdefault(m, {})[var] = mean.tolist()
            axes[i, j].set_xticks([0, 4, 9], [1, 5, 10])
            axes[i, j].set_yticks([0, 4, 9], [1, 5, 10])
            axes[i, j].grid(False)
            if i == 0:
                axes[i, j].set_title(label, loc="left", fontweight="bold", fontsize=8, pad=3)
            if j == 0:
                axes[i, j].set_ylabel(f"{vlabel}\nafter task", fontsize=7.5)
            if i == 1:
                axes[i, j].set_xlabel("Task position", labelpad=1)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("Accuracy (%)")
    hf.finish(fig, "imagenet_heatmap", data, "ImageNet-100: accuracy matrices",
              "Accuracy on the task at each arrival position (columns) after each arrival (rows), averaged over "
              "the 20 orders.", "ViT-S/16, Domain-IL, one seed. Upper triangle: tasks not yet seen.", **GROUP)


FIGURES = {"ranges": fig_ranges, "metrics": lambda: fig_metrics(STATS), "paired": lambda: fig_paired(STATS),
           "curves": fig_curves, "position": fig_position, "heatmap": fig_heatmap}

if __name__ == "__main__":
    style(base=8.5)
    plt.rcParams["axes.axisbelow"] = True  # grid lines behind the bars
    RUNS = hf.load(EXP)
    STATS = summary()
    for m, label in METHODS:
        s = STATS[m]
        print(f"{label:4s} acc {s['base']['acc']:5.1f} -> {s['L2']['acc']:5.1f}  std {s['base']['std']:4.2f} -> "
              f"{s['L2']['std']:4.2f}  std_task {s['base']['std_task']:5.2f} -> {s['L2']['std_task']:5.2f}  "
              f"forg {s['base']['forg']:5.1f} -> {s['L2']['forg']:5.1f}  wins {s['wins']}/20  "
              f"p_holm {s['p_holm']:.1e}  hours {s['base']['hours']:.2f} -> {s['L2']['hours']:.2f}")
    for fid in sys.argv[1:] or FIGURES:
        FIGURES[fid]()
