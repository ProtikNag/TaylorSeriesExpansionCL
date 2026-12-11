"""Paper figures from the cluster runs (E1 main table, E5 + E8 merge rules, E4b landscape).

Every figure compares a base continual learner with the same learner wrapped by HTCL (k=2, L=2),
on the same task orders and the paper's single training seed. HTCL gives identical results for orders
that differ only by swaps inside a group, so the cluster ran one job per order class; `load` maps
each class back onto all of its orders for paired comparisons, and `unique` keeps one run per job where
independence matters.

    .venv/bin/python report/htcl_figures.py                     # all figures
    .venv/bin/python report/htcl_figures.py position merge_rules

Writes report/figures/<id>/<id>.{pdf,png,svg} and <id>_data.json, and a manifest entry per figure.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from acviz import append_manifest_entry  # noqa: E402
from paperfig import AC, COLWIDTH, TEXTWIDTH, save, style  # noqa: E402

RESULTS = REPO / "results" / "cluster"
LANDSCAPE = REPO / "runs" / "e4_boundary"         # E4b landscape grids (experiments/landscape_boundary.py)
OUT = HERE / "figures"
MANIFEST = HERE / "manifest.json"
SOURCE = "results/cluster/*_runs (cluster/results aa756e58)"

C_BASE, C_OURS = AC["amber"], AC["blue"]
DATASETS = [("splitmnist", "SplitMNIST"), ("cifar100", "CIFAR-100"), ("news20", "20 Newsgroups"), ("cora", "Cora")]
METHODS = [("er", "ER"), ("ser", "SER"), ("der", "DER"), ("icarl", "iCaRL"), ("dualnet", "DualNet"),
           ("ewc", "EWC"), ("sr", "SR")]
FAMILY = {"er": "Replay", "ser": "Replay", "der": "Replay", "icarl": "Replay", "dualnet": "Replay",
          "ewc": "Regularization", "sr": "Regularization"}
MLABEL = dict(METHODS)
K = 2                                              # HTCL group size in E1
# Merge rules of E5/E8, in plotting order: label, colour.
RULES = {"base": ("No merge (baseline)", AC["faint"]), "fedavg": ("FedAvg", AC["amber"]),
         "fedprox": ("FedProx", AC["sienna"]), "diloco": ("DiLoCo", AC["violet"]),
         "firstorder": ("First-order (H = 0)", AC["teal"]), "taylor": ("HTCL (second-order)", AC["blue"])}


@dataclass
class Run:
    """One (dataset, method, variant, task order) result; HTCL runs are shared across an order class."""
    ds: str
    method: str
    var: str                         # base | L2 | L3 | fedavg | fedprox | diloco | firstorder | k1 ...
    order_index: int
    order: tuple[int, ...]
    acc: float
    forgetting: float
    final: np.ndarray                # final accuracy per task id
    matrix: np.ndarray               # rows: after each arrival; columns: task id
    learned_row: dict[int, int]      # task id -> matrix row at which it counts as learned
    seconds: float
    merges: list = field(default_factory=list)
    job_id: str = ""


def order_class(order: tuple[int, ...], k: int = K) -> tuple[frozenset, ...]:
    """Orders with the same consecutive k-task groups give identical HTCL results."""
    return tuple(frozenset(order[i:i + k]) for i in range(0, len(order), k))


def variant(exp: str, h: dict | None) -> str:
    """Short name of a run's HTCL setting within its experiment."""
    if not h:
        return "base"
    if exp in ("e5_firstorder_diloco", "e8_federated"):
        return "firstorder" if h["curvature"] == "identity" else h["aggregator"]
    if exp == "e6_group_size":
        return f"k{h['k']}"
    return f"L{h['levels']}"


def load(exp: str = "e1_main") -> list[Run]:
    """Read every finished run of an experiment and expand each HTCL order class onto all its orders.

    Baseline orders come from E1 (every experiment uses the same 20 orders per dataset), except for E7,
    which sweeps the buffer and so runs its own baselines (dataset label "<name>|buffer_size=<N>")."""
    own = exp in ("e7_buffer", "e9_imagenet")  # these run their own baselines
    base_orders: dict[str, dict[int, tuple]] = defaultdict(dict)
    raw = []
    for e in [exp] if own else dict.fromkeys(["e1_main", exp]):
        for d in sorted((RESULTS / f"{e}_runs").iterdir()):
            if not (d / "DONE").exists():
                continue
            job = json.loads((d / "job.json").read_text())
            h = job["method"].get("htcl")
            if not h:
                base_orders[job["dataset_label"]][job["order_index"]] = tuple(job["order"])
            if not own and ((e != exp and h) or (e != "e1_main" and not h)):  # baselines from E1 (E2 repeats them)
                continue
            met = json.loads((d / "metrics.json").read_text())
            mat = json.loads((d / "acc_matrix.json").read_text())["matrices"]["main"]
            tim = json.loads((d / "timing.json").read_text())
            raw.append(Run(job["dataset_label"], job["method"]["name"], variant(exp, h), job["order_index"],
                           tuple(job["order"]), met["acc"], met["forgetting"], np.array(met["final_per_task"]),
                           np.array(mat), {int(t): r for t, r in met["learned_pos"].items()}, tim["total_seconds"],
                           (met.get("htcl_merge") or {}).get("log", []), job["job_id"]))
    runs = [r for r in raw if r.var == "base"]
    by_class = {(r.ds, r.method, r.var, order_class(r.order, int(r.var[1:]) if r.var.startswith("k") else K)): r
                for r in raw if r.var != "base"}
    for (ds, method, var, cls), r in by_class.items():
        k = int(var[1:]) if var.startswith("k") else K
        for oi, order in base_orders[ds].items():
            if order_class(order, k) == cls:
                runs.append(Run(ds, method, var, oi, order, r.acc, r.forgetting, r.final, r.matrix,
                                r.learned_row, r.seconds, r.merges, r.job_id))
    return runs


def cell(runs: list[Run], ds: str, method: str, var: str) -> list[Run]:
    """Runs of one table cell, sorted by order index (so base and HTCL pair by order)."""
    return sorted((r for r in runs if (r.ds, r.method, r.var) == (ds, method, var)), key=lambda r: r.order_index)


def unique(rs: list[Run]) -> list[Run]:
    """One run per job (removes the order-class duplicates of HTCL)."""
    seen, out = set(), []
    for r in rs:
        if r.job_id not in seen:
            seen.add(r.job_id)
            out.append(r)
    return out


def paired(runs: list[Run], ds: str, method: str, var: str = "L2") -> tuple[np.ndarray, np.ndarray]:
    """Final accuracy of base and HTCL on the same orders."""
    b, h = cell(runs, ds, method, "base"), cell(runs, ds, method, var)
    hb = {r.order_index: r.acc for r in h}
    common = [r for r in b if r.order_index in hb]
    return np.array([r.acc for r in common]), np.array([hb[r.order_index] for r in common])


def paired_classes(runs: list[Run], ds: str, method: str, var: str = "L2",
                   ref: str = "base") -> tuple[np.ndarray, np.ndarray]:
    """One pair per order class: mean `ref` accuracy over the class's orders, and `var`'s single value.

    HTCL is identical inside a class, so classes (not orders) are the independent units for tests.
    """
    b, h = cell(runs, ds, method, ref), cell(runs, ds, method, var)
    hb = {r.order_index: r.acc for r in h}
    groups: dict = defaultdict(list)
    for r in b:
        if r.order_index in hb:
            groups[order_class(r.order)].append((r.acc, hb[r.order_index]))
    return (np.array([np.mean([a for a, _ in g]) for g in groups.values()]),
            np.array([g[0][1] for g in groups.values()]))


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    order = np.argsort(pvals)
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def plasticity(r: Run) -> float:
    """Mean accuracy of each task at the row where it counts as learned (deployed model)."""
    return float(np.mean([r.matrix[row, t] for t, row in r.learned_row.items()]))


def finish(fig, fid: str, data: dict, title: str, caption: str, details: str, group: str = "e1",
           group_title: str = "Main results (E1)", dataset: str = "SplitMNIST, CIFAR-100, 20 Newsgroups, Cora") -> None:
    """Save the figure in three formats, its data, and register it in the manifest."""
    stem = OUT / fid / fid
    save(fig, stem)
    (OUT / fid / f"{fid}_data.json").write_text(json.dumps(
        {"provenance": {"source": SOURCE, "note": "single training seed; spread is over task orders"},
         **data}, indent=1, default=float))
    append_manifest_entry(MANIFEST, id=fid, group=group, group_title=group_title, title=title,
                          caption=caption, details=details,
                          variants=[{"label": "full", "png": f"figures/{fid}/{fid}.png",
                                     "svg": f"figures/{fid}/{fid}.svg", "html": None}],
                          dataset=dataset, model="per dataset")
    print("wrote", fid)


def legend_marks(fig, items: list[tuple], y: float = 1.0, x: float = 0.5, ncol: int | None = None) -> None:
    """One shared legend drawn with marks across the top of the figure."""
    handles = [Line2D([], [], **kw) for _, kw in items]
    fig.legend(handles, [lab for lab, _ in items], loc="lower center", bbox_to_anchor=(x, y),
               ncol=ncol or len(items), frameon=False, handlelength=1.6, columnspacing=1.4, handletextpad=0.5)


# --------------------------------------------------------------------------------------------- figures
def fig_paired_orders() -> None:
    """Single column, 2 x 2: one dot per (base method, task order), baseline (x) vs baseline + HTCL (y)."""
    runs = load()
    fig, axes = plt.subplots(2, 2, figsize=(COLWIDTH, 3.55))
    data = {}
    for ax, (ds, label) in zip(axes.flat, DATASETS):
        xs, ys = [], []
        for m, _ in METHODS:
            b, h = paired(runs, ds, m)
            xs += list(b)
            ys += list(h)
        xs, ys = np.array(xs), np.array(ys)
        lo, hi = math.floor(min(xs.min(), ys.min()) / 10) * 10, math.ceil(max(xs.max(), ys.max()) / 10) * 10
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=C_OURS, alpha=0.05, lw=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color=AC["axis"], lw=0.7, ls=(0, (3, 2)), zorder=1)
        win = ys > xs
        ax.scatter(xs[win], ys[win], s=6, color=C_OURS, alpha=0.5, lw=0, zorder=3)
        ax.scatter(xs[~win], ys[~win], s=6, color=AC["red"], alpha=0.7, lw=0, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ticks = np.linspace(lo, hi, 3)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(label.replace("20 Newsgroups", "20NG"), loc="left", fontweight="bold", fontsize=8, pad=3)
        ax.set_title(f"{win.sum()}/{len(xs)}", loc="right", fontsize=7.5, color=C_OURS, pad=3)
        data[ds] = {"n_dots": int(len(xs)), "htcl_higher": int(win.sum()), "ties": int((ys == xs).sum())}
    for ax in axes[1]:
        ax.set_xlabel("Baseline (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Baseline + HTCL (%)")
    legend_marks(fig, [("HTCL higher", dict(marker="o", color=C_OURS, ls="", ms=3.5)),
                       ("baseline higher", dict(marker="o", color=AC["red"], ls="", ms=3.5))], y=0.975)
    fig.text(0.5, 0.965, "One dot per (base method, task order); blue count: orders where HTCL is higher",
             ha="center", va="top", fontsize=7, color=AC["muted"])
    fig.tight_layout(h_pad=0.8, w_pad=0.6, rect=(0, 0, 1, 0.94))
    finish(fig, "paired_orders", data, "Every task order, with and without HTCL",
           "Final accuracy on each task order: baseline (x) vs the same method with HTCL on the same order (y).",
           "One dot per (base method, task order); 7 methods; 20 orders on SplitMNIST, CIFAR-100 and 20NG, "
           "6 on Cora. Top right of each panel: orders on which HTCL is higher. One training seed.")


def fig_position() -> None:
    """Single column. Top: final accuracy of a task by arrival position (mean over 7 base methods), 2 x 2.
    Bottom: std of one task's final accuracy across task orders, baseline vs HTCL, per dataset."""
    runs = load()
    fig = plt.figure(figsize=(COLWIDTH, 4.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.75, wspace=0.32)
    data, drops = {}, []
    for i, (ds, label) in enumerate(DATASETS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        out = {}
        for var, color in (("base", C_BASE), ("L2", C_OURS)):
            per_method, spread = [], {}
            for m, _ in METHODS:
                rs = unique(cell(runs, ds, m, var)) if var != "base" else cell(runs, ds, m, var)
                per_method.append(np.mean([r.final[list(r.order)] for r in rs], axis=0))
                spread[m] = float(np.array([r.final for r in cell(runs, ds, m, var)]).std(0, ddof=1).mean())
            pm = np.array(per_method)
            pos = np.arange(1, pm.shape[1] + 1)
            mean, sd = pm.mean(0), pm.std(0, ddof=1)
            ax.fill_between(pos, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            ax.plot(pos, mean, color=color, lw=1.3, marker="o", ms=2.2)
            out[var] = {"mean_by_position": mean.tolist(), "sd_over_methods": sd.tolist(), "task_std_by_method": spread}
        ax.set_title(label, loc="left", fontweight="bold", fontsize=8, pad=3)
        ax.set_xticks(pos if len(pos) <= 5 else [1, 4, 7, 10])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y")
        if i // 2 == 1:
            ax.set_xlabel("Arrival position of the task", labelpad=1)
        if i % 2 == 0:
            ax.set_ylabel("Final acc. (%)", labelpad=1)
        data[ds] = out
    # Bottom: the order-sensitivity of a single task, which averaging over tasks hides.
    bx = fig.add_subplot(gs[2, :])
    rng = np.random.default_rng(0)
    for j, (ds, label) in enumerate(DATASETS):
        b = np.array(list(data[ds]["base"]["task_std_by_method"].values()))
        h = np.array(list(data[ds]["L2"]["task_std_by_method"].values()))
        for off, v, c in ((-0.19, b, C_BASE), (0.19, h, C_OURS)):
            bx.bar(j + off, v.mean(), width=0.34, color=c, alpha=0.85, lw=0)
            bx.scatter(j + off + (rng.random(len(v)) - 0.5) * 0.18, v, s=4, color=AC["text"], alpha=0.35, lw=0,
                       zorder=3)
        drop = 100 * (1 - h.mean() / b.mean())
        drops.append((ds, b.mean(), h.mean(), drop, int((h < b).sum()), len(b)))
        bx.text(j, max(b.max(), h.max()) + 1.2, f"−{drop:.0f}%", ha="center", va="bottom", fontsize=8,
                fontweight="bold", color=C_OURS)
    bx.set_xticks(range(len(DATASETS)))
    bx.set_xticklabels([lab.replace("20 Newsgroups", "20NG") for _, lab in DATASETS])
    bx.tick_params(axis="x", length=0)
    bx.set_ylabel("Task std (pts)", labelpad=1)
    bx.set_ylim(0, 31)
    bx.grid(axis="y")
    lower = sum(d[4] for d in drops)
    total = sum(d[5] for d in drops)
    bx.set_title(f"One task's std over orders: lower in {lower}/{total} (method, dataset)",
                 loc="left", fontsize=7.5, fontweight="bold", pad=3)
    legend_marks(fig, [("Baseline", dict(color=C_BASE, lw=1.4, marker="o", ms=2.5)),
                       ("Baseline + HTCL", dict(color=C_OURS, lw=1.4, marker="o", ms=2.5)),
                       ("dot: one base method", dict(marker="o", color=AC["text"], alpha=0.4, ls="", ms=2.5))], y=0.985)
    fig.text(0.5, 0.947, "Lines: mean over all 7 base methods and all task orders", ha="center", fontsize=7,
             color=AC["muted"])
    data["std_drop"] = [dict(zip(("dataset", "base", "htcl", "drop_pct", "methods_lower", "methods"), d)) for d in drops]
    finish(fig, "position", data, "Where a task lands in the order decides how much of it survives",
           "Top: final accuracy of a task by arrival position (mean over 7 methods). Bottom: std of one task's "
           "accuracy across orders.",
           "Top band: +-1 std over methods. Bottom: bar = mean over the 7 methods of the per-task std across "
           "orders (averaged over tasks); dots = single methods; label = relative drop with HTCL.")


def fig_merge_rules() -> None:
    """SplitMNIST, E5 + E8, single column: one row per merge rule, two strip panels (final accuracy, forgetting).
    Faint dots: every (base method, task order) run; bold mark: the mean over them."""
    runs = load("e8_federated") + [r for r in load("e5_firstorder_diloco") if r.var != "base"]
    methods = ["er", "ser", "der", "ewc", "sr"]          # the five methods run with every rule
    ds = "splitmnist"
    names = {"base": "Baseline", "fedavg": "FedAvg", "fedprox": "FedProx", "diloco": "DiLoCo",
             "firstorder": "First-order", "taylor": "HTCL"}
    rules = list(RULES)                                   # top to bottom: baseline ... HTCL
    fig, axes = plt.subplots(1, 2, figsize=(COLWIDTH, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    data = {}
    for row, rule in enumerate(rules):
        y = len(rules) - 1 - row
        color = RULES[rule][1] if rule != "base" else AC["muted"]
        rs = [r for m in methods for r in cell(runs, ds, m, rule)]
        out = {}
        for ax, key in zip(axes, ("acc", "forgetting")):
            v = np.array([getattr(r, key) for r in rs])
            ax.scatter(v, y + (rng.random(len(v)) - 0.5) * 0.42, s=3, color=color, alpha=0.28, lw=0, zorder=2)
            ax.scatter([v.mean()], [y], s=34 if rule == "taylor" else 26, marker="D" if rule == "taylor" else "o",
                       color=color, edgecolor="white", lw=0.7, zorder=4)
            out[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "n": int(len(v))}
        if rule == "taylor":
            for ax in axes:
                ax.axhspan(y - 0.5, y + 0.5, color=C_OURS, alpha=0.07, lw=0, zorder=0)
        data[rule] = out
    axes[0].set_yticks(range(len(rules)))
    axes[0].set_yticklabels([names[r] for r in reversed(rules)])
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == "HTCL":
            lab.set_fontweight("bold")
            lab.set_color(C_OURS)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.6, len(rules) - 0.4)
    axes[0].set_xlabel("Final accuracy (%)")
    axes[1].set_xlabel("Forgetting (pts)")
    axes[0].set_xlim(50, 100)
    axes[0].set_xticks([50, 75, 100])
    axes[1].set_xlim(-10, 60)
    axes[1].set_xticks([0, 25, 50])
    for ax in axes:
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=0.8)
    finish(fig, "merge_rules", data, "Merge rules: final accuracy and forgetting",
           "SplitMNIST: each merge rule inside the same group schedule. Dots: every (base method, task order) run; "
           "mark: mean.",
           "ER, SER, DER, EWC and SR x 20 task orders per rule; only the merge differs (k=2, L=2, order search). "
           "Per-method numbers: report/tables/merge_rules.tex. One training seed.",
           group="merge", group_title="Merge rules (E5, E8)", dataset="SplitMNIST")


def fig_landscape(name: str | None = None) -> None:
    """TMLR-style landscape of one HTCL merge: loss on earlier tasks, on the group, on all seen tasks."""
    dirs = sorted(LANDSCAPE.glob("*_m*")) if LANDSCAPE.exists() else []
    dirs = [d for d in dirs if (d / "landscape.json").exists() and (not name or d.name == name)]
    if not dirs:
        print("landscape: no runs/e4_boundary output yet (cluster job E4b)")
        return
    d = dirs[0]
    meta = json.loads((d / "landscape.json").read_text())
    z = np.load(d / "landscape.npz")
    seen = list(z["seen"])
    w = np.array([meta["val_sizes"][str(t)] for t in seen], dtype=float)

    def field_of(tasks: list[int]) -> np.ndarray:
        idx = [seen.index(t) for t in tasks]
        return np.einsum("t,tji->ji", w[idx] / w[idx].sum(), z["loss"][idx])

    panels = [("Earlier tasks", meta["earlier"]), ("Current group", meta["group"]), ("All seen tasks", seen)]
    fields = [np.log1p(field_of(t)) for _, t in panels]
    vmax = max(f.max() for f in fields)
    cmap = LinearSegmentedColormap.from_list("ac", [AC["surface"], "#CBD5E1", "#64748B"])  # low loss light
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.35), sharey=True)
    P = meta["points"]
    xy = lambda k: (P[k]["x"], P[k]["y"])  # noqa: E731
    for ax, (title, tasks), f in zip(axes, panels, fields):
        idx = [seen.index(t) for t in tasks]           # validation accuracy of the three models on these tasks
        for x0, key, c in ((0.03, "old", AC["text"]), (0.36, "local", AC["amber"]), (0.69, "chosen", C_OURS)):
            acc = np.average(np.array(P[key]["val_acc"])[idx], weights=w[idx])
            ax.text(x0, 0.97, f"{acc:.0f}%", transform=ax.transAxes, fontsize=8, color=c, fontweight="bold",
                    va="top", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        im = ax.contourf(z["xs"], z["ys"], f, levels=18, cmap=cmap, vmin=0, vmax=vmax)
        ax.contour(z["xs"], z["ys"], f, levels=9, colors="white", linewidths=0.4, alpha=0.7)
        ax.annotate("", xy=xy("local"), xytext=xy("old"),
                    arrowprops=dict(arrowstyle="-|>", color=AC["amber"], lw=1.3, shrinkA=3, shrinkB=4))
        ax.plot(*zip(xy("old"), xy("step")), color=C_OURS, lw=1.0, ls=(0, (2, 1.5)))
        for a in meta["merge_grid"][1:-1]:
            ax.plot(*xy(f"alpha={a:g}"), marker="|", color=C_OURS, ms=4)
        ax.annotate("", xy=xy("chosen"), xytext=xy("old"),
                    arrowprops=dict(arrowstyle="-|>", color=C_OURS, lw=1.6, shrinkA=3, shrinkB=4))
        ax.plot(*xy("old"), "o", color=AC["text"], ms=5)
        ax.plot(*xy("local"), "s", color=AC["amber"], ms=5, mec="white", mew=0.6)
        ax.plot(*xy("chosen"), "D", color=C_OURS, ms=5.5, mec="white", mew=0.6)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_aspect("equal")                          # true proportions (the grid box is square)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("log(1 + validation loss)")
    cb.outline.set_visible(False)
    legend_marks(fig, [("Consolidated model before the group", dict(marker="o", color=AC["text"], ls="")),
                       ("Local model (trained on the group)", dict(marker="s", color=AC["amber"], ls="")),
                       ("HTCL merge (kept step)", dict(marker="D", color=C_OURS, ls="")),
                       ("Step-size candidates", dict(color=C_OURS, ls=(0, (2, 1.5)), lw=0.9))],
                 y=0.99, ncol=2)
    data = {"run": d.name, "group": meta["group"], "earlier": meta["earlier"], "chosen": meta["chosen"],
            "points": {k: {"val_acc_mean": float(np.average(v["val_acc"], weights=w)), "off_plane": v["off_plane"]}
                       for k, v in P.items()}}
    finish(fig, "landscape", data, "One merge on the loss surface",
           "Validation loss on the plane through the old consolidated model, the local model and the "
           "Taylor step, for earlier tasks, the current group and all seen tasks.",
           f"Run {d.name} ({meta['job']['dataset_label']}, {meta['job']['method_label']}). Every marked point "
           "lies exactly in the plane; dashed line: the step-size candidates.", group="landscape",
           group_title="Loss landscape (E4b)", dataset=meta["job"]["dataset_label"])


def fig_knee() -> None:
    """E6 on 20NG, single column: final accuracy (top) and wall-clock time relative to the baseline (bottom, log)
    for the baseline and k = 1..4, one line per learner. The marginal return
    rho(k -> k+1) = d acc / d log10 relative time, averaged over learners, is stored with the data.
    E6 has no EWC/SR k = 2 run; that point is the L = 2 run of E2 (the same configuration), as in Table III."""
    runs = load("e6_group_size")
    levels = load("e2_ser_levels")
    methods = [("er", "ER"), ("ser", "SER"), ("der", "DER"), ("ewc", "EWC"), ("sr", "SR")]
    variants = ["base", "k1", "k2", "k3", "k4"]
    colors = {"er": AC["blue"], "ser": AC["violet"], "der": AC["teal"], "ewc": AC["green"], "sr": AC["sienna"]}
    # Markers keep ER/SER and EWC/SR apart for colourblind readers, whose colours can merge.
    markers = {"er": "o", "ser": "s", "der": "^", "ewc": "D", "sr": "v"}

    def runs_of(m: str, v: str) -> list:
        """Runs of one (learner, group size) cell; EWC/SR k = 2 falls back to E2's L = 2."""
        rs = cell(runs, "news20", m, v)
        return rs if rs else cell(levels, "news20", m, "L2") if v == "k2" else []
    fig, (top, bot) = plt.subplots(2, 1, figsize=(COLWIDTH, 2.9), sharex=True, height_ratios=[1.15, 1])
    xs = np.arange(len(variants))
    data, mean_acc, mean_time = {}, [], []
    for m, lab in methods:
        acc = np.array([np.mean([r.acc for r in runs_of(m, v)]) for v in variants])
        secs = np.array([np.mean([r.seconds for r in (unique(runs_of(m, v)) if v != "base"
                                                       else runs_of(m, v))]) for v in variants])
        top.plot(xs, acc, color=colors[m], lw=1.3, marker=markers[m], ms=3.5, label=lab)
        bot.plot(xs, secs / secs[0], color=colors[m], lw=1.3, marker=markers[m], ms=3.5)
        data[m] = {"acc": acc.tolist(), "seconds": secs.tolist(), "relative_time": (secs / secs[0]).tolist()}
        mean_acc.append(acc)
        mean_time.append(np.log10(secs / secs[0]))
    # Each time is relative to the learner's own baseline (which removes EWC's slower baseline), and the
    # ratios are averaged on a log10 scale (a geometric mean), matching the per-decade units of rho.
    acc, logt = np.mean(mean_acc, 0), np.mean(mean_time, 0)
    rho = [(acc[i + 1] - acc[i]) / (logt[i + 1] - logt[i]) for i in range(len(variants) - 1)]
    data["mean"] = {"acc": acc.tolist(), "relative_time_geomean": (10 ** logt).tolist(),
                    "rho": dict(zip(["base->k1", "k1->k2", "k2->k3", "k3->k4"], rho))}
    top.set_ylabel("Final acc. (%)")
    top.set_ylim(62, 79)
    top.grid(axis="y")
    top.legend(loc="lower right", frameon=False, ncol=3, handlelength=1.4, columnspacing=1.0)
    bot.set_yscale("log")
    bot.yaxis.set_minor_locator(plt.NullLocator())
    bot.set_yticks([1, 3, 10, 30])
    bot.set_yticklabels(["1", "3", "10", "30"])
    bot.set_ylim(0.8, 30)
    bot.set_ylabel(r"Time ($\times$ baseline)")
    bot.grid(axis="y")
    bot.set_xticks(xs)
    bot.set_xticklabels(["baseline", r"$k=1$", r"$k=2$", r"$k=3$", r"$k=4$"])
    bot.tick_params(axis="x", length=0)
    fig.tight_layout(h_pad=0.4)
    fig.align_ylabels([top, bot])
    finish(fig, "knee", data, "Group size: accuracy against compute",
           "20NG: final accuracy (top) and wall-clock time relative to the baseline (bottom) for k = 1..4 (L = 2).",
           "E6, ER/SER/DER/EWC/SR, 20 task orders each, one training seed; EWC/SR k = 2 from E2 L = 2. Time relative to the same learner alone, "
           "measured on the same hardware. rho in the data file: accuracy gain per decade of compute.",
           group="e6", group_title="Group size (E6)", dataset="20 Newsgroups")

COMPLETE = 19   # orders for a finished E7 cell (20, or 19 for the CIFAR SER baseline at 1000 samples: one order diverges)


def _buffer_panel(ax, runs: list[Run], spec: tuple, m: str, mlabel: str) -> dict:
    """One E7 panel: a metric vs replay-buffer size for one method, baseline vs + HTCL, with the change
    (HTCL - baseline at the smallest / largest finished buffer) top right. Returns the panel's data."""
    ds, _, sweep, metric, _, ylim, better = spec
    span = ylim[1] - ylim[0]
    cells = {}
    for var, color in (("base", C_BASE), ("L2", C_OURS)):
        pts = []
        for b in sweep:
            v = np.array([getattr(r, metric) for r in cell(runs, f"{ds}|buffer_size={b}", m, var)])
            if len(v):
                pts.append((b, v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)))
        x, mu, sd, n = (np.array(v) for v in zip(*pts))
        ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
        ax.plot(x, mu, color=color, lw=1.2, zorder=3)
        done = n >= COMPLETE
        ax.scatter(x[done], mu[done], s=7, color=color, lw=0, zorder=4)
        ax.scatter(x[~done], mu[~done], s=9, facecolor="white", edgecolor=color, lw=0.8, zorder=4)
        for xi, mi, ni in zip(x[~done], mu[~done], n[~done]):
            ax.text(xi, mi + 0.04 * span, f"{ni}/20", ha="center", va="bottom", fontsize=7, color=AC["muted"])
        cells[var] = {int(b): {"mean": a, "std": s_, "n_orders": int(k)} for b, a, s_, k in pts}
    finished = [b for b in sweep if b in cells["base"] and b in cells["L2"]
                and min(cells["base"][b]["n_orders"], cells["L2"][b]["n_orders"]) >= COMPLETE]
    change = {b: cells["L2"][b]["mean"] - cells["base"][b]["mean"] for b in finished}
    ends = [change[finished[0]]] + ([change[finished[-1]]] if len(finished) > 1 else [])
    gain = [better * c for c in ends]
    tone = C_OURS if min(gain) > 0 else AC["red"] if max(gain) < 0 else AC["text"]
    ax.set_title(mlabel, loc="left", fontweight="bold", fontsize=8, pad=3)
    ax.set_title("/".join(f"{c:+.1f}" for c in ends).replace("-", "−"), loc="right", fontsize=7,
                 color=tone, pad=3)
    present = [b for b in sweep if b in cells["base"] or b in cells["L2"]]
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ticks = present if len(present) <= 3 else [present[0], 100, present[-1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(present[0] / 1.35, present[-1] * 1.35)
    ax.set_ylim(*ylim)
    ax.grid(axis="y")
    return {**cells, "htcl_minus_base_finished": {int(b): c for b, c in change.items()}}


def _buffer_figure(fid: str, rows: list[tuple], title: str, caption: str, height: float = 2.85) -> None:
    """E7, single column, len(rows) x 3: a metric vs replay-buffer size, baseline vs + HTCL (columns: ER, SER,
    DER). Each row is (dataset, dataset label, buffer sweep, metric, y label, y limits, better), where
    `better` = +1 if higher is better and -1 if lower. Band: +-1 std over task orders. Unfinished cells (fewer
    than COMPLETE orders) are hollow, labelled with their order count, and left out of the change printed top
    right (HTCL - baseline at the smallest / largest finished buffer)."""
    runs = load("e7_buffer")
    methods = [("er", "ER"), ("ser", "SER"), ("der", "DER")]
    # A thin spacer row separates rows of different datasets, so each dataset reads as its own block.
    layout = [0] + [1 if rows[k][0] != rows[k - 1][0] else 0 for k in range(1, len(rows))]
    ratios = [h for k, gap in enumerate(layout) for h in ([0.03] if gap else []) + [1]]
    fig = plt.figure(figsize=(COLWIDTH, height))
    grid = fig.add_gridspec(len(ratios), 3, height_ratios=ratios)
    grid_rows = [k for k, r in enumerate(ratios) if r == 1]
    axes = np.empty((len(rows), 3), dtype=object)
    for i, gi in enumerate(grid_rows):
        for j in range(3):
            axes[i, j] = fig.add_subplot(grid[gi, j], sharey=axes[i, 0] if j else None)
            if j:
                axes[i, j].tick_params(axis="y", labelleft=False)
    data = {}
    for i, (ds, dlabel, sweep, metric, ylabel, ylim, better) in enumerate(rows):
        for j, (m, mlabel) in enumerate(methods):
            ax = axes[i, j]
            panel = _buffer_panel(ax, runs, rows[i], m, mlabel)
            if i + 1 < len(rows) and rows[i + 1][0] == ds:  # same buffer axis as the row below: label it once
                ax.tick_params(axis="x", labelbottom=False)
            key = f"{ds}/{metric}/{m}" if len({r[3] for r in rows}) > 1 else f"{ds}/{m}"  # old keys for one-metric figures
            data[key] = panel
        axes[i, 0].set_ylabel(f"{dlabel}\n{ylabel}", labelpad=1)
    fig.text(0.55, 0.01, "Replay buffer (samples, log scale)", ha="center", va="bottom", fontsize=8)
    top = 1 - 0.05 * 2.85 / height  # keep the legend band the same absolute height as in the 2-row figure
    legend_marks(fig, [("Baseline", dict(color=C_BASE, lw=1.4, marker="o", ms=2.5)),
                       ("Baseline + HTCL", dict(color=C_OURS, lw=1.4, marker="o", ms=2.5))], y=top - 0.005)
    fig.tight_layout(h_pad=0.9, w_pad=0.4, rect=(0, 0.045 * 2.85 / height, 1, top))
    finish(fig, fid, data, title, caption,
           "E7, one training seed. Band: +-1 std over 20 task orders (19 for the CIFAR SER baseline at 1000 samples; SplitMNIST HTCL: 20 orders, 15 distinct runs, "
           "since within-group swaps give identical runs). Top right: HTCL - baseline at the smallest / largest "
           "finished buffer. Hollow: unfinished cell (order count shown), left out of that number.",
           group="e7", group_title="Replay-buffer size (E7)", dataset="SplitMNIST, CIFAR-100")


MNIST_SWEEP, CIFAR_SWEEP = [30, 50, 100, 200, 500], [50, 200, 1000]
ACC_ROW = {"splitmnist": ("splitmnist", "SplitMNIST", MNIST_SWEEP, "acc", "final acc. (%)", (70, 100), +1),
           "cifar100": ("cifar100", "CIFAR-100", CIFAR_SWEEP, "acc", "final acc. (%)", (10, 40), +1)}
FORG_ROW = {"splitmnist": ("splitmnist", "SplitMNIST", MNIST_SWEEP, "forgetting", "forgetting (pts)", (-5, 35), -1),
            "cifar100": ("cifar100", "CIFAR-100", CIFAR_SWEEP, "forgetting", "forgetting (pts)", (0, 70), -1)}


def fig_buffer() -> None:
    """E7: final accuracy vs replay-buffer size."""
    _buffer_figure("buffer", [ACC_ROW["splitmnist"], ACC_ROW["cifar100"]], "Final accuracy vs replay-buffer size",
                   "Final accuracy vs buffer size, baseline vs + HTCL. Top right: HTCL minus baseline at the "
                   "smallest / largest finished buffer.")


def fig_buffer_forgetting() -> None:
    """E7: forgetting vs replay-buffer size."""
    _buffer_figure("buffer_forgetting", [FORG_ROW["splitmnist"], FORG_ROW["cifar100"]],
                   "Forgetting vs replay-buffer size",
                   "Forgetting vs buffer size, baseline vs + HTCL. Top right: HTCL minus baseline at the "
                   "smallest / largest finished buffer.")


def fig_buffer_combined() -> None:
    """E7: forgetting and final accuracy vs replay-buffer size, SplitMNIST rows first, then CIFAR-100."""
    _buffer_figure("buffer_combined", [FORG_ROW["splitmnist"], ACC_ROW["splitmnist"],
                                       FORG_ROW["cifar100"], ACC_ROW["cifar100"]],
                   "Forgetting and final accuracy vs replay-buffer size",
                   "Forgetting and final accuracy vs buffer size, baseline vs + HTCL. Top right: HTCL minus "
                   "baseline at the smallest / largest finished buffer.", height=5.0)

def fig_buffer_wide() -> None:
    """E7, full width, 2 x (3 + 3): one row per dataset, forgetting (ER, SER, DER) on the left and final
    accuracy on the right, vs replay-buffer size. The same panels as buffer_combined, laid out flat."""
    runs = load("e7_buffer")
    methods = [("er", "ER"), ("ser", "SER"), ("der", "DER")]
    fig = plt.figure(figsize=(TEXTWIDTH, 2.3))
    grid = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 0.28, 1, 1, 1], left=0.075, right=0.995,
                            bottom=0.165, top=0.75, wspace=0.14, hspace=0.68)
    data, heads = {}, {}
    for i, ds in enumerate(("splitmnist", "cifar100")):
        for g, spec in enumerate((FORG_ROW[ds], ACC_ROW[ds])):
            first = None
            for j, (m, mlabel) in enumerate(methods):
                ax = fig.add_subplot(grid[i, 4 * g + j], sharey=first)
                first = first or ax
                if j:
                    ax.tick_params(axis="y", labelleft=False)
                data[f"{ds}/{spec[3]}/{m}"] = _buffer_panel(ax, runs, spec, m, mlabel)
                heads.setdefault(g, []).append(ax)
            if g == 0:
                first.set_ylabel(spec[1], labelpad=2, fontweight="bold")
    for g, label in ((0, "Forgetting (pts), lower is better"), (1, "Final accuracy (%), higher is better")):
        boxes = [ax.get_position() for ax in heads[g]]
        x0, x1 = min(bb.x0 for bb in boxes), max(bb.x1 for bb in boxes)
        fig.text((x0 + x1) / 2, 0.845, label, ha="center", va="bottom", fontsize=8)
        fig.text((x0 + x1) / 2, 0.005, "Replay buffer (samples, log scale)", ha="center", va="bottom", fontsize=8)
    legend_marks(fig, [("Baseline", dict(color=C_BASE, lw=1.4, marker="o", ms=2.5)),
                       ("Baseline + HTCL", dict(color=C_OURS, lw=1.4, marker="o", ms=2.5))], y=0.905)
    finish(fig, "buffer_wide", data, "Forgetting and final accuracy vs replay-buffer size (full width)",
           "Forgetting (left) and final accuracy (right) vs buffer size, one row per dataset. Top right: "
           "HTCL minus baseline, smallest / largest buffer.",
           "E7, one training seed. Band: +-1 std over 20 task orders (19 for the CIFAR SER baseline at 1000 "
           "samples). Same data as buffer_combined.",
           group="e7", group_title="Replay-buffer size (E7)", dataset="SplitMNIST, CIFAR-100")


FIGURES = {"paired_orders": fig_paired_orders, "position": fig_position, "merge_rules": fig_merge_rules,
           "landscape": fig_landscape, "buffer": fig_buffer, "buffer_forgetting": fig_buffer_forgetting,
           "buffer_combined": fig_buffer_combined, "buffer_wide": fig_buffer_wide,
           "knee": fig_knee}

if __name__ == "__main__":
    style(base=8.5)
    for fid in sys.argv[1:] or FIGURES:
        FIGURES[fid]()
