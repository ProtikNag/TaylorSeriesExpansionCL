"""Write the paper's main result table (LaTeX) from the E1 runs, so no number is typed by hand.

    .venv/bin/python report/make_tables.py

Writes paper/tables/main_results.tex (Table I, full width), using the macros and colours in
paper/macros.tex. A dataset whose E1 runs are incomplete is filled from PLACEHOLDER below; every such
number goes through \\ph{}, which logs a LaTeX warning, so a placeholder cannot reach the submission
unnoticed. CIFAR-100 switches to real numbers automatically once all its runs land.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from htcl_figures import FAMILY, METHODS, cell, holm, load, paired, paired_classes, unique  # noqa: E402

TABLES = HERE / "tables"                                 # staging: every table, plus a PNG preview of each
PAPER_TABLES = HERE.parent / "paper" / "tables"          # only tables the paper already \input's
DATASETS = [("splitmnist", r"\splitmnist"), ("cifar100", r"\cifar"), ("news20", r"\newsgroups"), ("cora", r"\cora")]
MACRO = {"er": r"\ER", "ser": r"\SER", "der": r"\DER", "icarl": r"\iCaRL", "dualnet": r"\DualNet",
         "ewc": r"\EWC", "sr": r"\SR"}
MACRO_DS = {"splitmnist": r"\splitmnist", "cifar100": r"\cifar", "news20": r"\newsgroups", "cora": r"\cora"}

# Layout-only stand-ins until E1 CIFAR-100 finishes: the old (NeurIPS) table's CIFAR-100 numbers,
# (mean, std, forgetting) for the baseline and for + HTCL-L2. NOT results of the current code.
PLACEHOLDER = {"cifar100": {
    "er": ((38.0, 20.0, 60.0), (41.0, 17.0, 48.0)), "ser": ((42.6, 18.7, 56.5), (44.7, 14.9, 40.0)),
    "der": ((40.6, 17.4, 58.2), (43.0, 14.4, 42.6)), "icarl": ((41.8, 17.2, 54.4), (44.2, 14.0, 42.5)),
    "dualnet": ((40.6, 17.5, 57.0), (41.5, 14.4, 45.0)), "ewc": ((12.5, 23.5, 68.0), (16.8, 19.5, 58.0)),
    "sr": ((13.0, 24.0, 65.0), (18.5, 20.0, 55.0))}}


def complete(runs, ds: str) -> bool:
    """Every method has baseline and HTCL runs on at least two shared orders."""
    return all(len(paired(runs, ds, m)[0]) > 1 for m, _ in METHODS)


def stats(runs, ds: str, m: str) -> dict:
    """Mean, std and forgetting over the matched task orders, for base and HTCL."""
    b, h = cell(runs, ds, m, "base"), cell(runs, ds, m, "L2")
    shared = {r.order_index for r in b} & {r.order_index for r in h}
    out = {}
    for key, rs in (("base", b), ("htcl", h)):
        rs = [r for r in rs if r.order_index in shared]
        acc = np.array([r.acc for r in rs])
        task_std = float(np.array([r.final for r in rs]).std(0, ddof=1).mean())   # Std_task: per-task spread
        out[key] = (acc.mean(), acc.std(ddof=1), float(np.mean([r.forgetting for r in rs])), task_std)
    out["partial"] = len(shared) < max(len(cell(runs, ds, mm, "base")) for mm, _ in METHODS)
    return out


def significance(runs, datasets) -> dict:
    """Holm-adjusted Wilcoxon p-values on the mean, order classes as units; datasets with <5 classes are skipped."""
    keys, pvals = [], []
    for ds in datasets:
        for m, _ in METHODS:
            cb, ch = paired_classes(runs, ds, m)
            if len(cb) < 5:
                continue
            keys.append((ds, m))
            pvals.append(sps.wilcoxon(ch, cb, zero_method="zsplit").pvalue if np.any(ch != cb) else 1.0)
    return dict(zip(keys, holm(pvals)))


def num(v: float, placeholder: bool) -> str:
    """One decimal; placeholders are wrapped so LaTeX warns about them."""
    s = f"{v:.1f}"
    return rf"\ph{{{s}}}" if placeholder else s


def mark(s: str, better: bool | None) -> str:
    """Colour an HTCL value by whether it beats its baseline (None = baseline row, uncoloured)."""
    if better is None:
        return s
    return (r"\hb{" if better else r"\hw{") + s + "}"


def row_cells(vals: tuple, ref: tuple | None, ph: bool) -> list[str]:
    """Mean, std, per-task std and forgetting for one dataset (significance is stated in the caption)."""
    mean, std, forg, tstd = (*vals, float("nan"))[:4]
    better = (None,) * 4 if ref is None else (mean > ref[0], std < ref[1], tstd < (*ref, float("nan"))[3], forg < ref[2])
    cells = [mark(num(mean, ph), better[0]), mark(num(std, ph), better[1]),
             "--" if np.isnan(tstd) else mark(num(tstd, ph), better[2]), mark(num(forg, ph), better[3])]
    return cells


def main_table(runs) -> str:
    """Table I: one baseline row and one tinted + HTCL row per method; HTCL values coloured by direction."""
    real = [ds for ds, _ in DATASETS if complete(runs, ds)]
    # One spacer column before each dataset (the row tint fills it, unlike @{} spacing), then mean, std, forgetting.
    colspec = "l" + "p{2pt}rrrr" * len(DATASETS)
    ncols = 1 + 5 * len(DATASETS)
    head1 = " & ".join(rf"& \multicolumn{{4}}{{c}}{{{lab}}}" for _, lab in DATASETS)
    rules = "".join(rf"\cmidrule(lr){{{3 + 5 * i}-{6 + 5 * i}}}" for i in range(len(DATASETS)))
    head2 = " & ".join([r"& \colhead{Acc.}\,$\uparrow$ & \colhead{Std}\,$\downarrow$ & \colhead{Std}$_{\text{task}}$\,$\downarrow$"
                        r" & \colhead{Forg.}\,$\downarrow$"] * len(DATASETS))
    body: list[str] = []
    for fam in ("Replay", "Regularization"):
        body.append(r"\addlinespace[3pt]" if not body else r"\midrule")
        body.append(rf"\multicolumn{{{ncols}}}{{l}}{{\famlabel{{{fam.lower()}-based}}}}\\[1pt]")
        for m, _ in [x for x in METHODS if FAMILY[x[0]] == fam]:
            base, htcl = [], []
            for ds, _ in DATASETS:
                if ds in real:
                    st = stats(runs, ds, m)
                    b, h, ph = st["base"], st["htcl"], False
                else:
                    b, h, ph = *PLACEHOLDER[ds][m], True
                base += [""] + row_cells(b, None, ph)
                htcl += [""] + row_cells(h, b, ph)
            body.append(f"{MACRO[m]} & " + " & ".join(base) + r" \\")
            body.append(r"\rowcolor{rowours}\quad + \htcl & " + " & ".join(htcl) + r" \\")
            body.append(r"\addlinespace[2pt]")
    body.pop()                                                   # no gap before the bottom rule
    return "\n".join([
        "% Generated by report/make_tables.py from results/cluster/e1_main_runs. Do not edit by hand.",
        r"\begin{tabular}{" + colspec + "}", r"\toprule",
        rf"\multirow{{2}}{{*}}{{\textbf{{Method}}}} & {head1} \\", rules,
        rf" & {head2} \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])


IMAGENET_METHODS = ["er", "ser", "der", "ewc", "sr"]   # E9 runs these five learners


def imagenet_table(runs) -> str:
    """Single-column companion of Table I for E9 (ImageNet-100, ViT-S/16): one dataset, five learners."""
    body: list[str] = []
    for fam in ("Replay", "Regularization"):
        body.append(r"\addlinespace[3pt]" if not body else r"\midrule")
        body.append(rf"\multicolumn{{5}}{{l}}{{\famlabel{{{fam.lower()}-based}}}}\\[1pt]")
        for m in [x for x in IMAGENET_METHODS if FAMILY[x] == fam]:
            st = stats(runs, "imagenet100", m)
            body.append(f"{MACRO[m]} & " + " & ".join(row_cells(st["base"], None, False)) + r" \\")
            body.append(r"\rowcolor{rowours}\quad + \htcl & " + " & ".join(row_cells(st["htcl"], st["base"], False))
                        + r" \\")
            body.append(r"\addlinespace[2pt]")
    body.pop()
    return "\n".join([
        "% Generated by report/make_tables.py from results/cluster/e9_imagenet_runs. Do not edit by hand.",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"\textbf{Method} & \colhead{Acc.}\,$\uparrow$ & \colhead{Std}\,$\downarrow$ & "
        r"\colhead{Std}$_{\text{task}}$\,$\downarrow$ & \colhead{Forg.}\,$\downarrow$ \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])


def notes(runs) -> str:
    """Appendix paragraph with the protocol details and significance results kept out of Table I."""
    real = [ds for ds, _ in DATASETS if complete(runs, ds)]
    lab = dict(DATASETS)
    p = significance(runs, real)
    sig = [k for k, v in p.items() if v < 0.05]
    by_ds = {ds: [MACRO[m] for (d, m) in sig if d == ds] for ds in real}
    tested = sorted({d for d, _ in p}, key=[d for d, _ in DATASETS].index)
    untested = [ds for ds in real if ds not in tested]
    partial = [(ds, m, len(paired(runs, ds, m)[0])) for ds in real for m, _ in METHODS if stats(runs, ds, m)["partial"]]
    n_orders = {ds: len({r.order_index for r in cell(runs, ds, "er", "base")}) for ds in real}
    parts = [
        "% Generated by report/make_tables.py. Do not edit by hand.",
        r"Every base learner in Table~\ref{tab:mean-std} is trained on the same task orders with and without \htcl "
        r"($\gsize = 2$, $\nlev = 2$, one training seed): "
        + ", ".join(f"{n_orders[ds]} orders on {lab[ds]}" for ds in real) + ". "
        r"\colhead{Acc.} is the mean final accuracy over these orders, \colhead{Std} is its standard deviation "
        r"across orders, and \colhead{Forg.} is the mean forgetting, the drop from a task's best accuracy after it is "
        r"learned to its final accuracy. Every model deploys the same replay memory of $N$ samples. For \EWC and \SR, "
        r"which keep no buffer, \htcl lends its $N$-sample reservoir to the local learner only; the deployed model is "
        r"not trained on it.",
        r"\htcl gives identical results for task orders that differ only by swaps inside a group, so we test the change "
        r"in mean accuracy with order classes (orders sharing the same groups) as the independent units: a Wilcoxon "
        r"signed-rank test per method and dataset, Holm-corrected over the " + f"{len(p)}" + r" tests. "
        + " ".join(f"On {lab[ds]} the gain is significant ($p < 0.05$) for "
                   + (", ".join(by_ds[ds][:-1]) + " and " + by_ds[ds][-1] if len(by_ds[ds]) > 1 else
                      (by_ds[ds][0] if by_ds[ds] else "no method")) + "."
                   for ds in tested)
        + "".join(f" {lab[ds]} has only {len(paired_classes(runs, ds, 'er')[0])} order classes and is not tested."
                  for ds in untested)
        + "".join(f" {MACRO[m]} on {lab[ds]} is reported over the {n} orders whose baseline run finished."
                  for ds, m, n in partial)]
    return "\n".join(parts[:1] + [" ".join(parts[1:])]) + "\n"


STEPS = [("0.0", "0"), ("0.25", r"$\tfrac14$"), ("0.5", r"$\tfrac12$"), ("0.75", r"$\tfrac34$"), ("1.0", "1")]


def step_table(runs) -> str:
    """Share of merges that kept each candidate (step size alpha of the Taylor update, or the local model)."""
    keys = [k for k, _ in STEPS] + ["local"]
    rows = []
    for ds, lab in DATASETS:
        logs = [g for m, _ in METHODS for r in unique(cell(runs, ds, m, "L2")) for g in r.merges]
        if not logs:                                             # runs not landed yet
            rows.append(f"{lab} & " + " & ".join([r"\pending"] * (len(keys) + 1)) + r" \\")
            continue
        kept = [str(float(g["alpha"])) if g["alpha"] != "local" else "local" for g in logs]
        share = [100 * kept.count(k) / len(kept) for k in keys]
        top = max(share)
        cells = [rf"\best{{{v:.0f}}}" if v == top else f"{v:.0f}" for v in share]
        rows.append(f"{lab} & {len(logs)} & " + " & ".join(cells) + r" \\")
    head = " & ".join(h for _, h in STEPS)
    return "\n".join([
        "% Generated by report/make_tables.py from the merge logs of results/cluster/e1_main_runs. Do not edit by hand.",
        r"\begin{tabular}{l r ccccc c}", r"\toprule",
        r"\multirow{2}{*}{\textbf{Dataset}} & \multirow{2}{*}{\colhead{Merges}} & "
        r"\multicolumn{5}{c}{\colhead{Step size} $\alpha$} & \multirow{2}{*}{\colhead{Local}} \\",
        r"\cmidrule(lr){3-7}",
        rf" & & {head} & \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def acc_std(rs) -> tuple[float, float]:
    """Mean and std of final accuracy over the task orders of one cell."""
    a = np.array([r.acc for r in rs])
    return float(a.mean()), float(a.std(ddof=1))


def ms(mean: float, std: float, best: bool = False) -> str:
    """'mean (std)' with the std small; bold mean when best."""
    m = rf"\best{{{mean:.1f}}}" if best else f"{mean:.1f}"
    return rf"{m}\,{{\scriptsize({std:.1f})}}"


RULES = [("base", "Baseline"), ("fedavg", r"\FedAvg"), ("fedprox", r"\FedProx"), ("diloco", r"\DiLoCo"),
         ("firstorder", "First-order"), ("taylor", r"\htcl")]


def merge_rule_table() -> str:
    """SplitMNIST: final accuracy (std over orders) of each base method under every merge rule (E1, E5, E8)."""
    runs = load("e8_federated") + [r for r in load("e5_firstorder_diloco") if r.var != "base"]
    rows = []
    for fam in ("Replay", "Regularization"):
        rows.append(r"\midrule" if rows else r"\addlinespace[2pt]")
        rows.append(rf"\multicolumn{{{len(RULES) + 1}}}{{l}}{{\famlabel{{{fam.lower()}-based}}}}\\[1pt]")
        complete = []  # learners that ran every rule; the family mean row averages only these
        for m, _ in [x for x in METHODS if FAMILY[x[0]] == fam]:
            vals = {v: acc_std(cell(runs, "splitmnist", m, v)) for v, _ in RULES if cell(runs, "splitmnist", m, v)}
            top = max(a for a, _ in vals.values())
            cells = [ms(*vals[v], best=vals[v][0] == top) if v in vals else r"\pending" for v, _ in RULES]
            rows.append(f"{MACRO[m]} & " + " & ".join(cells) + r" \\")
            if len(vals) == len(RULES):
                complete.append(vals)
        means = [np.mean([vals[v][0] for vals in complete]) for v, _ in RULES]
        mean_cells = [rf"\best{{{x:.1f}}}" if x == max(means) else f"{x:.1f}" for x in means]
        rows.append(r"\addlinespace[1pt]Mean & " + " & ".join(mean_cells) + r" \\")
    return "\n".join([
        "% Generated by report/make_tables.py from results/cluster/{e1_main,e5_firstorder_diloco,e8_federated}_runs.",
        r"\begin{tabular}{l" + "c" * len(RULES) + "}", r"\toprule",
        r"\textbf{Method} & " + " & ".join(rf"\colhead{{{lab}}}" if v != "taylor" else r"\textbf{\htcl}"
                                       for v, lab in RULES) + r" \\",
        *rows, r"\bottomrule", r"\end{tabular}"])


def ablation_table() -> str:
    """20 Newsgroups, single column: rows are settings, columns the learners, in two tinted blocks, group size k
    (E6, L = 2) and depth L (E2, k = 2); final accuracy (std over orders). Each block repeats the shared
    k = 2, L = 2 row and bolds the best value of each learner within the block."""
    ek, el, e1 = load("e6_group_size"), load("e2_ser_levels"), load()
    learners = ("er", "ser", "der", "ewc", "sr")
    base = {m: acc_std(cell(e1, "news20", m, "base")) for m in learners}
    # E6 has no EWC/SR k = 2 run; that cell is the L = 2 run of E2 (the same configuration).
    kblock = {v: {m: acc_std(cell(ek, "news20", m, v) or (cell(el, "news20", m, "L2") if v == "k2" else []))
                  for m in learners} for v in ("k2", "k3", "k4")}
    lblock = {v: {m: acc_std(cell(el, "news20", m, v)) for m in learners} for v in ("L2", "L3", "L4", "L5")}

    def rows(block: dict, sym: str) -> list[str]:
        """One row per setting; per learner, the best mean of the block in bold (all that tie at one decimal)."""
        top = {m: max(block[v][m][0] for v in block) for m in learners}
        out = []
        for v, vals in block.items():
            cells = []
            for m in learners:
                mean, std = vals[m]
                txt = rf"\best{{{mean:.1f}}}" if f"{mean:.1f}" == f"{top[m]:.1f}" else f"{mean:.1f}"  # ties as printed
                cells.append(rf"{txt}\,{{\scriptsize({std:.1f})}}")
            out.append(rf"\quad ${sym} = {v[1:]}$ & " + " & ".join(cells) + r" \\")
        return out

    head = lambda color, text: rf"\rowcolor{{{color}}}\multicolumn{{6}}{{l}}{{{text}}}\\"  # noqa: E731
    return "\n".join([
        "% Generated by report/make_tables.py from results/cluster/{e6_group_size,e2_ser_levels}_runs.",
        r"\begin{tabular}{l ccccc}", r"\toprule",
        r"\textbf{Setting} & " + " & ".join(MACRO[m] for m in learners) + r" \\", r"\midrule",
        "Baseline & " + " & ".join(rf"{a:.1f}\,{{\scriptsize({s:.1f})}}" for a, s in base.values())
        + r" \\", r"\midrule",
        head("blockk", r"\textbf{Group size} $\gsize$, with $\nlev = 2$"), *rows(kblock, r"\gsize"),
        r"\midrule",
        head("blockl", r"\textbf{Number of levels} $\nlev$, with $\gsize = 2$"), *rows(lblock, r"\nlev"),
        r"\bottomrule", r"\end{tabular}"])


def overhead_table() -> str:
    """Wall-clock of baseline + HTCL (L = 2) over the baseline, per dataset; same device within a dataset."""
    runs = load()
    rows = []
    for ds, lab in DATASETS:
        ratios, base_min = [], []
        for m, _ in METHODS:
            b, h = cell(runs, ds, m, "base"), unique(cell(runs, ds, m, "L2"))
            if b and h:
                tb, th = np.mean([r.seconds for r in b]), np.mean([r.seconds for r in h])
                ratios.append(th / tb)
                base_min.append(tb / 60)
        r = np.array(ratios)
        rows.append(rf"{lab} & {np.mean(base_min):.1f} & {r.mean():.1f}$\times$ & {r.min():.1f}--{r.max():.1f}$\times$ \\")
    return "\n".join([
        "% Generated by report/make_tables.py from the timing.json of results/cluster/e1_main_runs.",
        r"\begin{tabular}{l r c c}", r"\toprule",
        r"\textbf{Dataset} & \colhead{Baseline (min)} & \colhead{\htcl / baseline} & \colhead{Range over methods} \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def preview(table: Path) -> None:
    """Typeset one table alone with the paper's macros (Times, as in IEEEtran) and save <table>.png beside it."""
    import subprocess
    import tempfile
    doc = "\n".join([r"\documentclass{article}", r"\usepackage{mathptmx}",
                     r"\usepackage[paperwidth=8in,paperheight=6in,margin=0.2in]{geometry}", r"\pagestyle{empty}",
                     r"\usepackage{amsmath,booktabs,multirow,graphicx}", r"\usepackage[table]{xcolor}",
                     rf"\input{{{HERE.parent / 'paper' / 'macros.tex'}}}", r"\begin{document}\footnotesize",
                     rf"\input{{{table}}}", r"\end{document}"])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "t.tex").write_text(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "t.tex"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["pdftoppm", "-png", "-r", "250", "-singlefile", "t.pdf", "t"], cwd=tmp, check=True)
        from PIL import Image, ImageChops
        img = Image.open(Path(tmp) / "t.png").convert("RGB")
        box = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()  # trim the white page
        img.crop((box[0] - 20, box[1] - 20, box[2] + 20, box[3] + 20)).save(table.with_suffix(".png"))


def significance_table(runs) -> str:
    """Appendix: per learner and benchmark, the number of order classes, the median paired change in final
    accuracy (HTCL minus baseline, over order classes) and the Holm-corrected Wilcoxon p-value."""
    real = [ds for ds, _ in DATASETS if complete(runs, ds)]
    p = significance(runs, real)
    lab = dict(DATASETS)
    cols = [ds for ds in real]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{MACRO_DS[ds]}}}" for ds in cols)
    rules = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols)))
    sub = " & ".join([r"\colhead{$\Delta$} & \colhead{$p$}"] * len(cols))
    rows = []
    for m, _ in METHODS:
        cells = []
        for ds in cols:
            cb, ch = paired_classes(runs, ds, m)
            med = float(np.median(ch - cb))
            pv = p.get((ds, m))
            ptxt = "--" if pv is None else (r"$<\!10^{-3}$" if pv < 1e-3 else f"{pv:.3f}")
            cells += [f"{med:+.1f}".replace("-", "$-$"), ptxt]
        rows.append(f"{MACRO[m]} & " + " & ".join(cells) + r" \\")
    ncls = " & ".join(rf"\multicolumn{{2}}{{c}}{{\scriptsize {len(paired_classes(runs, ds, 'er')[0])} classes}}"
                      for ds in cols)
    return "\n".join([
        "% Generated by report/make_tables.py from results/cluster/e1_main_runs. Do not edit by hand.",
        r"\begin{tabular}{l" + "rr" * len(cols) + "}", r"\toprule",
        rf"\textbf{{Method}} & {head} \\", rules, rf" & {sub} \\", rf" & {ncls} \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    runs = load()
    TABLES.mkdir(parents=True, exist_ok=True)
    for d in (TABLES, PAPER_TABLES):
        d.mkdir(parents=True, exist_ok=True)
        (d / "main_results.tex").write_text(main_table(runs) + "\n")
        (d / "main_results_notes.tex").write_text(notes(runs))
    (TABLES / "step_sizes.tex").write_text(step_table(runs) + "\n")
    (TABLES / "merge_rules.tex").write_text(merge_rule_table() + "\n")
    (TABLES / "ablation_k_levels.tex").write_text(ablation_table() + "\n")
    (TABLES / "overhead.tex").write_text(overhead_table() + "\n")
    (TABLES / "significance.tex").write_text(significance_table(runs) + "\n")
    for d in (TABLES, PAPER_TABLES):
        (d / "imagenet_results.tex").write_text(imagenet_table(load("e9_imagenet")) + "\n")
    for name in ("main_results", "merge_rules", "ablation_k_levels", "overhead", "step_sizes", "imagenet_results"):
        preview(TABLES / f"{name}.tex")
    print("real:", [ds for ds, _ in DATASETS if complete(runs, ds)], "| placeholder: the rest")
    print("wrote", TABLES / "main_results.tex", TABLES / "main_results_notes.tex")
