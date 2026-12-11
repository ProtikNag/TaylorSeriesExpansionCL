"""Intro Fig. 1 (storyline, from the E1 runs): across datasets, HTCL lifts the mean and changes the spread over task orders.

One panel per dataset. For each method, amber is the baseline and blue the baseline + HTCL. A rounded pill
spans mean +/- 1 std across task orders with the mean as a line across it; the small translucent dots inside
it are the individual task orders (tied orders overlap and print darker), and a grey shadow carries the baseline pill into the HTCL pill. Under every panel a strip of
rounded std columns, drawn like the pills and aligned with them, gives the std itself. All runs share the
paper's single training seed and differ only in task order.

    python figures/storyline.py

Writes report/figures/storyline/storyline.{png,svg,pdf}, storyline_stats.json and a manifest entry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from PIL import ImageFont
from plotly.subplots import make_subplots

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "report"))

from acviz import AC, FONT_UI, W_FULL, W_SINGLE_COL, append_manifest_entry, export_figure, hex_to_rgba, install_template  # noqa: E402

OUT = REPO / "report" / "figures" / "storyline"
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"  # only to measure legend text; the figure itself names Helvetica
C_BASE, C_OURS = AC["amber"], AC["blue"]
STRIP_BG = "#F1F3F5"                     # std strips sit on a soft grey panel: a separate measurement
DARK = {C_BASE: AC["sienna"], C_OURS: "#1E3A8A"}  # mean lines: a darker shade of each role colour
FAMILY = {"er": "Replay", "ser": "Replay", "der": "Replay", "icarl": "Replay", "dualnet": "Replay",  # how each
          "ewc": "Regularization", "sr": "Regularization"}                                  # baseline protects
METHODS = [("er", "ER"), ("ser", "SER"), ("der", "DER"), ("icarl", "iCaRL"), ("dualnet", "DualNet"),
           ("ewc", "EWC"), ("sr", "SR")]
X_RANGE = [-0.55, len(METHODS) - 1 + 0.55]  # one unit per method slot; identical in every panel
HALF = 0.2                               # baseline column at x - HALF, HTCL column at x + HALF
PILL_PX = 4.6                            # half-width of a pill and of a std column, px (one constant: same width)
DOT_PX = 3.9                             # diameter of a task-order dot, px
MEAN_W = 2.0                             # width of the mean line, px; it spans the pill
SHADOW_MIN_PX = 2.5                      # minimum half-height of the shadow, px (short pills)
DOT_ALPHA = 0.4                          # order-dot opacity: overlapping (tied) orders build up darker
STD_TOPS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20]  # std-axis tops: smallest one above the data
DATASETS = [("splitmnist", "SplitMNIST", 5), ("cora", "Cora", 3),  # (csv key, label, tasks), reading order
            ("20ng", "20 Newsgroups", 10), ("cifar100", "CIFAR-100", 10)]
PT = 96 / 72
S_LAB, S_TICK, S_SMALL = 10 * PT, 9 * PT, 9 * PT  # matches the 10 pt body text when printed full width
WIDTH, HEIGHT = W_FULL, 646
MARGIN = dict(l=56, r=8, t=50, b=30)
# y domains (paper units) of each dataset's accuracy panel and std strip, top row then bottom row
DOMAINS = {1: ((0.6864, 0.9532), (0.5693, 0.6535)), 2: ((0.1770, 0.4438), (0.0552, 0.1395))}
FAMILY_PX = 23                           # family bracket, px below the std strip (under the method names)


def load() -> dict:
    """dataset -> method -> {'base', 'htcl'}: E1 final accuracies over task orders, plus 'n_unique_<variant>'.

    HTCL is k = 2, L = 2 (the paper's setting); its order-class runs are expanded onto every order."""
    from htcl_figures import cell, load as load_e1, unique
    runs = load_e1()
    data: dict = {}
    for key, _, _ in DATASETS:
        ds = {"20ng": "news20"}.get(key, key)
        for m, _ in METHODS:
            b, h = cell(runs, ds, m, "base"), cell(runs, ds, m, "L2")
            shared = {r.order_index for r in b} & {r.order_index for r in h}
            b, h = [r for r in b if r.order_index in shared], [r for r in h if r.order_index in shared]
            data.setdefault(key, {})[m] = {"base": np.array([r.acc for r in b]), "htcl": np.array([r.acc for r in h]),
                                           "n_unique_base": len(b), "n_unique_htcl": len(unique(h))}
    return data


def ribbon(xa: float, xb: float, lo_a: float, hi_a: float, lo_b: float, hi_b: float) -> str:
    """SVG path of a band whose edges ease (cubic S-curves) from [lo_a, hi_a] at xa to [lo_b, hi_b] at xb.

    The edge on the side the band moves toward turns early and the other turns late, so the band fills the
    space between the two pills. Two edges easing in step would leave a hairline wherever a short pill
    jumps far (the visible thickness of a steep band is its vertical thickness times cos of the slope).
    """
    d = xb - xa
    early, late = (xa + 0.05 * d, xa + 0.5 * d), (xa + 0.5 * d, xa + 0.95 * d)  # control-point x of each edge
    up = (lo_b + hi_b) >= (lo_a + hi_a)
    (l1, l2), (h1, h2) = (late, early) if up else (early, late)
    return (f"M {xa},{lo_a} C {l1},{lo_a} {l2},{lo_b} {xb},{lo_b} L {xb},{hi_b} "
            f"C {h2},{hi_b} {h1},{hi_a} {xa},{hi_a} Z")


def stats(cell: dict) -> dict:
    """Mean and sample std (ddof=1) of each condition."""
    b, o = cell["base"], cell["htcl"]
    return {"base": {"mean": float(b.mean()), "sd": float(b.std(ddof=1))},
            "htcl": {"mean": float(o.mean()), "sd": float(o.std(ddof=1))},
            "mean_gain": float(o.mean() - b.mean()), "n_orders": int(len(b)),
            "n_unique_htcl": int(cell.get("n_unique_htcl", 0))}


def pill(x: float, lo: float, hi: float, hw: float, ry: float) -> str:
    """SVG path of a narrow vertical pill (rounded ends) from lo to hi; hw, ry: half-width and end radius."""
    ry = min(ry, (hi - lo) / 2)
    a, b = x - hw, x + hw
    return (f"M {a},{lo + ry} L {a},{hi - ry} Q {a},{hi} {x},{hi} Q {b},{hi} {b},{hi - ry} "
            f"L {b},{lo + ry} Q {b},{lo} {x},{lo} Q {a},{lo} {a},{lo + ry} Z")


def column(x: float, h: float, hw: float, ry: float) -> str:
    """SVG path of a bar from 0 to h with a rounded top, the lower half of a pill."""
    ry = min(ry, h)
    a, b = x - hw, x + hw
    return f"M {a},0 L {a},{h - ry} Q {a},{h} {x},{h} Q {b},{h} {b},{h - ry} L {b},0 Z"


def draw_method(fig: go.Figure, r: int, col: int, x: float, cell: dict, s: dict,
                px: tuple[float, float, float], strip: bool = True, dot_px: float = DOT_PX) -> None:
    """Accuracy panel: shadow, pills (mean +/- std) with order dots inside and a mean line. Strip: std columns."""
    px_x, px_y, px_s = px
    hw, ry = PILL_PX / px_x, PILL_PX / px_y
    xb, xo = x - HALF, x + HALF
    (mb, sb), (mo, so) = (s["base"]["mean"], s["base"]["sd"]), (s["htcl"]["mean"], s["htcl"]["sd"])
    # shadow meets each pill where its rounded end begins, but never thinner than SHADOW_MIN_PX
    hb = max(sb - min(ry, sb), SHADOW_MIN_PX / px_y)
    ho = max(so - min(ry, so), SHADOW_MIN_PX / px_y)
    fig.add_shape(type="path", path=ribbon(xb + hw, xo - hw, mb - hb, mb + hb, mo - ho, mo + ho), row=r, col=col,
                  fillcolor=hex_to_rgba(AC["text_faint"], 0.32), line=dict(width=0), layer="below")
    for xc, v, mu, sd, c in ((xb, cell["base"], mb, sb, C_BASE), (xo, cell["htcl"], mo, so, C_OURS)):
        fig.add_shape(type="path", path=pill(xc, mu - sd, mu + sd, hw, ry), row=r, col=col,
                      fillcolor=hex_to_rgba(c, 0.30), line=dict(color=c, width=0.9))
        # order dots inside the pill; translucent, so tied orders (several orders, one accuracy) print darker
        fig.add_trace(go.Scatter(x=[xc] * len(v), y=v, mode="markers",
                                 hoverinfo="skip", cliponaxis=False,
                                 marker=dict(color=hex_to_rgba(c, DOT_ALPHA), size=dot_px, line=dict(width=0))),
                      row=r, col=col)
        fig.add_shape(type="line", x0=xc - hw, x1=xc + hw, y0=mu, y1=mu, row=r, col=col,
                      line=dict(color=DARK[c], width=MEAN_W))
        # std column: same width, tint, outline and end radius as the pill above it
        if strip:
            fig.add_shape(type="path", path=column(xc, sd, hw, PILL_PX / px_s), row=r + 1, col=col,
                          fillcolor=hex_to_rgba(c, 0.30), line=dict(color=c, width=0.9))


def legend(fig: go.Figure, width: int = WIDTH, height: int = HEIGHT, margin: dict = MARGIN,
           size: float = S_SMALL, keys: tuple = (0, 1, 2, 3, 4), above_px: float = 30, gap: float = 22) -> None:
    """Key above the panels, drawn with the same marks as the plot (no Unicode glyphs, no fallback fonts).

    keys picks which of the five entries to draw (baseline, + HTCL, mean +/- std, task orders, change)."""
    wp, hp = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    X, Y = (lambda v: v / wp), (lambda v: v / hp)  # px -> paper units
    yc = 1 + Y(above_px)                              # key centre line, px above the plot area
    fonts = {False: ImageFont.truetype(HELVETICA, 100, index=0), True: ImageFont.truetype(HELVETICA, 100, index=1)}
    text_w = lambda t, bold: fonts[bold].getlength(t) * size / 100  # noqa: E731  measured advance, px

    def pill_glyph(x0: float, c: str, fill_alpha: float = 0.30) -> None:
        h, w = 6.0, PILL_PX
        fig.add_shape(type="path", xref="paper", yref="paper", fillcolor=hex_to_rgba(c, fill_alpha),
                      line=dict(color=c, width=0.9),
                      path=pill(X(x0 + w), yc - Y(h), yc + Y(h), X(w), Y(w)))
        fig.add_shape(type="line", xref="paper", yref="paper", x0=X(x0), x1=X(x0 + 2 * w), y0=yc, y1=yc,
                      line=dict(color=DARK.get(c, AC["text_primary"]), width=MEAN_W))

    def dots_glyph(x0: float) -> None:
        for k, c in enumerate((C_BASE, C_OURS)):
            cx, rd = x0 + 2 + k * 5.5, DOT_PX / 2
            fig.add_shape(type="circle", xref="paper", yref="paper", fillcolor=hex_to_rgba(c, DOT_ALPHA),
                          line=dict(width=0), x0=X(cx - rd), x1=X(cx + rd), y0=yc - Y(rd), y1=yc + Y(rd))

    def shadow_glyph(x0: float) -> None:
        fig.add_shape(type="path", xref="paper", yref="paper", fillcolor=hex_to_rgba(AC["text_faint"], 0.45),
                      line=dict(width=0), path=ribbon(X(x0), X(x0 + 16), yc - Y(6), yc + Y(1), yc - Y(1), yc + Y(6)))

    items = [(pill_glyph, (C_BASE,), 8, "baseline", False),
             (pill_glyph, (C_OURS,), 8, "baseline + HTCL", True),
             (pill_glyph, (AC["text_muted"], 0.15), 8, "mean ± 1 std", False),
             (lambda x0: dots_glyph(x0), (), 11, "task orders", False),
             (lambda x0: shadow_glyph(x0), (), 16, "change with HTCL", False)]
    items = [items[k] for k in keys]
    widths = [g + 4 + text_w(t, bold) for _, _, g, t, bold in items]
    x = (wp - (sum(widths) + gap * (len(items) - 1))) / 2
    for (draw, args, g, text, bold), w in zip(items, widths):
        draw(x, *args)
        fig.add_annotation(x=X(x + g + 4), y=yc, xref="paper", yref="paper", xanchor="left", yanchor="middle",
                           showarrow=False, text=f"<b>{text}</b>" if bold else text,
                           font=dict(size=size, color=AC["text_primary"] if bold else AC["text_muted"]))
        x += w + gap


def families(fig: go.Figure, dom_x: tuple[float, float], y_strip: float, present: list, plot_h: float,
             size: float = S_SMALL, below_px: float = FAMILY_PX) -> None:
    """Under the method names: a thin bracket over each run of methods from one family, its name beneath."""
    to_x = lambda v: dom_x[0] + (v - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * (dom_x[1] - dom_x[0])  # noqa: E731
    y = y_strip - below_px / plot_h
    tick = 3 / plot_h                                 # bracket ends turn up toward the method names
    runs: list[list] = []
    for x, m, _ in present:                           # METHODS is ordered by family, so runs are contiguous
        if runs and runs[-1][0] == FAMILY[m]:
            runs[-1][2] = x
        else:
            runs.append([FAMILY[m], x, x])
    for name, first, last in runs:
        x0, x1 = to_x(first - 0.42), to_x(last + 0.42)
        fig.add_shape(type="path", xref="paper", yref="paper", line=dict(color=AC["text_faint"], width=0.8),
                      path=f"M {x0},{y + tick} L {x0},{y} L {x1},{y} L {x1},{y + tick}")
        fig.add_annotation(x=(x0 + x1) / 2, y=y, xref="paper", yref="paper", xanchor="center", yanchor="top",
                           yshift=-1, showarrow=False, text=name,
                           font=dict(size=size, color=AC["text_muted"]))


def figure(data: dict) -> tuple[go.Figure, dict]:
    """2 x 2 datasets; each has an accuracy panel on its own axis and a std strip underneath."""
    fig = make_subplots(rows=4, cols=2, horizontal_spacing=0.085, vertical_spacing=0.02)
    plot_w = (WIDTH - MARGIN["l"] - MARGIN["r"]) * (1 - 0.085) / 2
    plot_h = HEIGHT - MARGIN["t"] - MARGIN["b"]
    summary: dict = {}
    for i, (key, label, tasks) in enumerate(DATASETS):
        prow, col = i // 2 + 1, i % 2 + 1
        r = 2 * prow - 1                      # accuracy row; r + 1 is its std strip
        (acc_dom, std_dom) = DOMAINS[prow]
        cells = data[key]
        # equal spacing everywhere: a panel missing a method centres its columns instead of leaving a hole
        names = [(m, name) for m, name in METHODS if m in cells]
        shift = (len(METHODS) - len(names)) / 2
        present = [(i + shift, m, name) for i, (m, name) in enumerate(names)]
        summary[key] = {m: stats(cells[m]) for _, m, _ in present}
        # accuracy range covers every order and every pill end
        ends = [(st[c]["mean"] - st[c]["sd"], st[c]["mean"] + st[c]["sd"]) for st in summary[key].values()
                for c in ("base", "htcl")]
        lo = min([min(cells[m]["base"].min(), cells[m]["htcl"].min()) for _, m, _ in present] + [e[0] for e in ends])
        hi = max([max(cells[m]["base"].max(), cells[m]["htcl"].max()) for _, m, _ in present] + [e[1] for e in ends])
        y0, y1 = lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06
        smax = max(max(st["base"]["sd"], st["htcl"]["sd"]) for st in summary[key].values())
        top = next(t for t in STD_TOPS if t >= smax * 1.02)  # every strip fills about the same share
        px = (plot_w / (X_RANGE[1] - X_RANGE[0]), plot_h * (acc_dom[1] - acc_dom[0]) / (y1 - y0),
              plot_h * (std_dom[1] - std_dom[0]) / (top * 1.08))
        for x, m, _ in present:
            draw_method(fig, r, col, x, cells[m], summary[key][m], px)

        span = y1 - y0
        fig.update_yaxes(domain=list(acc_dom), range=[y0, y1], dtick=2 if span < 14 else 5 if span < 35 else 10,
                         showgrid=True, gridcolor=AC["grid"], gridwidth=0.6, zeroline=False, showline=True,
                         linecolor=AC["axis"], linewidth=0.8, ticks="outside", ticklen=2, tickcolor=AC["axis"],
                         tickfont=dict(size=S_TICK, color=AC["text_muted"]),
                         title=dict(text="Final accuracy (%)" if col == 1 else "", font=dict(size=S_LAB), standoff=2),
                         row=r, col=col)
        fig.update_yaxes(domain=list(std_dom), range=[0, top * 1.08], tickvals=[0, top / 2, top],
                         ticktext=["0", "", f"{top:g}"], showgrid=True,
                         gridcolor=AC["bg"], gridwidth=0.6, zeroline=False, showline=True, linecolor=AC["axis"],
                         linewidth=0.8, ticks="outside", ticklen=2, tickcolor=AC["axis"],
                         tickfont=dict(size=S_TICK, color=AC["text_muted"]),
                         title=dict(text="Std (pp)" if col == 1 else "", font=dict(size=S_LAB), standoff=2),
                         row=r + 1, col=col)
        for rr, show in ((r, False), (r + 1, True)):
            fig.update_xaxes(range=X_RANGE, tickvals=[x for x, _, _ in present],
                             ticktext=[n for _, _, n in present], showticklabels=show, ticks="", showgrid=False,
                             tickangle=0, zeroline=False, showline=False,
                             tickfont=dict(size=8 * PT, color=AC["text_primary"]),
                             row=rr, col=col)
        n = max(s["n_orders"] for s in summary[key].values())
        dom_x = fig.get_subplot(r, col).xaxis.domain
        fig.add_shape(type="rect", xref="paper", yref="paper", x0=dom_x[0], x1=dom_x[1], y0=std_dom[0],
                      y1=std_dom[1], fillcolor=STRIP_BG, line=dict(width=0), layer="below")
        families(fig, dom_x, std_dom[0], present, plot_h)
        fig.add_annotation(x=dom_x[0], y=acc_dom[1], xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           yshift=3, showarrow=False, font=dict(size=S_LAB, color=AC["text_primary"]),
                           text=f"<b>{label}</b>  <span style='color:{AC['text_muted']};font-size:{S_SMALL}px'>"
                                f"{tasks} tasks · {n} task orders</span>")
    legend(fig)
    fig.update_layout(showlegend=False, margin=MARGIN, plot_bgcolor=AC["bg"], paper_bgcolor=AC["bg"], bargap=0,
                      font=dict(family=FONT_UI, size=S_TICK, color=AC["text_primary"]))
    return fig, summary


# Single-column page-1 version: one benchmark, no std strip (the pill height already is the std).
SINGLE_KEY = "20ng"
S1_W, S1_H = W_SINGLE_COL, 192
S1_MARGIN = dict(l=38, r=4, t=17, b=41)
S1_LAB, S1_TICK = 8 * PT, 7.5 * PT


def figure_single(data: dict, key: str = SINGLE_KEY) -> tuple[go.Figure, dict]:
    """One accuracy panel at IEEE column width: every method, baseline beside baseline + HTCL."""
    fig = make_subplots(rows=1, cols=1)
    plot_w = S1_W - S1_MARGIN["l"] - S1_MARGIN["r"]
    plot_h = S1_H - S1_MARGIN["t"] - S1_MARGIN["b"]
    cells = data[key]
    present = [(i, m, name) for i, (m, name) in enumerate(METHODS) if m in cells]
    summary = {m: stats(cells[m]) for _, m, _ in present}
    lo = min(min(cells[m]["base"].min(), cells[m]["htcl"].min()) for _, m, _ in present)
    hi = max(max(cells[m]["base"].max(), cells[m]["htcl"].max()) for _, m, _ in present)
    y0, y1 = lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05
    y0 = min(y0, np.floor(lo / 10) * 10)             # the axis starts on a labelled tick
    px = (plot_w / (X_RANGE[1] - X_RANGE[0]), plot_h / (y1 - y0), 1.0)
    for x, m, _ in present:
        draw_method(fig, 1, 1, x, cells[m], summary[m], px, strip=False, dot_px=3.4)
    fig.update_yaxes(range=[y0, y1], dtick=10, showgrid=True, gridcolor=AC["grid"], gridwidth=0.6, zeroline=False,
                     showline=True, linecolor=AC["axis"], linewidth=0.8, ticks="outside", ticklen=2,
                     tickcolor=AC["axis"], tickfont=dict(size=S1_TICK, color=AC["text_muted"]),
                     title=dict(text="Final accuracy (%)", font=dict(size=S1_LAB), standoff=2))
    fig.update_xaxes(range=X_RANGE, tickvals=[x for x, _, _ in present], ticktext=[n for _, _, n in present],
                     ticks="", showgrid=False, tickangle=0, zeroline=False, showline=False,
                     tickfont=dict(size=S1_LAB, color=AC["text_primary"]))
    families(fig, fig.get_subplot(1, 1).xaxis.domain, 0.0, present, plot_h, size=S1_LAB, below_px=19)
    legend(fig, S1_W, S1_H, S1_MARGIN, size=S1_LAB, keys=(0, 1, 3), above_px=11, gap=14)
    fig.update_layout(showlegend=False, margin=S1_MARGIN, plot_bgcolor=AC["bg"], paper_bgcolor=AC["bg"],
                      font=dict(family=FONT_UI, size=S1_TICK, color=AC["text_primary"]))
    return fig, summary


def main() -> None:
    """Load, draw, export PNG/SVG/PDF, register."""
    install_template()
    data = load()
    one, _ = figure_single(data)
    single = export_figure(one, OUT / "storyline_single", S1_W, S1_H, label="single column (Fig. 1)")
    one.write_image(OUT / "storyline_single.pdf", width=S1_W, height=S1_H)
    fig, summary = figure(data)
    variant = export_figure(fig, OUT / "storyline", WIDTH, HEIGHT, label="full")
    fig.write_image(OUT / "storyline.pdf", width=WIDTH, height=HEIGHT)
    (OUT / "storyline_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    append_manifest_entry(
        REPO / "report" / "manifest.json", id="storyline", group="intro", group_title="Introduction",
        title="Task order changes the learner; HTCL lifts it",
        caption="Six learners on four datasets over many task orders, baseline vs baseline + HTCL: mean ± std.",
        details="One paper-wide training seed; HTCL k=2, L=2. HTCL is identical for orders that differ only by "
                "swaps inside a window (n_unique_htcl in storyline_stats.json).",
        variants=[single, variant], dataset="SplitMNIST, Cora, 20NG, CIFAR-100", model="per dataset")
    print(OUT / "storyline.png")


if __name__ == "__main__":
    main()
