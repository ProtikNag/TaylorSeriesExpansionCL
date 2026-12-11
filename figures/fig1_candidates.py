"""Two candidate designs for the single-column intro Fig. 1 (20 Newsgroups, E1 runs).

A ("plane"): each method is an arrow in the (std across orders, mean accuracy) plane, from the baseline to
the baseline + HTCL. Up and to the left is better, so both effects read off one mark.
B ("ranges"): one row pair per method; a line from the worst to the best task order with the orders as dots
and the mean as a tick, and the std printed beside each row in the row's colour.

    python figures/fig1_candidates.py

Writes report/figures/fig1_candidates/fig1_{plane,ranges}.{png,svg,pdf}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "report"))
sys.path.insert(0, str(REPO / "figures"))

from acviz import (AC, FONT_UI, W_SINGLE_COL, append_manifest_entry, export_figure, hex_to_rgba,  # noqa: E402
                   install_template)
from storyline import METHODS, PT, load  # noqa: E402

OUT = REPO / "report" / "figures" / "fig1_candidates"
KEY = "20ng"
C_BASE, C_OURS = AC["amber"], AC["blue"]
DARK_BASE, DARK_OURS = AC["sienna"], "#1E3A8A"
S_LAB, S_TICK = 8 * PT, 7.5 * PT
BAND = "#F1F3F5"                                     # method band (same grey as the old std strip)
RANGES_DROP: set = set()                             # methods left out of candidate B (none)


def axis_style(title: str) -> dict:
    """Tufte spine axis: line, outside ticks, muted tick labels."""
    return dict(showline=True, linecolor=AC["axis"], linewidth=0.8, ticks="outside", ticklen=2,
                tickcolor=AC["axis"], zeroline=False, tickfont=dict(size=S_TICK, color=AC["text_muted"]),
                title=dict(text=title, font=dict(size=S_LAB, color=AC["text_primary"]), standoff=3))


def mark_legend(fig: go.Figure, w: int, h: int, margin: dict, items: list, gap: float = 12,
                center: float = 0.5) -> None:
    """Centred one-row key above the plot, drawn with shapes (no Unicode glyphs). items: (kind, colour, text)."""
    from PIL import ImageFont
    from storyline import HELVETICA
    fonts = {False: ImageFont.truetype(HELVETICA, 100, index=0), True: ImageFont.truetype(HELVETICA, 100, index=1)}
    wp, hp = w - margin["l"] - margin["r"], h - margin["t"] - margin["b"]
    X, Y = (lambda v: v / wp), (lambda v: v / hp)
    yc = 1 + Y(margin["t"] / 2 + 1)
    glyph = 12
    sizes = [glyph + 4 + fonts["<b>" in t].getlength(t.replace("<b>", "").replace("</b>", "")) * S_LAB / 100
             for _, _, t in items]
    x = center * wp - (sum(sizes) + gap * (len(items) - 1)) / 2
    for (kind, c, text), size in zip(items, sizes):
        if kind == "range":
            fig.add_shape(type="line", xref="paper", yref="paper", line=dict(color=hex_to_rgba(c, 0.45), width=2.2),
                          x0=X(x), x1=X(x + glyph), y0=yc, y1=yc)
            r = 2.1
            fig.add_shape(type="circle", xref="paper", yref="paper", fillcolor=hex_to_rgba(c, 0.75),
                          line=dict(width=0), x0=X(x + glyph / 2 - r), x1=X(x + glyph / 2 + r),
                          y0=yc - Y(r), y1=yc + Y(r))
        elif kind == "tick":
            fig.add_shape(type="line", xref="paper", yref="paper", line=dict(color=c, width=2.2),
                          x0=X(x + glyph / 2), x1=X(x + glyph / 2), y0=yc - Y(3.75), y1=yc + Y(3.75))
        elif kind == "dot":
            r = 3.0
            fig.add_shape(type="circle", xref="paper", yref="paper", fillcolor=c, line=dict(width=0),
                          x0=X(x + glyph / 2 - r), x1=X(x + glyph / 2 + r), y0=yc - Y(r), y1=yc + Y(r))
        else:
            fig.add_shape(type="line", xref="paper", yref="paper", line=dict(color=c, width=1.2),
                          x0=X(x), x1=X(x + glyph), y0=yc, y1=yc)
        fig.add_annotation(x=X(x + glyph + 4), y=yc, xref="paper", yref="paper", xanchor="left", yanchor="middle",
                           showarrow=False, text=text, font=dict(size=S_LAB, color=AC["text_primary"]))
        x += size + gap


def plane(cells: dict) -> tuple[go.Figure, int, int]:
    """Candidate A: arrows from (std, mean) of the baseline to that of baseline + HTCL."""
    w, h = W_SINGLE_COL, 228
    fig = go.Figure()
    # the better corner: a soft tint where low spread meets high accuracy
    fig.add_shape(type="rect", x0=0, x1=2, y0=74, y1=79, fillcolor="#EFF6FF", line=dict(width=0), layer="below")
    pts = {}
    for m, name in METHODS:
        b, o = cells[m]["base"], cells[m]["htcl"]
        pts[m] = (b.std(ddof=1), b.mean(), o.std(ddof=1), o.mean(), name)
    for m, (sb, mb, so, mo, name) in pts.items():
        fig.add_annotation(x=so, y=mo, ax=sb, ay=mb, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=0.9, arrowwidth=1.3, standoff=4, startstandoff=4,
                           arrowcolor=hex_to_rgba(AC["axis"], 0.7))
    fig.add_trace(go.Scatter(x=[p[0] for p in pts.values()], y=[p[1] for p in pts.values()], mode="markers",
                             name="baseline", marker=dict(size=7, color=hex_to_rgba(C_BASE, 0.25),
                                                          line=dict(color=C_BASE, width=1.3))))
    fig.add_trace(go.Scatter(x=[p[2] for p in pts.values()], y=[p[3] for p in pts.values()], mode="markers",
                             name="<b>baseline + HTCL</b>", marker=dict(size=7, color=C_OURS,
                                                                        line=dict(color=DARK_OURS, width=0.8))))
    # method names beside the baseline marker; offsets keep close neighbours apart
    shift = {"er": (8, 0, "left"), "ser": (7, -6, "left"), "der": (8, 0, "left"), "icarl": (-7, -4, "right"),
             "dualnet": (-7, 0, "right"), "ewc": (8, 2, "left"), "sr": (-7, 0, "right")}
    for m, (sb, mb, _, _, name) in pts.items():
        dx, dy, anchor = shift[m]
        fig.add_annotation(x=sb, y=mb, xref="x", yref="y", text=name, showarrow=False, xanchor=anchor,
                           xshift=dx, yshift=dy, font=dict(size=S_LAB, color=AC["text_primary"]))
    # direction key in the empty lower-left corner: an arrow toward the low-spread, high-accuracy corner
    fig.add_annotation(x=0.35, y=68.6, ax=1.45, ay=65.2, xref="x", yref="y", axref="x", ayref="y", text="",
                       showarrow=True, arrowhead=2, arrowsize=0.9, arrowwidth=1.2, arrowcolor=C_OURS)
    fig.add_annotation(x=1.5, y=65.2, xref="x", yref="y", text="better", showarrow=False, xanchor="left",
                       yanchor="middle", font=dict(size=S_LAB, color=C_OURS))
    fig.update_xaxes(range=[0, 9], dtick=2, showgrid=False, **axis_style("Std across task orders (pp)"))
    fig.update_yaxes(range=[62, 79], dtick=4, showgrid=True, gridcolor=AC["grid"], gridwidth=0.6,
                     **axis_style("Mean final accuracy (%)"))
    fig.update_layout(margin=dict(l=40, r=6, t=18, b=30), showlegend=True,
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=1.0, yanchor="bottom",
                                  font=dict(size=S_LAB, color=AC["text_primary"]), itemwidth=30,
                                  bgcolor="rgba(0,0,0,0)"))
    return fig, w, h


def ranges(cells: dict) -> tuple[go.Figure, int, int]:
    """Candidate B: per method, worst-to-best order line with order dots and a mean tick; std beside it."""
    methods = [(m, n) for m, n in METHODS if m not in RANGES_DROP]
    w, h = W_SINGLE_COL, 88 + 26 * len(methods)      # fixed px per method, so the pair spacing never changes
    fig = go.Figure()
    gap, pair = 1.0, 0.36                            # method pitch; the pair sits tight, methods far apart
    ys = {}
    margin = dict(l=48, r=4, t=18, b=36)
    left = -(margin["l"] - 2) / (w - margin["l"] - margin["r"])  # band starts under the method name
    for i, (m, _) in enumerate(methods):
        yc = -i * gap
        ys[m] = yc
        # one soft band per method holds its baseline and HTCL rows (and their std) together
        fig.add_shape(type="rect", xref="paper", yref="y", x0=left, x1=1.0, y0=yc - 0.41, y1=yc + 0.41,
                      fillcolor=BAND, line=dict(width=0), layer="below")
        for v, c, dark, dy in ((cells[m]["base"], C_BASE, DARK_BASE, pair / 2),
                               (cells[m]["htcl"], C_OURS, DARK_OURS, -pair / 2)):
            y = yc + dy
            fig.add_shape(type="line", x0=v.min(), x1=v.max(), y0=y, y1=y, line=dict(color=c, width=2.2),
                          opacity=0.45, layer="below")
            fig.add_trace(go.Scatter(x=v, y=[y] * len(v), mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(size=4.2, color=hex_to_rgba(c, 0.55), line=dict(width=0))))
            fig.add_trace(go.Scatter(x=[v.mean()], y=[y], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="line-ns", size=7.5, line=dict(color=dark, width=2.2))))
            # std in the row's colour, in a column at the right edge
            fig.add_annotation(x=1.0, y=y, xref="paper", yref="y", xanchor="right", showarrow=False,
                               text=f"{v.std(ddof=1):.1f}", font=dict(size=S_TICK, color=dark))
    fig.add_annotation(x=1.0, y=1.0, xref="paper", yref="paper", xanchor="right", yanchor="bottom", yshift=1,
                       showarrow=False, text="Std", font=dict(size=S_LAB, color=AC["text_primary"]))
    fig.update_xaxes(range=[40, 80], dtick=10, showgrid=True, gridcolor=AC["grid"], gridwidth=0.6,
                     domain=[0, 0.86], **axis_style("Final accuracy (%)"))
    fig.update_yaxes(range=[-(len(methods) - 1) * gap - 0.45, 0.45], tickvals=list(ys.values()),
                     ticktext=[n for _, n in methods], showgrid=False, showline=False, ticks="",
                     tickfont=dict(size=S_LAB, color=AC["text_primary"]), zeroline=False)
    fig.update_layout(margin=margin, showlegend=False)
    mark_legend(fig, w, h, margin, [("range", C_BASE, "baseline"), ("range", C_OURS, "<b>baseline + HTCL</b>"),
                                    ("tick", AC["text_muted"], "mean")], center=0.43)
    return fig, w, h


def funnel(cells: dict) -> tuple[go.Figure, int, int]:
    """Candidate C: per method, each task order flows from its baseline accuracy to its HTCL accuracy.

    The flows are S-curves (smoothstep), so a wide fan on the left closing to a tight bundle on the right is
    the std falling, and the bundle sitting higher is the mean rising. Std is printed under each end."""
    w, h = W_SINGLE_COL, 232
    fig = go.Figure()
    pitch, n_pts = 1.55, 24                           # x-units per method slot; samples along each flow
    t = np.linspace(0, 1, n_pts)
    ease = t * t * (3 - 2 * t)                        # smoothstep: flat at both ends
    for i, (m, name) in enumerate(METHODS):
        x0 = i * pitch
        b, o = cells[m]["base"], cells[m]["htcl"]
        xs, ys = [], []
        for vb, vo in zip(b, o):                      # one flow per task order, paired by order
            xs += list(x0 + t) + [None]
            ys += list(vb + (vo - vb) * ease) + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=hex_to_rgba(AC["axis"], 0.22), width=0.8)))
        fig.add_trace(go.Scatter(x=list(x0 + t), y=list(b.mean() + (o.mean() - b.mean()) * ease), mode="lines",
                                 hoverinfo="skip", showlegend=False, line=dict(color=AC["text_primary"], width=1.6)))
        for xe, v, c in ((x0, b, C_BASE), (x0 + 1, o, C_OURS)):
            fig.add_trace(go.Scatter(x=[xe] * len(v), y=v, mode="markers", hoverinfo="skip", showlegend=False,
                                     cliponaxis=False, marker=dict(size=3.6, color=hex_to_rgba(c, 0.75),
                                                                   line=dict(width=0))))
        for xe, v, dark in ((x0 + 0.12, b, DARK_BASE), (x0 + 0.88, o, DARK_OURS)):
            fig.add_annotation(x=xe, y=0, xref="x", yref="paper", yanchor="top", yshift=-17, showarrow=False,
                               text=f"{v.std(ddof=1):.1f}", font=dict(size=S_TICK, color=dark))
    fig.add_annotation(x=0, y=0, xref="paper", yref="paper", xanchor="right", yanchor="top", yshift=-17,
                       xshift=-4, showarrow=False, text="Std", font=dict(size=S_TICK, color=AC["text_primary"]))
    fig.update_xaxes(range=[-0.25, (len(METHODS) - 1) * pitch + 1.25], showgrid=False, showline=False, ticks="",
                     zeroline=False, tickvals=[i * pitch + 0.5 for i in range(len(METHODS))],
                     ticktext=[n for _, n in METHODS], tickfont=dict(size=S_LAB, color=AC["text_primary"]))
    fig.update_yaxes(range=[40, 80.5], dtick=10, showgrid=True, gridcolor=AC["grid"], gridwidth=0.6,
                     **axis_style("Final accuracy (%)"))
    margin = dict(l=40, r=4, t=16, b=34)
    fig.update_layout(margin=margin, showlegend=False)
    mark_legend(fig, w, h, margin, [("dot", C_BASE, "baseline"), ("dot", C_OURS, "<b>baseline + HTCL</b>"),
                                    ("line", hex_to_rgba(AC["axis"], 0.5), "one task order")])
    return fig, w, h


def main() -> None:
    """Draw both candidates and export PNG/SVG/PDF."""
    install_template()
    cells = load()[KEY]
    for name, make in (("plane", plane), ("ranges", ranges), ("funnel", funnel)):
        fig, w, h = make(cells)
        fig.update_layout(plot_bgcolor=AC["bg"], paper_bgcolor=AC["bg"],
                          font=dict(family=FONT_UI, size=S_TICK, color=AC["text_primary"]))
        variant = export_figure(fig, OUT / f"fig1_{name}", w, h, label=name)
        fig.write_image(OUT / f"fig1_{name}.pdf", width=w, height=h)
        print(OUT / f"fig1_{name}.png")
        if name == "ranges":                         # the design the paper uses as Fig. 1
            append_manifest_entry(
                REPO / "report" / "manifest.json", id="fig1_ranges", group="intro", group_title="Introduction",
                title="Fig. 1: task order moves the learner; HTCL lifts the mean and shrinks the spread",
                caption="20 Newsgroups, 7 base learners, 20 task orders: worst-to-best order line, order dots, "
                        "mean tick, std per row; baseline vs baseline + HTCL.",
                details="E1 runs, one paper-wide training seed; HTCL k=2, L=2, expanded onto every order.",
                variants=[variant], dataset="20 Newsgroups", model="per dataset")


if __name__ == "__main__":
    main()
