"""Recover the data behind the old Appendix E figures from their vector PDFs.

    .venv/bin/python figures/digitize_appendix_e.py

The original plotting code of these motivation experiments (EWC, ER, BCL and MER on image, text, graph and sine
sequences, 50 task orders each) is not in this repository. Their PDFs are matplotlib vector files, so every box,
whisker, median and bar is a path with exact page coordinates. This script maps those coordinates to data units
with the axis tick marks and their labels, and writes report/figures/appendix_e/appendix_e_data.json, from which
figures/appendix_e.py redraws the figures. Values are exact up to the precision of the PDF coordinates.

The original PDFs were removed from paper/figures once redrawn; when a file is missing it is read from git
history (commit SOURCE_REV, where it last existed).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "paper" / "figures"
SOURCE_REV = "fc50767d"                             # last commit holding the original PDFs
OUT = REPO / "report" / "figures" / "appendix_e" / "appendix_e_data.json"
METHODS = {"ewc": "EWC", "mr": "ER", "bcl": "BCL", "mer": "MER"}     # "MR" in the old files is ER
DOMAINS = ["image", "text", "graph", "sine"]


def open_pdf(path: Path):
    """Open a source PDF from disk, or from git history if it has been removed from the tree."""
    if path.exists():
        return pymupdf.open(path)
    blob = subprocess.run(["git", "show", f"{SOURCE_REV}:{path.relative_to(REPO)}"], cwd=REPO, check=True,
                          capture_output=True).stdout
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.write(blob)
    tmp.close()
    return pymupdf.open(tmp.name)


def y_axis(page) -> tuple[float, float]:
    """Slope and intercept mapping page y to data y, from the y tick marks and their numeric labels."""
    ticks = sorted({round(it[1].y, 2) for d in page.get_drawings() for it in d["items"]
                    if it[0] == "l" and abs(it[1].y - it[2].y) < 1e-6 and abs(it[1].x - it[2].x) < 5})
    labels = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                try:
                    labels.append((float(span["text"]), (span["bbox"][1] + span["bbox"][3]) / 2))
                except ValueError:
                    pass
    pairs = [(v, min(ticks, key=lambda t: abs(t - yc))) for v, yc in labels]
    vals, ys = np.array(pairs).T
    slope, intercept = np.polyfit(ys, vals, 1)
    return slope, intercept


def boxes(path: Path) -> list[dict]:
    """Five-number summary of every box in one box-plot PDF, left to right."""
    page = open_pdf(path)[0]
    slope, icpt = y_axis(page)
    to_data = lambda y: float(slope * y + icpt)  # noqa: E731
    draws = page.get_drawings()
    out = []
    for d in draws:
        fill = d.get("fill")
        if not fill or d["type"] != "f" or fill == (1.0, 1.0, 1.0):
            continue
        pts = np.array([[q.x, q.y] for it in d["items"] for q in it[1:3]])
        x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
        cx = (x0 + x1) / 2
        # Whisker ends: the farthest y of thin vertical lines at the box centre; median: a horizontal line
        # spanning the box width strictly inside it.
        vert, horiz = [], []
        for e in draws:
            if e["type"] != "s":
                continue
            for it in e["items"]:
                if it[0] != "l":
                    continue
                a, b = it[1], it[2]
                if abs(a.x - cx) < 1 and abs(b.x - cx) < 1:
                    vert += [a.y, b.y]
                if abs(a.y - b.y) < 1e-6 and abs(min(a.x, b.x) - x0) < 1 and abs(max(a.x, b.x) - x1) < 1:
                    horiz.append(a.y)
        inside = [y for y in horiz if y0 + 0.5 < y < y1 - 0.5]
        med = inside[0] if inside else (y0 + y1) / 2
        out.append({"x": float(cx), "whislo": to_data(max(vert)), "q1": to_data(y1), "med": to_data(med),
                    "q3": to_data(y0), "whishi": to_data(min(vert))})
    return sorted(out, key=lambda b: b["x"])


def bars(path: Path) -> dict:
    """Average forgetting per (domain, method) from the bar chart; legend order: BCL, EWC, MER, ER ("MR")."""
    page = open_pdf(path)[0]
    slope, icpt = y_axis(page)
    rects = [(d["rect"], tuple(round(c, 3) for c in d["fill"])) for d in page.get_drawings()
             if d.get("fill") and d["fill"] not in ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
             and any(it[0] == "re" for it in d["items"])]
    legend_x = max(r.x0 for r, _ in rects)
    legend = sorted([(r.y0, c) for r, c in rects if r.x0 == legend_x])          # top to bottom
    names = dict(zip([c for _, c in legend], ["BCL", "EWC", "MER", "ER"]))
    data_bars = sorted([(r, c) for r, c in rects if r.x0 < legend_x], key=lambda rc: rc[0].x0)
    out: dict = {}
    for r, c in data_bars:
        out.setdefault(names[c], []).append(float(slope * r.y0 + icpt) - float(slope * r.y1 + icpt))
    return {"domains": ["image", "text", "graph", "sine"], "tasks": [5, 7, 10, 10], "forgetting": out}


def main() -> None:
    """Digitize every Appendix E figure into one JSON file."""
    data = {"source": "digitized from the vector PDFs under paper/figures/box_plots and average_forgetting",
            "boxes": {}, "forgetting": bars(SRC / "average_forgetting" / "average_forgetting_across_domains.pdf")}
    for key, name in METHODS.items():
        for dom in DOMAINS:
            data["boxes"][f"{name}/{dom}"] = boxes(SRC / "box_plots" / f"{key}_{dom}.pdf")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))
    print("wrote", OUT)
    for k, v in data["boxes"].items():
        print(k, len(v), "boxes; first:", {kk: round(vv, 3) for kk, vv in v[0].items() if kk != "x"})
    print("bars:", {k: [round(h, 4) for h in v] for k, v in data["forgetting"]["forgetting"].items()})


if __name__ == "__main__":
    main()
