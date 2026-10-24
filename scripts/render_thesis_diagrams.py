"""Render the editable diagrams with large, print-readable labels.

The draw.io files are the source of geometry, labels, styles and connections.
PDF exports retain vector text; PNG exports are generated at 300 DPI.
Use --restyle once to apply the compact thesis layouts to the existing sources.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pymupdf
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "docs/diagrams"
PALETTE = {"amber": "#965500", "teal": "#08796F", "indigo": "#4941AF", "rose": "#AF1746"}
EDGE = "#334155"
GROUP = "#08798C"


def styles(value):
    return dict(item.split("=", 1) for item in value.split(";") if "=" in item)


def bounds(cell):
    g = cell.find("mxGeometry")
    return tuple(float(g.get(k, 0)) for k in ("x", "y", "width", "height"))


def restyle(name, geometry, labels, routes):
    path = DIAGRAMS / f"{name}.drawio"
    tree = ET.parse(path)
    graph = tree.find(".//mxGraphModel")
    graph.set("pageWidth", "432")
    graph.set("pageHeight", "594" if name == "teacher_pipeline" else "580")
    graph.set("dx", "432")
    graph.set("dy", graph.get("pageHeight"))
    cells = {c.get("id"): c for c in tree.findall(".//mxCell")}
    assert set(geometry) == {key for key, c in cells.items() if c.get("vertex")}
    assert set(routes) == {key for key, c in cells.items() if c.get("edge")}
    for key, box in geometry.items():
        c = cells[key]
        g = c.find("mxGeometry")
        for attr, val in zip(("x", "y", "width", "height"), box):
            g.set(attr, str(val))
        if key in labels:
            c.set("value", labels[key])
        if key.startswith("grp-"):
            c.set("style", f"rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 4;strokeColor={GROUP};strokeWidth=1.8;fillColor=none;fontColor={GROUP};fontFamily=Arial;fontSize=17;fontStyle=1;align=left;verticalAlign=top;spacingLeft=14;spacingTop=12;arcSize=8;")
            if key == "grp-retrieval":
                c.set("style", c.get("style").replace("spacingLeft=14", "spacingLeft=145"))
            elif key == "grp-filter":
                c.set("style", c.get("style").replace("spacingLeft=14", "spacingLeft=170"))
        else:
            previous = styles(c.get("style", ""))
            old_color = previous.get("fillColor", "").lower()
            family = {"#f59e0b": "amber", "#0d9488": "teal", "#6366f1": "indigo", "#e11d48": "rose"}.get(old_color)
            fill = PALETTE[family] if family else previous["fillColor"]
            c.set("style", f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=none;fontColor=#FFFFFF;fontFamily=Arial;fontStyle=1;fontSize=15;arcSize=16;")
    for key, route in routes.items():
        c = cells[key]
        source = bounds(cells[c.get("source")])
        target = bounds(cells[c.get("target")])
        sx, sy, sw, sh = source
        tx, ty, tw, th = target
        start, end = route[0], route[-1]
        dashed = name == "system_architecture" and key == "e4"
        style = f"edgeStyle=none;rounded=0;html=1;endArrow=block;endFill=1;strokeColor={EDGE};strokeWidth=2.2;exitX={(start[0]-sx)/sw};exitY={(start[1]-sy)/sh};entryX={(end[0]-tx)/tw};entryY={(end[1]-ty)/th};exitPerimeter=0;entryPerimeter=0;"
        if dashed:
            style += "dashed=1;dashPattern=5 3;"
        c.set("style", style)
        g = c.find("mxGeometry")
        for child in list(g):
            g.remove(child)
        if route[1:-1]:
            array = ET.SubElement(g, "Array", {"as": "points"})
            for x, y in route[1:-1]:
                ET.SubElement(array, "mxPoint", {"x": str(x), "y": str(y)})
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=False)


def apply_layouts():
    restyle("system_architecture", {
        "grp-retrieval": (10, 98, 412, 132), "grp-inference": (10, 244, 412, 218),
        "n-pdf": (24, 10, 164, 56), "n-query": (24, 280, 164, 56),
        "n-chunk": (20, 146, 122, 64), "n-embed": (155, 146, 122, 64),
        "n-search": (290, 146, 122, 64), "n-prompt": (220, 280, 192, 56),
        "n-mnn": (24, 392, 176, 58), "n-qwen": (232, 392, 176, 58),
        "n-ui": (24, 512, 176, 58), "n-db": (232, 512, 176, 58),
    }, {
        "grp-retrieval": "Document retrieval", "grp-inference": "On-device inference",
        "n-pdf": "Textbook PDF", "n-query": "Student question",
        "n-chunk": "PDF passages\n400-word chunks", "n-embed": "Text encoder\n384 dimensions",
        "n-search": "Text search\nCosine similarity", "n-prompt": "Prompt assembly\nInternal-reasoning filter",
        "n-mnn": "MNN inference\nFour CPU threads", "n-qwen": "Qwen3.5-0.8B\nFour-bit weights",
        "n-ui": "Streamed chat\nFormatted equations", "n-db": "Local database\nHistory and timings",
    }, {
        "e1": [(81, 66), (81, 146)],
        "e2": [(142, 178), (155, 178)], "e3": [(277, 178), (290, 178)],
        "e4": [(351, 210), (351, 280)],
        "e5": [(188, 308), (220, 308)],
        "e6": [(260, 336), (260, 362), (112, 362), (112, 392)],
        "e7": [(320, 336), (320, 392)],
        "e8": [(112, 450), (112, 512)], "e9": [(320, 450), (320, 512)],
    })
    restyle("teacher_pipeline", {
        "grp-synth": (10, 10, 412, 226), "grp-filter": (10, 264, 412, 136),
        "p-input": (112, 54, 208, 56), "p-condA": (20, 144, 122, 76),
        "p-condB": (155, 144, 122, 76), "p-condC": (290, 144, 122, 76),
        "p-rule": (24, 310, 176, 76), "p-critic": (232, 310, 176, 76),
        "p-corpus": (232, 430, 176, 62), "p-qlora": (24, 430, 176, 62),
        "p-deploy": (8, 526, 208, 58),
    }, {
        "grp-synth": "Passage conditions", "grp-filter": "Quality review",
        "p-input": "Curriculum plans\n100 topics", "p-condA": "Condition A\nRelevant\npassage",
        "p-condB": "Condition B\nIrrelevant\npassage", "p-condC": "Condition C\nNo supplied\npassage",
        "p-rule": "Rule-based checks\nLength, question and\ninstruction repetition",
        "p-critic": "Semantic review\nAccuracy and\nteaching value",
        "p-corpus": "Teaching corpus\n300 conversations", "p-qlora": "QLoRA training\nRank 8, scaling 16",
        "p-deploy": "Four-bit mobile package\nQwen3.5-0.8B",
    }, {
        "pe-fork-A": [(148, 110), (148, 127), (81, 127), (81, 144)],
        "pe-fork-B": [(216, 110), (216, 144)],
        "pe-fork-C": [(284, 110), (284, 127), (351, 127), (351, 144)],
        "pe-A-rule": [(81, 220), (81, 310)],
        "pe-B-rule": [(216, 220), (216, 250), (160, 250), (160, 310)],
        "pe-rule-critic": [(200, 348), (232, 348)],
        "pe-C-critic": [(351, 220), (351, 310)],
        "pe-critic-corpus": [(320, 386), (320, 430)],
        "pe-corpus-qlora": [(232, 461), (200, 461)],
        "pe-qlora-deploy": [(112, 492), (112, 526)],
    })


def register_fonts():
    for name, filename in [("Diagram", "arial.ttf"), ("DiagramBold", "arialbd.ttf")]:
        path = Path("C:/Windows/Fonts") / filename
        if path.exists():
            pdfmetrics.registerFont(TTFont(name, str(path)))
    if "Diagram" not in pdfmetrics.getRegisteredFontNames():
        return "Helvetica", "Helvetica-Bold"
    return "Diagram", "DiagramBold"


def render_one(name):
    tree = ET.parse(DIAGRAMS / f"{name}.drawio")
    graph = tree.find(".//mxGraphModel")
    width, height = float(graph.get("pageWidth")), float(graph.get("pageHeight"))
    cells = {c.get("id"): c for c in tree.findall(".//mxCell")}
    regular, bold = register_fonts()
    out = DIAGRAMS / f"{name}.pdf"
    c = canvas.Canvas(str(out), pagesize=(width, height))
    c.setTitle(name.replace("_", " ").capitalize())
    c.setAuthor("Thesis diagrams")
    c.setFillColor(HexColor("#FFFFFF"))
    c.rect(0, 0, width, height, stroke=0, fill=1)
    for key, cell in cells.items():
        if not key.startswith("grp-"):
            continue
        x, y, w, h = bounds(cell)
        style = styles(cell.get("style", ""))
        c.setStrokeColor(HexColor(style["strokeColor"]))
        c.setLineWidth(float(style["strokeWidth"]))
        c.setDash(6, 4)
        c.roundRect(x, height-y-h, w, h, 9, stroke=1, fill=0)
        c.setDash()
        c.setFont(bold, 17)
        c.setFillColor(HexColor(style["fontColor"]))
        c.drawString(x+float(style.get("spacingLeft", 14)), height-y-27, cell.get("value"))
    for cell in cells.values():
        if not cell.get("edge"):
            continue
        style = styles(cell.get("style", ""))
        sx, sy, sw, sh = bounds(cells[cell.get("source")])
        tx, ty, tw, th = bounds(cells[cell.get("target")])
        points = [(sx+sw*float(style.get("exitX", 1)), sy+sh*float(style.get("exitY", 0.5)))]
        points += [(float(p.get("x")), float(p.get("y"))) for p in cell.findall("mxGeometry/Array/mxPoint")]
        points += [(tx+tw*float(style.get("entryX", 0)), ty+th*float(style.get("entryY", 0.5)))]
        c.setStrokeColor(HexColor(EDGE))
        c.setFillColor(HexColor(EDGE))
        c.setLineWidth(2.2)
        c.setDash(5, 3) if style.get("dashed") == "1" else c.setDash()
        p = c.beginPath()
        p.moveTo(points[0][0], height-points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, height-y)
        c.drawPath(p)
        c.setDash()
        end, before = points[-1], points[-2]
        dx, dy = end[0]-before[0], end[1]-before[1]
        length = math.hypot(dx, dy)
        ux, uy = dx/length, dy/length
        p = c.beginPath()
        p.moveTo(end[0], height-end[1])
        for sign in (1, -1):
            p.lineTo(end[0]-8*ux+sign*3.5*uy, height-(end[1]-8*uy-sign*3.5*ux))
        p.close()
        c.drawPath(p, stroke=0, fill=1)
    for key, cell in cells.items():
        if not cell.get("vertex") or key.startswith("grp-"):
            continue
        x, y, w, h = bounds(cell)
        style = styles(cell.get("style", ""))
        c.setFillColor(HexColor(style["fillColor"]))
        c.roundRect(x, height-y-h, w, h, 9, stroke=0, fill=1)
        lines = cell.get("value").splitlines()
        leading = 18
        top = height-y-h/2 + (len(lines)-1)*leading/2 - 5
        c.setFillColor(HexColor("#FFFFFF"))
        for i, text in enumerate(lines):
            font, size = (bold, 15) if i == 0 else (regular, 14)
            actual_width = pdfmetrics.stringWidth(text, font, size)
            if actual_width > w-12:
                raise ValueError(f"Label does not fit: {name}/{key}: {text} ({actual_width:.1f}>{w-12})")
            c.setFont(font, size)
            c.drawCentredString(x+w/2, top-i*leading, text)
    c.showPage()
    c.save()
    d = pymupdf.open(out)
    d[0].get_pixmap(matrix=pymupdf.Matrix(300/72, 300/72)).save(str(DIAGRAMS / f"{name}.png"))
    for target in [ROOT / "docs/thesis/figures", ROOT / "docs/thesis/latex/figures"]:
        target.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            shutil.copy2(DIAGRAMS / f"{name}.{extension}", target / f"{name}.{extension}")


def render_diagrams():
    for name in ("system_architecture", "teacher_pipeline"):
        render_one(name)


def sync_mermaid():
    """Keep the alternate editable representation aligned with draw.io."""
    original_colors = {"#F59E0B": "amber", "#0D9488": "teal", "#6366F1": "indigo", "#E11D48": "rose"}
    reverse_palette = {value: key for key, value in PALETTE.items()}
    for name in ("system_architecture", "teacher_pipeline"):
        tree = ET.parse(DIAGRAMS / f"{name}.drawio")
        cells = {c.get("id"): c for c in tree.findall(".//mxCell")}
        memberships = ({"grp-retrieval": ["n-chunk", "n-embed", "n-search"],
                        "grp-inference": ["n-query", "n-prompt", "n-mnn", "n-qwen"]}
                       if name == "system_architecture" else
                       {"grp-synth": ["p-input", "p-condA", "p-condB", "p-condC"],
                        "grp-filter": ["p-rule", "p-critic"]})
        grouped = {key for values in memberships.values() for key in values}
        lines = ["%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '22px', 'fontFamily': 'Arial', 'lineColor': '#334155'}}}%%", "flowchart TB"]
        def node(key):
            cell = cells[key]
            label = cell.get("value").replace("\n", "<br/>")
            style = styles(cell.get("style", ""))
            family = reverse_palette.get(style["fillColor"], original_colors.get(style["fillColor"], "indigo"))
            return f'    {key.replace("-", "_")}["{label}"]:::{family}'
        for key, cell in cells.items():
            if cell.get("vertex") and not key.startswith("grp-") and key not in grouped:
                lines.append(node(key))
        for group, children in memberships.items():
            lines += [f'    subgraph {group.replace("-", "_")}["{cells[group].get("value")}"]', "        direction LR"]
            lines += ["    " + node(key) for key in children]
            lines.append("    end")
        for key, cell in cells.items():
            if cell.get("edge"):
                arrow = "-.->" if styles(cell.get("style", "")).get("dashed") == "1" else "-->"
                lines.append(f'    {cell.get("source").replace("-", "_")} {arrow} {cell.get("target").replace("-", "_")}')
        for family, fill in PALETTE.items():
            lines.append(f"    classDef {family} fill:{fill},stroke:none,color:#FFFFFF,font-weight:bold,rx:10,ry:10;")
        for group in memberships:
            lines.append(f"    style {group.replace('-', '_')} fill:none,stroke:#08798C,stroke-width:2px,stroke-dasharray:6 4,color:#08798C,font-weight:bold")
        (DIAGRAMS / f"{name}.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restyle", action="store_true")
    args = parser.parse_args()
    if args.restyle:
        apply_layouts()
        sync_mermaid()
    render_diagrams()
    print("Rendered editable diagrams as vector PDFs and 300-DPI PNGs.")
