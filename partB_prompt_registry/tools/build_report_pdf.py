"""Render ``report.md`` to a paginated ``report.pdf`` (Part B deliverable, <= 8 pages).

No pandoc / weasyprint / LaTeX is required: this uses ReportLab only. It
supports the subset of Markdown used by the Part B report: ATX headings,
paragraphs, bullet and numbered lists, blockquotes, fenced code blocks,
horizontal rules and GitHub-style pipe tables, plus inline ``**bold**``,
``_italic_`` and `` `code` ``.

    python tools/build_report_pdf.py                # report.md -> report.pdf
    python tools/build_report_pdf.py --in report.md --out report.pdf
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (HRFlowable, ListFlowable, ListItem, PageBreak,
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]

BLUE = colors.HexColor("#1f3a5f")
GREY = colors.HexColor("#555555")
CODE_BG = colors.HexColor("#f3f4f6")


def styles() -> dict:
    base = getSampleStyleSheet()
    s = {
        "h1": ParagraphStyle("h1", parent=base["Title"], fontName="Helvetica-Bold",
                             fontSize=17, leading=21, spaceBefore=2, spaceAfter=8, textColor=BLUE),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, leading=16, spaceBefore=10, spaceAfter=4, textColor=BLUE),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontName="Helvetica-Bold",
                             fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=3, textColor=GREY),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica",
                               fontSize=9.3, leading=12.4, spaceAfter=5, alignment=TA_LEFT),
        "quote": ParagraphStyle("quote", parent=base["BodyText"], fontName="Helvetica-Oblique",
                                fontSize=9, leading=12, leftIndent=8, textColor=GREY, spaceAfter=5),
        "cell": ParagraphStyle("cell", parent=base["BodyText"], fontName="Helvetica",
                               fontSize=8.3, leading=10.5, spaceAfter=0),
        "cellh": ParagraphStyle("cellh", parent=base["BodyText"], fontName="Helvetica-Bold",
                                fontSize=8.3, leading=10.5, textColor=colors.white, spaceAfter=0),
        "code": ParagraphStyle("code", parent=base["Code"], fontName="Courier",
                               fontSize=7.6, leading=9.4, textColor=colors.HexColor("#111111")),
    }
    return s


def inline(text: str) -> str:
    """Convert the inline Markdown subset to ReportLab's mini-HTML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    return text



def _table(rows: list[list[str]], s: dict) -> Table:
    header, *body = rows
    data = [[Paragraph(inline(c), s["cellh"]) for c in header]]
    for row in body:
        data.append([Paragraph(inline(c), s["cell"]) for c in row])
    width = A4[0] - 2 * 18 * mm
    ncols = max(len(r) for r in data)
    data = [r + [""] * (ncols - len(r)) for r in data]
    table = Table(data, colWidths=[width / ncols] * ncols, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c3cad3")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build_flowables(md_text: str, s: dict) -> list:
    flow = []
    lines = md_text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()

        if stripped.startswith("```"):
            k, buf = i + 1, []
            while k < n and not lines[k].strip().startswith("```"):
                buf.append(lines[k])
                k += 1
            flow.append(Spacer(1, 2))
            flow.append(Preformatted("\n".join(buf), s["code"]))
            flow.append(Spacer(1, 4))
            i = k + 1
            continue

        if stripped.startswith("|") and i + 1 < n and set(lines[i + 1].strip()) <= set("|-: "):
            rows = [_split_row(lines[i])]
            k = i + 2
            while k < n and lines[k].strip().startswith("|"):
                rows.append(_split_row(lines[k]))
                k += 1
            flow.append(_table(rows, s))
            flow.append(Spacer(1, 5))
            i = k
            continue

        if stripped.startswith("### "):
            flow.append(Paragraph(inline(stripped[4:]), s["h3"]))
        elif stripped.startswith("## "):
            flow.append(Paragraph(inline(stripped[3:]), s["h2"]))
        elif stripped.startswith("# "):
            flow.append(Paragraph(inline(stripped[2:]), s["h1"]))
        elif stripped in ("---", "***", "___"):
            flow.append(Spacer(1, 2))
            flow.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#c3cad3")))
            flow.append(Spacer(1, 3))
        elif stripped.startswith("> "):
            buf = []
            while i < n and lines[i].strip().startswith("> "):
                buf.append(lines[i].strip()[2:])
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), s["quote"]))
            continue
        elif re.match(r"^[-*] ", stripped):
            items = []
            while i < n and re.match(r"^[-*] ", lines[i].strip()):
                items.append(ListItem(Paragraph(inline(lines[i].strip()[2:]), s["body"])))
                i += 1
            flow.append(ListFlowable(items, bulletType="bullet", start="", leftIndent=12))
            continue
        elif re.match(r"^\d+\. ", stripped):
            items = []
            while i < n and re.match(r"^\d+\. ", lines[i].strip()):
                items.append(ListItem(Paragraph(inline(re.sub(r"^\d+\. ", "", lines[i].strip())), s["body"])))
                i += 1
            flow.append(ListFlowable(items, bulletType="1", leftIndent=14))
            continue
        elif stripped:
            flow.append(Paragraph(inline(stripped), s["body"]))
        i += 1
    return flow


def main() -> None:
    parser = argparse.ArgumentParser(description="Render report.md to report.pdf.")
    parser.add_argument("--in", dest="src", default=str(ROOT / "report.md"))
    parser.add_argument("--out", dest="dst", default=str(ROOT / "report.pdf"))
    parser.add_argument("--title", default="Part B - Versioned Prompt Registry (Report)")
    args = parser.parse_args()

    s = styles()
    markdown_text = Path(args.src).read_text(encoding="utf-8")
    doc = SimpleDocTemplate(args.dst, pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=args.title, author="PCAM ZG516")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(18 * mm, 9 * mm, "PCAM ZG516 - Applied Generative AI - Assignment 2 (Part B)")
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(build_flowables(markdown_text, s), onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()
