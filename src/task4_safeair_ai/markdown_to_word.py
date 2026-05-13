"""Convert SafeAir-AI submission Markdown files to Word documents."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


def set_run_font(run, size: int | None = None, bold: bool | None = None) -> None:
    run.font.name = "等线"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text.strip())
    set_run_font(run, size=10, bold=bold)


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), "4")
        tag.set(qn("w:space"), "0")
        tag.set(qn("w:color"), "D9E1EA")
        borders.append(tag)
    tbl_pr.append(borders)


def add_inline_markdown(paragraph, text: str, size: int = 11) -> None:
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, size=size, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
            run.font.size = Pt(size)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size)


def add_code_block(doc: Document, lines: list[str]) -> None:
    for line in lines:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25)
        run = paragraph.add_run(line if line else " ")
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
        run.font.size = Pt(9)


def parse_table(lines: list[str]) -> tuple[list[str], list[list[str]]] | None:
    if len(lines) < 2:
        return None
    rows = []
    for line in lines:
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            return None
        rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    if not all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in rows[1]):
        return None
    return rows[0], rows[2:]


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_borders(table)
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row[: len(headers)]):
            set_cell_text(cells[i], value)
    doc.add_paragraph()


def add_markdown_to_doc(doc: Document, text: str) -> None:
    lines = text.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if line.lstrip().startswith("|"):
            table_lines = []
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                table_lines.append(lines[j])
                j += 1
            parsed = parse_table(table_lines)
            if parsed:
                headers, rows = parsed
                add_table(doc, headers, rows)
                i = j
                continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = min(len(heading.group(1)), 4)
            paragraph = doc.add_heading(level=level)
            add_inline_markdown(paragraph, heading.group(2), size=max(10, 18 - level * 2))
            i += 1
            continue

        quote = re.match(r"^>\s?(.*)$", line)
        if quote:
            paragraph = doc.add_paragraph(style=None)
            paragraph.paragraph_format.left_indent = Inches(0.25)
            add_inline_markdown(paragraph, quote.group(1), size=10)
            i += 1
            continue

        bullet = re.match(r"^\s*[-*]\s+(.*)$", line)
        if bullet:
            paragraph = doc.add_paragraph(style="List Bullet")
            add_inline_markdown(paragraph, bullet.group(1), size=11)
            i += 1
            continue

        numbered = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if numbered:
            paragraph = doc.add_paragraph(style="List Number")
            add_inline_markdown(paragraph, numbered.group(1), size=11)
            i += 1
            continue

        paragraph = doc.add_paragraph()
        add_inline_markdown(paragraph, line, size=11)
        i += 1


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    styles = doc.styles
    styles["Normal"].font.name = "等线"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
    styles["Normal"].font.size = Pt(11)


def convert_one(md_path: Path, docx_path: Path) -> None:
    doc = Document()
    configure_document(doc)
    add_markdown_to_doc(doc, md_path.read_text(encoding="utf-8"))
    doc.save(docx_path)


def convert_all(input_dir: Path, output_dir: Path, combined_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_files = sorted(input_dir.glob("*.md"))
    for md_path in md_files:
        convert_one(md_path, output_dir / f"{md_path.stem}.docx")

    combined = Document()
    configure_document(combined)
    first = True
    for md_path in md_files:
        if not first:
            combined.add_page_break()
        first = False
        title = combined.add_heading(level=1)
        add_inline_markdown(title, md_path.stem, size=18)
        add_markdown_to_doc(combined, md_path.read_text(encoding="utf-8"))
    combined.save(output_dir / combined_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("aeration_task/submission"))
    parser.add_argument("--output-dir", type=Path, default=Path("aeration_task/submission/word"))
    parser.add_argument("--combined-name", default="TASK4_ALL_MATERIALS.docx")
    args = parser.parse_args()
    convert_all(args.input_dir, args.output_dir, args.combined_name)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
