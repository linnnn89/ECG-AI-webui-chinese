"""
Convert a structured Markdown protocol (headings, paragraphs, bullet/numbered lists,
inline bold/italic/code, and Markdown tables) into a clean academic .docx using
Python standard library OOXML only, then sanitize via sanitize_office_metadata.py.
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from xml.sax.saxutils import escape

_PROJECT_ROOT = os.environ.get(
    "ECG_AI_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
if os.path.join(_PROJECT_ROOT, "code", "tools") not in sys.path:
    sys.path.insert(0, os.path.join(_PROJECT_ROOT, "code", "tools"))
from sanitize_office_metadata import sanitize_office_file, verify_office_clean


CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

CORE_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title></dc:title>
  <dc:subject></dc:subject>
  <dc:creator></dc:creator>
  <cp:keywords></cp:keywords>
  <dc:description></dc:description>
  <cp:lastModifiedBy></cp:lastModifiedBy>
</cp:coreProperties>"""

APP_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
  xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Office Word</Application>
  <AppVersion>16.0000</AppVersion>
  <Company></Company>
</Properties>"""

STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
        <w:sz w:val="21"/>
        <w:szCs w:val="21"/>
        <w:color w:val="1F2937"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="100" w:line="276" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="200" w:after="120"/><w:keepNext/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="0F2B46"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="220" w:after="80"/><w:keepNext/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="26"/><w:color w:val="163A5F"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="160" w:after="60"/><w:keepNext/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="22"/><w:color w:val="1F4E79"/></w:rPr>
  </w:style>
</w:styles>"""


INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def _clean_latex_inline(text: str) -> str:
    """Convert simple inline LaTeX math tokens to clean plain Unicode for Word prose."""
    text = text.replace(r"\log", "log").replace(r"\sigma", "σ").replace(r"\min", "min").replace(r"\sqrt", "√")
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    return text


def render_runs(text: str, base_sz: int | None = None, force_bold: bool = False) -> str:
    text = _clean_latex_inline(text).replace(r"\|", "|")
    parts = INLINE_RE.split(text)
    out = []
    for part in parts:
        if not part:
            continue
        bold = force_bold
        italic = False
        code = False
        content = part
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            bold = True
            content = part[2:-2]
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            italic = True
            content = part[1:-1]
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            code = True
            content = part[1:-1]

        rpr = []
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        if code:
            rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
        if base_sz is not None:
            rpr.append(f'<w:sz w:val="{base_sz}"/><w:szCs w:val="{base_sz}"/>')
        rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
        out.append(f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escape(content)}</w:t></w:r>')
    return "".join(out)


def make_paragraph(text: str, style: str | None = None, indent_left: int = 0, bullet_prefix: str = "") -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if indent_left > 0:
        ppr.append(f'<w:ind w:left="{indent_left}" w:hanging="240"/>')
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    prefix_xml = f'<w:r><w:t xml:space="preserve">{escape(bullet_prefix)}</w:t></w:r>' if bullet_prefix else ""
    return f"<w:p>{ppr_xml}{prefix_xml}{render_runs(text)}</w:p>"


def make_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    ncols = len(rows[0])
    tbl_pr = (
        "<w:tblPr>"
        '<w:tblW w:w="10080" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1F4E79"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F4E79"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
        '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
    )
    tr_xmls = []
    for r_idx, row in enumerate(rows):
        is_hdr = r_idx == 0
        cells = []
        for c_idx in range(ncols):
            val = row[c_idx].strip() if c_idx < len(row) else ""
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="EEF4FA"/>' if is_hdr else ""
            tc_pr = f"<w:tcPr>{shd}</w:tcPr>"
            p = f'<w:p><w:pPr><w:spacing w:after="20" w:line="220" w:lineRule="auto"/></w:pPr>{render_runs(val, base_sz=17, force_bold=is_hdr)}</w:p>'
            cells.append(f"<w:tc>{tc_pr}{p}</w:tc>")
        tr_pr = "<w:trPr><w:tblHeader/></w:trPr>" if is_hdr else ""
        tr_xmls.append(f"<w:tr>{tr_pr}{''.join(cells)}</w:tr>")
    return f"<w:tbl>{tbl_pr}{''.join(tr_xmls)}</w:tbl><w:p/>"


def parse_md_table(lines: list[str]) -> list[list[str]]:
    parsed = []
    for idx, line in enumerate(lines):
        # Skip separator row (---)
        if idx == 1 and re.match(r"^\|\s*[-:]+", line):
            continue
        # Split on unescaped |
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        parsed.append(cells)
    return parsed


def md_to_docx(md_path: str, docx_path: str) -> None:
    with open(md_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]

    body_elems = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            body_elems.append(make_table(parse_md_table(tbl_lines)))
            continue

        if stripped.startswith("### "):
            body_elems.append(make_paragraph(stripped[4:], style="Heading3"))
        elif stripped.startswith("## "):
            body_elems.append(make_paragraph(stripped[3:], style="Heading2"))
        elif stripped.startswith("# "):
            body_elems.append(make_paragraph(stripped[2:], style="Heading1"))
        elif re.match(r"^(\s*)[-*]\s+", line):
            m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
            lvl = len(m.group(1)) // 2
            body_elems.append(make_paragraph(m.group(2), indent_left=360 + lvl * 280, bullet_prefix="• "))
        elif re.match(r"^(\s*)(\d+)\.\s+", line):
            m = re.match(r"^(\s*)(\d+\.)\s+(.*)$", line)
            lvl = len(m.group(1)) // 2
            body_elems.append(make_paragraph(m.group(3), indent_left=360 + lvl * 280, bullet_prefix=m.group(2) + " "))
        else:
            body_elems.append(make_paragraph(stripped))
        i += 1

    sect_pr = (
        "<w:sectPr>"
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="720" w:footer="720" w:gutter="0"/>'
        "</w:sectPr>"
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_elems)}{sect_pr}</w:body>"
        "</w:document>"
    )

    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        zout.writestr("_rels/.rels", RELS_XML)
        zout.writestr("word/_rels/document.xml.rels", DOC_RELS_XML)
        zout.writestr("word/styles.xml", STYLES_XML)
        zout.writestr("word/document.xml", document_xml)
        zout.writestr("docProps/core.xml", CORE_XML)
        zout.writestr("docProps/app.xml", APP_XML)

    # Mandatory project sanitization & verification
    hits = sanitize_office_file(docx_path)
    verify_hits = verify_office_clean(docx_path)
    if hits or verify_hits:
        raise RuntimeError(f"Metadata sanitization failed: {hits or verify_hits}")
    print(f"Generated & verified clean DOCX: {docx_path} (size={os.path.getsize(docx_path):,} bytes, forbidden_hits=0)")


if __name__ == "__main__":
    md_to_docx(
        os.path.join(_PROJECT_ROOT, "study paper", "Study_Protocol_13Class_ECG.md"),
        os.path.join(_PROJECT_ROOT, "study paper", "Study_Protocol_13Class_ECG.docx"),
    )
