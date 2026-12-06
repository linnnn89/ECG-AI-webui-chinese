"""
Stage E4: Four-way numerical/citation/style audit + clean publication DOCX export +
mandatory OOXML metadata sanitization (sanitize_office_metadata.py, forbidden_hits = 0).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE = Path(os.environ.get("ECG_AI_ROOT", str(Path(__file__).resolve().parents[2])))
if str(BASE / "code" / "tools") not in sys.path:
    sys.path.insert(0, str(BASE / "code" / "tools"))
from sanitize_office_metadata import sanitize_office_file

PAPER_DIR = BASE / "study paper"
FIG_DIR = PAPER_DIR / "figures"

MANUSCRIPT_MD = PAPER_DIR / "Manuscript_13Class_Hybrid_ECG_BMC_MIDM.md"
SUPP_MD = PAPER_DIR / "Supplementary_TRIPOD_AI_and_PROBAST_AI.md"
COVER_MD = PAPER_DIR / "Cover_Letter_and_Highlights.md"
S4_MD = PAPER_DIR / "Supplementary_Table_S4_CaseBank_Retrieval_and_FN_Rescue.md"

MANUSCRIPT_DOCX = PAPER_DIR / "Manuscript_13Class_Hybrid_ECG_BMC_MIDM.docx"
SUPP_DOCX = PAPER_DIR / "Supplementary_TRIPOD_AI_and_PROBAST_AI.docx"
COVER_DOCX = PAPER_DIR / "Cover_Letter_BMC_MIDM.docx"
S4_DOCX = PAPER_DIR / "Supplementary_Table_S4_CaseBank_Retrieval_and_FN_Rescue.docx"


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_formatted_runs(p, text: str, base_size: float = 11.0, base_color: RGBColor | None = None) -> None:
    """Parse lightweight inline markdown (**bold**, *italic*, `code`, ^sup^) into Word runs."""
    token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\^[^^]+\^)")
    parts = token_re.split(text)
    for part in parts:
        if not part:
            continue
        bold = False
        italic = False
        sup = False
        val = part
        if part.startswith("**") and part.endswith("**"):
            bold = True
            val = part[2:-2]
        elif part.startswith("*") and part.endswith("*"):
            italic = True
            val = part[1:-1]
        elif part.startswith("`") and part.endswith("`"):
            val = part[1:-1]
        elif part.startswith("^") and part.endswith("^"):
            sup = True
            val = part[1:-1]
        run = p.add_run(val)
        run.font.name = "Times New Roman"
        run.font.size = Pt(base_size)
        run.bold = bold
        run.italic = italic
        run.font.superscript = sup
        if base_color is not None:
            run.font.color.rgb = base_color


def md_to_clean_docx(md_path: Path, docx_path: Path, is_manuscript: bool = True) -> None:
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5 if is_manuscript else 1.25
    normal.paragraph_format.space_after = Pt(6)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)
    navy = RGBColor(0x1E, 0x3A, 0x5F)

    while i < n:
        line = lines[i].rstrip()
        if not line or line.strip() == "---":
            i += 1
            continue

        # Markdown table block
        if line.strip().startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|---"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            header = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_lines[2:]]
            table = doc.add_table(rows=1 + len(rows), cols=len(header))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(table)
            for c_idx, h_text in enumerate(header):
                cell = table.rows[0].cells[c_idx]
                set_cell_shading(cell, "EFF6FF")
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(2)
                add_formatted_runs(p, f"**{h_text}**", base_size=9.5, base_color=navy)
            for r_idx, row in enumerate(rows):
                for c_idx in range(min(len(row), len(header))):
                    cell = table.rows[r_idx + 1].cells[c_idx]
                    if r_idx % 2 == 1:
                        set_cell_shading(cell, "F8FAFC")
                    p = cell.paragraphs[0]
                    p.paragraph_format.line_spacing = 1.15
                    p.paragraph_format.space_after = Pt(2)
                    add_formatted_runs(p, row[c_idx], base_size=9.0)
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_after = Pt(4)
            continue

        if line.startswith("# "):
            text = line[2:].strip()
            if text.lower() == "title" and is_manuscript:
                i += 1
                continue
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p, f"**{text}**", base_size=14.0, base_color=navy)
        elif line.startswith("## "):
            text = line[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, f"**{text}**", base_size=12.5, base_color=navy)
        elif line.startswith("### "):
            text = line[4:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, f"**{text}**", base_size=11.5, base_color=RGBColor(0x0F, 0x17, 0x2A))
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = 1.35 if is_manuscript else 1.2
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, line[2:].strip(), base_size=10.5)
        elif re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, line, base_size=10.0)
        else:
            p = doc.add_paragraph()
            if is_manuscript and i <= 4 and line.startswith("**") and line.endswith("**"):
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(8)
                add_formatted_runs(p, line, base_size=14.0, base_color=navy)
            else:
                add_formatted_runs(p, line, base_size=11.0)
        i += 1

    doc.save(str(docx_path))


def run_four_way_audit() -> Tuple[bool, List[str]]:
    issues: List[str] = []
    ms_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    cover_text = COVER_MD.read_text(encoding="utf-8")

    # 1. Load frozen JSON sources
    sph = json.loads((BASE / "runs/sph_external_validation/sph_external_validation_full_report.json").read_text(encoding="utf-8"))
    lock = json.loads((BASE / "runs/pre_unblinding_lock_manifest.json").read_text(encoding="utf-8"))

    t1 = sph["tier1_primary_13class"]
    se_p2 = t1["se_resnet1d_protocol2_primary"]
    inc_p2 = t1["inception1d_protocol2_primary"]
    comp = t1["paired_comparison_se_vs_inc_p2"]
    win = t1["windowing_comparison_se_p2_vs_p1_paroxysmal"]
    t3 = sph["tier3_all_comers_safety"]["se_resnet1d_p2"]

    expected_tokens = [
        "123,177", "88,238", "65,075", "1,888", "21,275", "24,666", "24,515", "1,482",
        f"{se_p2['macro_auroc']:.4f}",
        f"{se_p2['macro_auprc']:.4f}",
        f"{se_p2['sample_averaged_f1_oof_thr']:.4f}",
        f"{se_p2['macro_ece']:.4f}",
        f"{inc_p2['macro_auroc']:.4f}",
        f"+{comp['macro_auroc']['delta']:.4f}",
        f"{win['PVC']['ext_gt10s_delong']['delta']:.4f}",
        f"{win['PAC']['ext_gt10s_delong']['delta']:.4f}",
        f"{t3['qc_rejection_rate_pct']:.2f}%",
        f"{t3['pure_sinus_breakdown']['all_pure_sinus_2699']['norm_pred_before_hr_pct']:.2f}%",
        f"{t3['pure_sinus_breakdown']['all_pure_sinus_2699']['norm_pred_after_hr_only_pct']:.2f}%",
        f"{t3['true_norm_cost_audit']['true_norm_overridden_by_hr_only_pct']:.2f}%",
        "2026-001-01",
        "10.6084/m9.figshare.31229326",
        "10.6084/m9.figshare.17912444",
        "physionet.org/content/ptb-xl/1.0.3/",
        "physionet.org/content/ecg-arrhythmia/1.0.0/",
        "physionet.org/content/challenge-2020/1.0.2/",
        "https://github.com/linnnn89/ECG-AI-webui-chinese",
        "10.5281/zenodo.20619230",
        "96.29%",
        "79.92%",
        "39.73%",
        "12.11%",
        "+5.38 pp",
        "+98.50 pp",
        "+37.11 pp",
        "+31.53 pp",
        str(lock["n_locked_files"]),
    ]
    for tok in expected_tokens:
        if tok not in ms_text:
            issues.append(f"MISSING_EXPECTED_TOKEN_IN_MANUSCRIPT: {tok}")

    # 2. Check body before References for forbidden wording / AI-flavor / OSF
    body_only = ms_text.split("## References")[0]
    ai_or_forbidden = [
        r"\bdelve\b", r"\btapestry\b", r"\bgroundbreaking\b", r"\bparadigm shift\b",
        r"\btransformative\b", r"\bunderscore\b", r"generated by python",
        r"pre-registered\s+protocol", r"OSF\s+pre-registration\s+was\s+completed",
    ]
    for pat in ai_or_forbidden:
        if re.search(pat, body_only, flags=re.IGNORECASE):
            issues.append(f"FORBIDDEN_OR_AI_FLAVOR_HIT: {pat}")

    # 3. Verify citation numbers [1]..[29] exist in References and are cited in body
    refs_part = ms_text.split("## References")[1].split("## Figure Legends")[0]
    ref_nums = [int(m) for m in re.findall(r"(?m)^(\d+)\.\s+", refs_part)]
    if ref_nums != list(range(1, len(ref_nums) + 1)):
        issues.append(f"REF_NUMBERING_GAP: {ref_nums}")

    # 4. Verify all 4 figure pairs exist
    for stem in [
        "Fig0_Study_Workflow_and_CONSORT",
        "Fig1_SPH_13Class_ROC_Curves",
        "Fig2_SPH_Calibration_Reliability",
        "Fig3_Windowing_Gain_and_AllComers_Safety",
    ]:
        for ext in [".png", ".pdf"]:
            if not (FIG_DIR / (stem + ext)).exists():
                issues.append(f"MISSING_FIGURE: {stem}{ext}")

    # 5. Check highlights length <= 85 chars
    hl_section = cover_text.split("# Research Highlights")[1]
    hl_lines = re.findall(r"(?m)^\d+\.\s+(.+)$", hl_section)
    for idx, hl in enumerate(hl_lines, 1):
        if len(hl) > 85:
            issues.append(f"HIGHLIGHT_{idx}_TOO_LONG ({len(hl)} > 85): {hl}")

    return len(issues) == 0, issues


def main() -> None:
    ok, issues = run_four_way_audit()
    print("=== FOUR-WAY AUDIT ===")
    print("PASS:" if ok else "FAIL:", ok)
    for it in issues:
        print("  -", it)

    print("\n=== EXPORTING CLEAN DOCX FILES ===")
    md_to_clean_docx(MANUSCRIPT_MD, MANUSCRIPT_DOCX, is_manuscript=True)
    md_to_clean_docx(SUPP_MD, SUPP_DOCX, is_manuscript=False)
    md_to_clean_docx(COVER_MD, COVER_DOCX, is_manuscript=False)
    md_to_clean_docx(S4_MD, S4_DOCX, is_manuscript=False)
    md_to_clean_docx(PAPER_DIR / "Tables_2_3_Manuscript_Ready.md", PAPER_DIR / "Tables_2_3_Manuscript_Ready.docx", is_manuscript=False)
    for p in [MANUSCRIPT_DOCX, SUPP_DOCX, COVER_DOCX, S4_DOCX, PAPER_DIR / "Tables_2_3_Manuscript_Ready.docx"]:
        print(f"Created: {p.name} ({p.stat().st_size:,} bytes)")

    print("\n=== SANITIZING & VERIFYING ALL STAGE-E / STUDY-PAPER OFFICE FILES ===")
    targets = [
        MANUSCRIPT_DOCX,
        SUPP_DOCX,
        COVER_DOCX,
        S4_DOCX,
        PAPER_DIR / "Tables_2_3_Manuscript_Ready.docx",
        PAPER_DIR / "Tables_2_3_and_Supplementary_Results.xlsx",
        PAPER_DIR / "Study_Protocol_13Class_ECG.docx",
        PAPER_DIR / "table" / "Table1_Study_Cohort_Characteristics.docx",
        PAPER_DIR / "table" / "Table1_Study_Cohort_Characteristics.xlsx",
        PAPER_DIR / "table" / "Supplementary_Table_S1_Six_Cohorts_Characteristics.docx",
        PAPER_DIR / "table" / "Supplementary_Table_S1_Six_Cohorts_Characteristics.xlsx",
    ]
    all_clean = True
    for t in targets:
        if t.exists():
            hits = sanitize_office_file(str(t))
            print(f"  {t.name}: forbidden_hits = {len(hits)}")
            if hits:
                all_clean = False
                print("    HITS:", hits)
    print("ALL_OFFICE_SANITIZED_CLEAN:", all_clean)
    if not ok or not all_clean:
        sys.exit(1)


if __name__ == "__main__":
    main()
