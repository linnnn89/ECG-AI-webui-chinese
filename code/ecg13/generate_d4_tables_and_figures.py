"""
D4 Deliverables: Generate publication-grade Excel workbook (Tables 2, 3, S2, S3),
clean Markdown + Word manuscript tables, and 3 publication-grade 300-DPI PNG + vector PDF
figures under O:\ECG AI project\study paper\.

Enforces AGENTS.md Section 8: invokes `code/tools/sanitize_office_metadata.py` on all
generated .xlsx and .docx files and verifies 0 forbidden tokens remain.
"""

from __future__ import annotations

import json
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = os.environ.get(
    "ECG_AI_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
if os.path.join(ROOT, "code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "code"))
from ecg13.dataset import CLASSES_13, LABEL_COLS
from ecg13.md_to_clean_docx import md_to_docx
from tools.sanitize_office_metadata import sanitize_office_file, verify_office_clean

PAPER_DIR = os.path.join(ROOT, "study paper")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SE_DIR = os.path.join(ROOT, "runs", "se_resnet1d_5fold")
INC_DIR = os.path.join(ROOT, "runs", "inception1d_5fold")
SPH_DIR = os.path.join(ROOT, "runs", "sph_external_validation")
HR_JSON = os.path.join(ROOT, "runs", "hr_rr_rule_module", "frozen_hr_rr_rule_validation.json")
SPH_H5 = os.path.join(ROOT, "data", "AfterPolish", "_cache_sph", "sph_0p05_150hz_mv.h5")
SPH_PRIMARY_CSV = os.path.join(ROOT, "data", "AfterPolish", "sph", "sph_cleaned_13class.csv")

# Restrained editorial scientific palette
NAVY = "#1B365D"
TEAL = "#2A7B88"
TERRA = "#C05A45"
SLATE = "#5C6F82"
AMBER = "#B57C2E"
LIGHT_BG = "#F6F8FA"


def style_sheet(ws, col_widths=None):
    thin = Side(border_style="thin", color="CCCCCC")
    thick_top = Side(border_style="medium", color="1B365D")
    thick_bot = Side(border_style="medium", color="1B365D")
    header_fill = PatternFill(start_color="EBF0F5", end_color="EBF0F5", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    max_r = ws.max_row
    max_c = ws.max_column
    for r in range(1, max_r + 1):
        for c in range(1, max_c + 1):
            cell = ws.cell(row=r, column=c)
            if r == 1:
                cell.font = Font(name="Calibri", size=10, bold=True, color="1B365D")
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = Border(top=thick_top, bottom=thick_bot)
            else:
                is_summary = str(ws.cell(row=r, column=1).value or "").startswith(("Macro", "Sample", "All Pure"))
                cell.font = Font(name="Calibri", size=10, bold=is_summary)
                if r % 2 == 0 and not is_summary:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(
                    horizontal="left" if c == 1 else "center",
                    vertical="center",
                    wrap_text=True,
                )
                bot_side = thick_bot if r == max_r else thin
                cell.border = Border(bottom=bot_side)
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"
    if col_widths:
        for idx, w in enumerate(col_widths, start=1):
            ws.column_dimensions[get_column_letter(idx)].width = w


def build_excel_and_markdown(se_f10, inc_f10, f10_pair, sph, se_m2, hr_val):
    wb = openpyxl.Workbook()

    # ---- Sheet 1: Table 2 Primary Performance ----
    ws1 = wb.active
    ws1.title = "Table2_Primary_Performance"
    headers1 = [
        "Diagnostic Class",
        "PTB-XL Fold 10 n (%)",
        "PTB-XL Fold 10 SE-ResNet1D AUROC (95% CI)",
        "PTB-XL Fold 10 Inception1D AUROC (95% CI)",
        "SPH Primary n (%)",
        "SPH SE-ResNet1D (P2) AUROC (95% CI)",
        "SPH Inception1D (P2) AUROC (95% CI)",
        "SPH ΔAUROC (SE - Inc) [Holm p]",
        "SPH SE-ResNet1D AUPRC (95% CI)",
        "SPH SE-ResNet1D Cal. Slope / Intercept",
        "SPH SE-ResNet1D ECE / Brier",
        "SPH SE-ResNet1D F1 (Frozen OOF Thr)",
        "SPH Actual Sens / Spec @ OOF Spec=0.95 Thr",
        "SPH Own ROC Sens @ Spec=0.95",
    ]
    ws1.append(headers1)

    t1 = sph["tier1_primary_13class"]
    se_s = t1["se_resnet1d_protocol2_primary"]["per_class"]
    inc_s = t1["inception1d_protocol2_primary"]["per_class"]
    dl_s = t1["paired_comparison_se_vs_inc_p2"]["per_class_delong"]

    for c in CLASSES_13:
        sf = se_f10["per_class"][c]
        inf = inc_f10["per_class"][c]
        ss = se_s[c]
        ins = inc_s[c]
        dl = dl_s[c]
        p_str = "<0.001" if dl["p_holm"] < 0.001 else f"{dl['p_holm']:.4f}"
        ws1.append([
            c,
            f"{sf['n_pos']} ({sf['prevalence_pct']:.2f}%)",
            f"{sf['auroc']:.4f} ({sf['auroc_ci95'][0]:.4f}-{sf['auroc_ci95'][1]:.4f})",
            f"{inf['auroc']:.4f} ({inf['auroc_ci95'][0]:.4f}-{inf['auroc_ci95'][1]:.4f})",
            f"{ss['n_pos']} ({ss['prevalence_pct']:.2f}%)",
            f"{ss['auroc']:.4f} ({ss['auroc_ci95'][0]:.4f}-{ss['auroc_ci95'][1]:.4f})",
            f"{ins['auroc']:.4f} ({ins['auroc_ci95'][0]:.4f}-{ins['auroc_ci95'][1]:.4f})",
            f"{dl['delta']:+.4f} (p={p_str})",
            f"{ss['auprc']:.4f} ({ss['auprc_ci95'][0]:.4f}-{ss['auprc_ci95'][1]:.4f})",
            f"{ss['cal_slope']:.2f} / {ss['cal_intercept']:+.2f}",
            f"{ss['ece']:.4f} / {ss['brier']:.4f}",
            f"{ss['f1_f1thr']:.4f}",
            f"{ss['oof_spec95_actual_sens']:.3f} / {ss['oof_spec95_actual_spec']:.3f}",
            f"{ss['sph_own_roc_sens_at_spec95']:.3f}",
        ])

    m_se_s = t1["se_resnet1d_protocol2_primary"]
    m_inc_s = t1["inception1d_protocol2_primary"]
    m_cmp = t1["paired_comparison_se_vs_inc_p2"]["macro_auroc"]
    ws1.append([
        "Macro-Average (13 classes)",
        "1,888 ECGs / 1,652 pts",
        f"{se_f10['macro_auroc']:.4f} ({se_f10['macro_auroc_ci95'][0]:.4f}-{se_f10['macro_auroc_ci95'][1]:.4f})",
        f"{inc_f10['macro_auroc']:.4f} ({inc_f10['macro_auroc_ci95'][0]:.4f}-{inc_f10['macro_auroc_ci95'][1]:.4f})",
        "21,275 pts (1:1)",
        f"{m_se_s['macro_auroc']:.4f} ({m_se_s['macro_auroc_ci95'][0]:.4f}-{m_se_s['macro_auroc_ci95'][1]:.4f})",
        f"{m_inc_s['macro_auroc']:.4f} ({m_inc_s['macro_auroc_ci95'][0]:.4f}-{m_inc_s['macro_auroc_ci95'][1]:.4f})",
        f"{m_cmp['delta']:+.4f} (p={m_cmp['p_two_sided']:.4f})",
        f"{m_se_s['macro_auprc']:.4f} ({m_se_s['macro_auprc_ci95'][0]:.4f}-{m_se_s['macro_auprc_ci95'][1]:.4f})",
        "—",
        f"{m_se_s['macro_ece']:.4f} / —",
        f"{m_se_s['macro_f1_oof_thr']:.4f}",
        "—",
        "—",
    ])
    ws1.append([
        "Sample-Averaged F1",
        "—",
        f"{se_f10['sample_averaged_f1_oof_thr']:.4f}",
        f"{inc_f10['sample_averaged_f1_oof_thr']:.4f}",
        "—",
        f"{m_se_s['sample_averaged_f1_oof_thr']:.4f} ({m_se_s['sample_averaged_f1_ci95'][0]:.4f}-{m_se_s['sample_averaged_f1_ci95'][1]:.4f})",
        f"{m_inc_s['sample_averaged_f1_oof_thr']:.4f} ({m_inc_s['sample_averaged_f1_ci95'][0]:.4f}-{m_inc_s['sample_averaged_f1_ci95'][1]:.4f})",
        f"{t1['paired_comparison_se_vs_inc_p2']['sample_f1']['delta']:+.4f} (p={t1['paired_comparison_se_vs_inc_p2']['sample_f1']['p_two_sided']:.4f})",
        "—", "—", "—", "—", "—", "—",
    ])
    style_sheet(ws1, [24, 18, 24, 24, 18, 24, 24, 20, 22, 18, 16, 16, 20, 16])

    # ---- Sheet 2: Table 3 SPH All-Comers Safety ----
    ws2 = wb.create_sheet("Table3_SPH_AllComers_Safety")
    ws2.append([
        "SPH All-Comers Stratum (QC-Pass N = 24,515 / 24,666; QC Rejection 0.61%)",
        "n",
        "NORM Predicted Before HR Rule (%)",
        "NORM Predicted After Locked Primary HR Rule (<60/>100 bpm) (%)",
        "NORM Predicted After Comparator Rule (HR + RR>160ms) (%)",
        "SA Advisory Flagged (RR>160ms on Candidate NORM) (%)",
        "Any 12-Class Abnormal Alarm (%)",
    ])
    ac = sph["tier3_all_comers_safety"]["se_resnet1d_p2"]
    sb = ac["pure_sinus_breakdown"]
    rows_t3 = [
        ("All Pure Sinus Rate/Rhythm Variants (AHA 21/22/23)", sb["all_pure_sinus_2699"]),
        ("  - Pure Sinus Bradycardia (AHA 22)", sb["pure_SB_AHA22"]),
        ("  - Pure Sinus Tachycardia (AHA 21)", sb["pure_ST_AHA21"]),
        ("  - Pure Sinus Arrhythmia (AHA 23)", sb["pure_SA_AHA23"]),
    ]
    for label, v in rows_t3:
        ws2.append([
            label, v["n"],
            f"{v['norm_pred_before_hr_pct']:.2f}%",
            f"{v['norm_pred_after_hr_only_pct']:.2f}%",
            f"{v['norm_pred_after_hr_plus_rr_pct']:.2f}%",
            f"{v['sa_advisory_flagged_pct']:.2f}%",
            f"{v['any_12abn_alarm_pct']:.2f}%",
        ])

    oos_labels = [
        ("oos_other_axis_lvqrs_enlargement", "Pure OOS: Axis Deviation / Low Voltage / Enlargement"),
        ("oos_fascicular_block_only", "Pure OOS: Isolated Fascicular Block (LAFB/LPFB)"),
        ("oos_qt_erv_shortpr_only", "Pure OOS: Prolonged QT / Early Repolarization / Short PR"),
        ("oos_junctional_rhythm_only", "Pure OOS: Junctional Rhythm"),
        ("excluded_ambiguous_avb", "Excluded Ambiguous AV Conduction"),
        ("excluded_u_wave_tu_fusion", "Excluded U-Wave / TU Fusion"),
    ]
    for key, label in oos_labels:
        v = ac["by_all_comers_stratum"][key]
        ws2.append([
            label, v["n"],
            f"{v['norm_pred_before_hr_pct']:.2f}%",
            f"{v['norm_pred_after_hr_only_pct']:.2f}%",
            f"{v['norm_pred_after_hr_plus_rr_pct']:.2f}%",
            f"{v['sa_advisory_flagged_pct']:.2f}%",
            f"{v['any_12abn_alarm_pct']:.2f}%",
        ])

    tn = ac["true_norm_cost_audit"]
    ws2.append([
        "True NORM Cost Audit (All-Comers True NORM Sensitivity & Override Cost)",
        tn["n_true_norm_allcomers"],
        f"{tn['norm_sensitivity_before_hr_pct']:.2f}%",
        f"{tn['norm_sensitivity_after_hr_only_pct']:.2f}% (Override: {tn['true_norm_overridden_by_hr_only_pct']:.2f}%)",
        f"{tn['norm_sensitivity_after_hr_plus_rr_pct']:.2f}% (Override: {tn['true_norm_overridden_by_hr_plus_rr_pct']:.2f}%)",
        f"{tn['true_norm_sa_advisory_pct']:.2f}%",
        "—",
    ])
    style_sheet(ws2, [52, 10, 20, 26, 26, 22, 18])

    # ---- Sheet 3: Table S2 Windowing Comparison (P2 vs P1) ----
    ws3 = wb.create_sheet("TableS2_Windowing_P2_vs_P1")
    ws3.append([
        "Paroxysmal Class",
        "Dev OOF >10s (n=18,819) P1 AUROC",
        "Dev OOF >10s P2 AUROC (Δ)",
        "Dev OOF >10s P1 AUPRC",
        "Dev OOF >10s P2 AUPRC (Δ)",
        "SPH Full (N=21,275) P2 vs P1 ΔAUROC (DeLong p)",
        "SPH >10s (n=5,857) P1 AUROC",
        "SPH >10s P2 AUROC (Δ, DeLong p)",
        "SPH >10s P1 AUPRC",
        "SPH >10s P2 AUPRC (Δ)",
    ])
    w_sph = t1["windowing_comparison_se_p2_vs_p1_paroxysmal"]
    for c in ["PVC", "PAC", "2AVB"]:
        d1 = se_m2["extended_subset_protocol1"][c]
        d2 = se_m2["extended_subset_protocol2"][c]
        s_w = w_sph[c]
        p_full = "<0.0001" if s_w["full_sph_delong"]["p_raw"] < 0.0001 else f"{s_w['full_sph_delong']['p_raw']:.4f}"
        p_ext = "<0.0001" if s_w["ext_gt10s_delong"]["p_raw"] < 0.0001 else f"{s_w['ext_gt10s_delong']['p_raw']:.4f}"
        ws3.append([
            c,
            f"{d1['auroc']:.4f}",
            f"{d2['auroc']:.4f} ({d2['auroc']-d1['auroc']:+.4f})",
            f"{d1['auprc']:.4f}",
            f"{d2['auprc']:.4f} ({d2['auprc']-d1['auprc']:+.4f})",
            f"{s_w['full_sph_delong']['delta']:+.4f} (p={p_full})",
            f"{s_w['ext_gt10s_delong']['auc_2']:.4f}",
            f"{s_w['ext_gt10s_delong']['auc_1']:.4f} ({s_w['ext_gt10s_delong']['delta']:+.4f}, p={p_ext})",
            f"{s_w['ext_gt10s_auprc_p1']:.4f}",
            f"{s_w['ext_gt10s_auprc_p2']:.4f} ({s_w['ext_gt10s_delta_auprc']:+.4f})",
        ])
    style_sheet(ws3, [16, 18, 22, 16, 22, 26, 16, 26, 16, 22])

    # ---- Sheet 4: Table S3 Subgroups, Clinical Subtypes & D2 Validation ----
    ws4 = wb.create_sheet("TableS3_Subgroups_and_D2")
    ws4.append(["Analysis Category", "Subgroup / Stratum", "n", "Primary Metric", "Detail"])
    for key, v in sph["tier2_subgroups_se_resnet1d_p2"]["demographic_and_comorbidity"].items():
        ws4.append([
            "SPH Tier 2 Subgroup",
            v["subgroup"],
            v["n_ecgs"],
            f"Macro-AUROC = {v['macro_auroc']:.4f}",
            f"Macro-AUPRC = {v['macro_auprc']:.4f} ({v['n_evaluable_classes']}/13 evaluable classes)",
        ])
    for key, v in sph["tier2_subgroups_se_resnet1d_p2"]["clinical_subtypes_c5"].items():
        ws4.append([
            "SPH Clinical Subtype (C5)",
            key,
            v["n"],
            f"Sens @ OOF F1 Thr = {v['sens_at_oof_f1_thr']:.4f}",
            f"Median calibrated prob = {v['median_prob']:.4f}",
        ])
    ch = hr_val["chapman_dev_validation"]
    for label, key in [
        ("D2 Dev Validation: Sinus Bradycardia (<60 bpm vs SNOMED)", "sinus_bradycardia_vs_snomed426177001"),
        ("D2 Dev Validation: Sinus Tachycardia (>100 bpm vs SNOMED)", "sinus_tachycardia_vs_snomed427084000"),
        ("D2 Dev Validation: Sinus Arrhythmia (RR>160ms vs SNOMED)", "sinus_arrhythmia_vs_snomed427393009"),
    ]:
        mv = ch[key]
        ws4.append([
            "D2 XQRS HR/RR Module (Chapman Dev)",
            label,
            mv["n_pos"],
            f"Sens={mv['sensitivity']:.4f}, Spec={mv['specificity']:.4f}",
            f"Acc={mv['accuracy']:.4f} (n_eval={mv['n_eval']}; overall detection {ch['detection_success_pct']:.2f}%)",
        ])
    style_sheet(ws4, [32, 42, 10, 28, 46])

    xlsx_path = os.path.join(PAPER_DIR, "Tables_2_3_and_Supplementary_Results.xlsx")
    wb.save(xlsx_path)
    hits = sanitize_office_file(xlsx_path)
    vhits = verify_office_clean(xlsx_path)
    if hits or vhits:
        raise RuntimeError(f"Excel sanitization failed: {hits or vhits}")
    print(f"Saved & verified clean Excel: {xlsx_path} (forbidden_hits=0)", flush=True)

    # ---- Manuscript-ready Markdown + clean DOCX for Tables 2 & 3 ----
    md_lines = [
        "# Manuscript Core Results Tables (Table 2 & Table 3)",
        "",
        "## Table 2. Internal (`PTB-XL Fold 10`, N = 1,888) and Blinded External (`SPH`, N = 21,275) Diagnostic Performance",
        "",
        "| Class | SPH n (%) | SE-ResNet1D (P2) AUROC (95% CI) | Inception1D (P2) AUROC (95% CI) | ΔAUROC (Holm p) | SE-ResNet1D AUPRC | Cal. Slope / Int. | OOF Spec=0.95 Actual Sens / Spec | SPH ROC Sens @ Spec=0.95 |",
        "|---|---:|---|---|---|---:|---|---|---:|",
    ]
    for c in CLASSES_13:
        ss, ins, dl = se_s[c], inc_s[c], dl_s[c]
        p_str = "<0.001" if dl["p_holm"] < 0.001 else f"{dl['p_holm']:.4f}"
        md_lines.append(
            f"| `{c}` | {ss['n_pos']} ({ss['prevalence_pct']:.2f}%) | "
            f"{ss['auroc']:.4f} ({ss['auroc_ci95'][0]:.4f}–{ss['auroc_ci95'][1]:.4f}) | "
            f"{ins['auroc']:.4f} ({ins['auroc_ci95'][0]:.4f}–{ins['auroc_ci95'][1]:.4f}) | "
            f"{dl['delta']:+.4f} ({p_str}) | {ss['auprc']:.4f} | "
            f"{ss['cal_slope']:.2f} / {ss['cal_intercept']:+.2f} | "
            f"{ss['oof_spec95_actual_sens']:.3f} / {ss['oof_spec95_actual_spec']:.3f} | "
            f"{ss['sph_own_roc_sens_at_spec95']:.3f} |"
        )
    md_lines.append(
        f"| **Macro-Average** | **21,275** | "
        f"**{m_se_s['macro_auroc']:.4f} ({m_se_s['macro_auroc_ci95'][0]:.4f}–{m_se_s['macro_auroc_ci95'][1]:.4f})** | "
        f"**{m_inc_s['macro_auroc']:.4f} ({m_inc_s['macro_auroc_ci95'][0]:.4f}–{m_inc_s['macro_auroc_ci95'][1]:.4f})** | "
        f"**{m_cmp['delta']:+.4f} ({m_cmp['p_two_sided']:.4f})** | **{m_se_s['macro_auprc']:.4f}** | "
        f"— | — | — |"
    )
    md_lines.extend([
        "",
        "## Table 3. SPH All-Comers Safety Evaluation (N = 24,666; QC-Pass = 24,515; QC Rejection = 0.61%)",
        "",
        "| Cohort Stratum | n | NORM FP Before HR Rule | After Locked Primary HR Rule (<60/>100 bpm) | After Comparator (HR + RR>160ms) | SA Advisory Flagged | Any 12-Class Alarm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, v in rows_t3:
        md_lines.append(
            f"| {label} | {v['n']} | {v['norm_pred_before_hr_pct']:.2f}% | "
            f"{v['norm_pred_after_hr_only_pct']:.2f}% | {v['norm_pred_after_hr_plus_rr_pct']:.2f}% | "
            f"{v['sa_advisory_flagged_pct']:.2f}% | {v['any_12abn_alarm_pct']:.2f}% |"
        )
    md_lines.append(
        f"| **True NORM Cost Audit (Sensitivity / Override)** | **{tn['n_true_norm_allcomers']}** | "
        f"**{tn['norm_sensitivity_before_hr_pct']:.2f}%** | "
        f"**{tn['norm_sensitivity_after_hr_only_pct']:.2f}% (-{tn['true_norm_overridden_by_hr_only_pct']:.2f}%)** | "
        f"**{tn['norm_sensitivity_after_hr_plus_rr_pct']:.2f}% (-{tn['true_norm_overridden_by_hr_plus_rr_pct']:.2f}%)** | "
        f"**{tn['true_norm_sa_advisory_pct']:.2f}%** | — |"
    )

    md_path = os.path.join(PAPER_DIR, "Tables_2_3_Manuscript_Ready.md")
    docx_path = os.path.join(PAPER_DIR, "Tables_2_3_Manuscript_Ready.docx")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    md_to_docx(md_path, docx_path)


def build_figures(sph, se_m2):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E2E6EA",
        "grid.linewidth": 0.6,
    })

    # Load SPH primary labels & saved union probs
    df_p = pd.read_csv(SPH_PRIMARY_CSV, usecols=["tar_member"] + LABEL_COLS)
    with h5py.File(SPH_H5, "r") as hf:
        union_members = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in hf["tar_members"][:]]
    m2u = {m: i for i, m in enumerate(union_members)}
    p_idx = np.array([m2u[m] for m in df_p["tar_member"]], dtype=np.int64)
    y_p = df_p[LABEL_COLS].to_numpy(dtype=np.int32)
    se_p2 = np.load(os.path.join(SPH_DIR, "sph_union_se_p2.npy"))[p_idx]

    t1 = sph["tier1_primary_13class"]
    se_s = t1["se_resnet1d_protocol2_primary"]["per_class"]
    inc_s = t1["inception1d_protocol2_primary"]["per_class"]
    dl_s = t1["paired_comparison_se_vs_inc_p2"]["per_class_delong"]

    # ---- Figure 1: SPH 13-Class ROC Curves + Paired Model Comparison ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    cmap = plt.get_cmap("tab20")
    for ci, cname in enumerate(CLASSES_13):
        fpr, tpr, _ = roc_curve(y_p[:, ci], se_p2[:, ci])
        auc_v = se_s[cname]["auroc"]
        lw = 2.0 if cname in ("NORM", "MI", "STTC", "AFIB_AFL", "PVC", "PAC") else 1.4
        ax1.plot(fpr, tpr, lw=lw, color=cmap(ci % 20), label=f"{cname} ({auc_v:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="#999999", lw=1.0)
    ax1.set_xlim(-0.01, 1.0)
    ax1.set_ylim(0.0, 1.01)
    ax1.set_xlabel("1 - Specificity (False Positive Rate)", fontsize=10.5)
    ax1.set_ylabel("Sensitivity (True Positive Rate)", fontsize=10.5)
    ax1.set_title("A. SE-ResNet1D (Locked P2) 13-Class ROC on Blinded SPH (N = 21,275)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.2, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    y_pos = np.arange(len(CLASSES_13))
    se_aucs = [se_s[c]["auroc"] for c in CLASSES_13]
    inc_aucs = [inc_s[c]["auroc"] for c in CLASSES_13]
    h = 0.36
    ax2.barh(y_pos - h / 2, se_aucs, height=h, color=NAVY, label=f"SE-ResNet1D (Macro {t1['se_resnet1d_protocol2_primary']['macro_auroc']:.4f})")
    ax2.barh(y_pos + h / 2, inc_aucs, height=h, color=TEAL, alpha=0.85, label=f"Inception1D 100Hz (Macro {t1['inception1d_protocol2_primary']['macro_auroc']:.4f})")
    for ci, c in enumerate(CLASSES_13):
        ph = dl_s[c]["p_holm"]
        if ph < 0.05:
            star = "***" if ph < 0.001 else ("**" if ph < 0.01 else "*")
            mx = max(se_aucs[ci], inc_aucs[ci])
            ax2.text(min(mx + 0.004, 0.998), ci, star, va="center", ha="left", fontsize=9.5, fontweight="bold", color=TERRA)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(CLASSES_13, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.85, 1.018)
    ax2.set_xlabel("External Validation AUROC (SPH)", fontsize=10.5)
    ax2.set_title("B. Model Comparison (Paired DeLong, *Holm p < 0.05)", fontsize=11, fontweight="bold", pad=28)
    ax2.grid(True, axis="x", alpha=0.7)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=8.4, frameon=False)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Fig1_SPH_13Class_ROC_Curves.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Calibration Reliability Diagrams (9 adequately powered primary classes) ----
    cal_classes = ["NORM", "STTC", "RBBB", "PVC", "AFIB_AFL", "PAC", "MI", "1AVB", "LVH"]
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.5))
    bins = np.linspace(0.0, 1.0, 11)
    for ax, cname in zip(axes.flat, cal_classes):
        ci = CLASSES_13.index(cname)
        yt = y_p[:, ci]
        yp = se_p2[:, ci]
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (yp >= b0) & (yp < b1 if b1 < 1.0 else yp <= b1)
            if mask.sum() >= 10:
                xs.append(float(np.mean(yp[mask])))
                ys.append(float(np.mean(yt[mask])))
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.0, label="Ideal")
        ax.plot(xs, ys, "-o", color=NAVY, lw=1.8, ms=4.5, label="SE-ResNet1D (P2)")
        s = se_s[cname]
        ax.set_title(f"{cname} (n={s['n_pos']})", fontsize=10.5, fontweight="bold")
        ax.text(
            0.04, 0.80,
            f"Slope={s['cal_slope']:.2f}\nInt.={s['cal_intercept']:+.2f}\nECE={s['ece']:.4f}",
            fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor="#CCCCCC"),
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.6)
    for ax in axes[2, :]:
        ax.set_xlabel("Predicted Calibrated Probability", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed Event Frequency", fontsize=9.5)
    fig.suptitle("Calibration Reliability Diagrams on Blinded SPH Primary Cohort (N = 21,275)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Fig2_SPH_Calibration_Reliability.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: Windowing Gain (P2 vs P1) + SPH All-Comers HR/RR Safety ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: Paroxysmal AUPRC gain on extended (>10s) recordings (Dev OOF vs Blinded SPH)
    parox = ["PVC", "PAC", "2AVB"]
    x = np.arange(len(parox))
    w = 0.20
    dev_d_auc = [se_m2["parox_extended_auroc_delta_p2_minus_p1"][c] for c in parox]
    dev_d_ap = [se_m2["parox_extended_auprc_delta_p2_minus_p1"][c] for c in parox]
    w_sph = t1["windowing_comparison_se_p2_vs_p1_paroxysmal"]
    sph_d_auc = [w_sph[c]["ext_gt10s_delong"]["delta"] for c in parox]
    sph_d_ap = [w_sph[c]["ext_gt10s_delta_auprc"] for c in parox]

    ax1.bar(x - 1.5 * w, dev_d_auc, width=w, color=NAVY, label="Dev OOF >10s ΔAUROC")
    ax1.bar(x - 0.5 * w, dev_d_ap, width=w, color=TEAL, label="Dev OOF >10s ΔAUPRC")
    ax1.bar(x + 0.5 * w, sph_d_auc, width=w, color=SLATE, label="Blinded SPH >10s ΔAUROC")
    ax1.bar(x + 1.5 * w, sph_d_ap, width=w, color=TERRA, label="Blinded SPH >10s ΔAUPRC")
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(parox, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Gain (Protocol 2 Multi-Window − Protocol 1 Single-Window)", fontsize=10)
    ax1.set_title("A. Multi-Window Gain on Extended (>10 s) Paroxysmal Classes", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.7)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    # Panel B: SPH All-Comers Safety (NORM FP reduction vs True-NORM override cost)
    ac = sph["tier3_all_comers_safety"]["se_resnet1d_p2"]
    sb = ac["pure_sinus_breakdown"]
    tn = ac["true_norm_cost_audit"]
    cats = ["All Pure Sinus\n(n=2,699)", "Pure SB\n(n=1,488)", "Pure ST\n(n=367)", "Pure SA\n(n=1,086)", "True NORM\nOverride Cost\n(n=13,290)"]
    before = [
        sb["all_pure_sinus_2699"]["norm_pred_before_hr_pct"],
        sb["pure_SB_AHA22"]["norm_pred_before_hr_pct"],
        sb["pure_ST_AHA21"]["norm_pred_before_hr_pct"],
        sb["pure_SA_AHA23"]["norm_pred_before_hr_pct"],
        0.0,
    ]
    after_hr = [
        sb["all_pure_sinus_2699"]["norm_pred_after_hr_only_pct"],
        sb["pure_SB_AHA22"]["norm_pred_after_hr_only_pct"],
        sb["pure_ST_AHA21"]["norm_pred_after_hr_only_pct"],
        sb["pure_SA_AHA23"]["norm_pred_after_hr_only_pct"],
        tn["true_norm_overridden_by_hr_only_pct"],
    ]
    after_hrrr = [
        sb["all_pure_sinus_2699"]["norm_pred_after_hr_plus_rr_pct"],
        sb["pure_SB_AHA22"]["norm_pred_after_hr_plus_rr_pct"],
        sb["pure_ST_AHA21"]["norm_pred_after_hr_plus_rr_pct"],
        sb["pure_SA_AHA23"]["norm_pred_after_hr_plus_rr_pct"],
        tn["true_norm_overridden_by_hr_plus_rr_pct"],
    ]
    x2 = np.arange(len(cats))
    w2 = 0.26
    ax2.bar(x2 - w2, before, width=w2, color="#9AA8B6", label="Before HR Rule (CNN Only)")
    ax2.bar(x2, after_hr, width=w2, color=NAVY, label="Locked Primary HR Rule (<60/>100 bpm)")
    ax2.bar(x2 + w2, after_hrrr, width=w2, color=TERRA, label="Comparator (HR + RR>160ms)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(0, 76)
    ax2.set_ylabel("Percentage (%)", fontsize=10)
    ax2.set_title("B. SPH All-Comers Safety: NORM FP Reduction vs True-NORM Cost", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"Fig3_Windowing_Gain_and_AllComers_Safety.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 publication-grade figures (PNG 300 DPI + vector PDF) to {FIG_DIR}", flush=True)


def main() -> None:
    with open(os.path.join(SE_DIR, "ptbxl_fold10_internal_test_report.json"), "r", encoding="utf-8") as f:
        se_f10 = json.load(f)
    with open(os.path.join(INC_DIR, "ptbxl_fold10_internal_test_report.json"), "r", encoding="utf-8") as f:
        inc_f10 = json.load(f)
    with open(os.path.join(INC_DIR, "ptbxl_fold10_paired_comparison_vs_se_resnet1d.json"), "r", encoding="utf-8") as f:
        f10_pair = json.load(f)
    with open(os.path.join(SPH_DIR, "sph_external_validation_full_report.json"), "r", encoding="utf-8") as f:
        sph = json.load(f)
    with open(os.path.join(SE_DIR, "m2_s3_oof_window_comparison.json"), "r", encoding="utf-8") as f:
        se_m2 = json.load(f)
    with open(HR_JSON, "r", encoding="utf-8") as f:
        hr_val = json.load(f)

    build_excel_and_markdown(se_f10, inc_f10, f10_pair, sph, se_m2, hr_val)
    build_figures(sph, se_m2)


if __name__ == "__main__":
    main()
