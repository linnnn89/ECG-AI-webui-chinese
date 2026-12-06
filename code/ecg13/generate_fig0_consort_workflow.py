"""
Generate minimalist top-journal (BMJ / Nature Medicine style) Figure 1:
  A. Six-Cohort Eligibility, Quality Control, and Cohort Partitioning (123,177 -> 88,238)
  B. Hierarchical Hybrid Modeling, Pre-Unblinding Lock, and External Validation

Restrained palette: pure white, subtle cool slate (#F8FAFC / #475569), single primary
editorial navy (#1E3A5F / #F0F5FA), and muted crimson text accent only for key gates.
Zero dashed divider lines; zero internal protocol codes (no C4/S1/M2/M7).
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.environ.get(
    "ECG_AI_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
OUT_DIR = os.path.join(ROOT, "study paper", "figures")
OUT_PAIRS = [
    (os.path.join(OUT_DIR, "Figure_1_Study_Workflow_and_CONSORT.png"),
     os.path.join(OUT_DIR, "Figure_1_Study_Workflow_and_CONSORT.pdf")),
    (os.path.join(OUT_DIR, "Fig0_Study_Workflow_and_CONSORT.png"),
     os.path.join(OUT_DIR, "Fig0_Study_Workflow_and_CONSORT.pdf")),
]


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#FFFFFF",
    ec: str = "#94A3B8",
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    lw: float = 0.95,
    title_fs: float = 8.4,
    body_fs: float = 7.2,
    radius: float = 0.006,
    ha: str = "center",
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0 if ha == "center" else x + 0.012
    if body:
        title_y = y + (h * 0.80 if h > 0.14 else h * 0.71)
        body_y = y + (h * 0.37 if h > 0.14 else h * 0.30)
        ax.text(
            cx, title_y, title,
            ha=ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=3,
        )
        ax.text(
            cx, body_y, body,
            ha=ha, va="center", fontsize=body_fs,
            color=body_color, linespacing=1.28, zorder=3,
        )
    else:
        ax.text(
            cx, y + h / 2.0, title,
            ha=ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, linespacing=1.25, zorder=3,
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.05):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=10,
        linewidth=lw, color=color, zorder=4,
    )
    ax.add_patch(arr)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42

    fig = plt.figure(figsize=(15.5, 9.4), dpi=300, facecolor="white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Restrained top-journal palette (monochromatic slate + single editorial navy)
    NAVY = "#1E3A5F"
    NAVY_SOFT = "#F1F5F9"
    WHITE = "#FFFFFF"
    SLATE_SOFT = "#F8FAFC"
    BORDER = "#CBD5E1"
    BORDER_DARK = "#64748B"
    TEXT_MAIN = "#0F172A"
    TEXT_SUB = "#475569"
    GATE_TXT = "#881337"
    GATE_BG = "#FDF2F4"
    GATE_EC = "#E2B4BD"

    # Panel Headers (clean typographic separation; no dashed divider line)
    ax.text(
        0.02, 0.968,
        "A   Six-cohort eligibility, quality control, and cohort partitioning",
        fontsize=10.8, fontweight="bold", color=TEXT_MAIN, ha="left", va="center",
    )
    ax.text(
        0.545, 0.968,
        "B   Hierarchical hybrid modeling, pre-unblinding lock, and external validation",
        fontsize=10.8, fontweight="bold", color=TEXT_MAIN, ha="left", va="center",
    )

    # =========================================================================
    # PANEL A (x: 0.02 .. 0.505)
    # =========================================================================
    draw_box(
        ax, 0.02, 0.842, 0.482, 0.096,
        "Open-Access 12-Lead ECG Pool (6 Centers; N = 123,177)",
        "PTB-XL (21,799)  |  Chapman-Ningbo (45,152)  |  CPSC 2018 Extra (3,453)\n"
        "CPSC 2018 (6,877)  |  ZZU-ZUA 2026 (20,126)  |  SPH External Validation (25,770)",
        fc=NAVY_SOFT, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB,
        lw=1.15, title_fs=8.6, body_fs=7.2,
    )

    stages = [
        ("Stage 1–2: Eligibility & Signal Spec", "Remaining: 120,160 ECGs",
         "Excluded: 3,017", "Age <18 y or unknown: 2,983\nNon-12-lead / <10 s / non-500 Hz: 34", False),
        ("Stage 3a: Paced Rhythm Exclusion", "Remaining: 118,678 ECGs",
         "Excluded: 1,482 (Paced)", "PTB-XL: 300 | Chapman: 1,179\nCPSC Extra: 3 | Others: 0", True),
        ("Stage 3b: 13-Class Boundary Filter", "Remaining: 94,074 ECGs",
         "Excluded: 24,604", "Out-of-scope-only, U-wave, or\nambiguous AVB (retained in SPH All-Comers)", False),
        ("Stage 4: Waveform QC (QC-1 to QC-4)", "Remaining: 92,727 ECGs",
         "Excluded: 1,347", "Flatline >=2 s, saturation >=20 mV,\nor post-0.5 Hz extreme artifact", False),
        ("Stage 5: Deduplication & Index ECG", "Retained: 88,238 ECGs (100% conserved)",
         "Excluded: 4,489", "Exact SHA-256 & 12-lead near-duplicates;\nSPH 1-patient-1-earliest-ECG rule", False),
    ]

    y_top = 0.742
    step_y = 0.105
    box_h = 0.080
    prev_y = 0.842
    stem_cx = 0.135

    for idx, (st_title, st_body, ex_title, ex_body, is_gate) in enumerate(stages):
        y = y_top - idx * step_y
        is_last = idx == len(stages) - 1
        draw_box(
            ax, 0.02, y, 0.23, box_h,
            st_title, st_body,
            fc=NAVY_SOFT if is_last else WHITE,
            ec=NAVY if is_last else BORDER_DARK,
            title_color=NAVY if is_last else TEXT_MAIN,
            body_color=TEXT_SUB,
            lw=1.15 if is_last else 0.9,
            title_fs=7.8, body_fs=7.1,
        )
        draw_box(
            ax, 0.282, y, 0.22, box_h,
            ex_title, ex_body,
            fc=GATE_BG if is_gate else SLATE_SOFT,
            ec=GATE_EC if is_gate else BORDER,
            title_color=GATE_TXT if is_gate else TEXT_MAIN,
            body_color=TEXT_SUB,
            lw=0.9, title_fs=7.7, body_fs=6.9,
        )
        draw_arrow(ax, stem_cx, prev_y, stem_cx, y + box_h, color=NAVY, lw=1.05)
        draw_arrow(ax, 0.25, y + box_h / 2.0, 0.282, y + box_h / 2.0, color=BORDER_DARK, lw=0.95)
        prev_y = y

    # Anti-leakage verification strip
    y_banner = 0.236
    draw_box(
        ax, 0.02, y_banner, 0.482, 0.056,
        "Cross-Cohort Anti-Leakage Verification: Passed",
        "0 Exact SHA-256 Collisions (88,238 ECGs)  |  0 Confirmed Near-Duplicates (1.64B SPH–Dev Pairs)",
        fc=SLATE_SOFT, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB,
        title_fs=7.6, body_fs=6.9, lw=1.0,
    )
    draw_arrow(ax, stem_cx, prev_y, stem_cx, y_banner + 0.056, color=NAVY, lw=1.05)

    # Bottom 3 cohort role boxes
    y_bot = 0.036
    bot_h = 0.170
    draw_box(
        ax, 0.02, y_bot, 0.164, bot_h,
        "Development Pool\n(n = 65,075)",
        "5-Fold Grouped CV:\n• PTB-XL F1–9: 17,147\n• Chapman: 25,662\n• CPSC Extra: 3,274\n• CPSC 2018*: 6,034\n• ZZU-ZUA*: 12,958",
        fc=WHITE, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.05, title_fs=7.8, body_fs=6.8,
    )
    draw_box(
        ax, 0.196, y_bot, 0.136, bot_h,
        "Internal Test\n(n = 1,888)",
        "PTB-XL Fold 10\n• 1,652 unique patients\n• 0 patient overlap\n• Patient-clustered\n  bootstrap inference",
        fc=WHITE, ec=BORDER_DARK, title_color=TEXT_MAIN, body_color=TEXT_SUB, lw=1.0, title_fs=7.8, body_fs=6.8,
    )
    draw_box(
        ax, 0.344, y_bot, 0.158, bot_h,
        "Blinded External\n(SPH; N = 21,275)",
        "1 patient = 1 index ECG\n• Pure 13-class: 19,401\n• Comorbid: 1,874\n+ All-Comers Safety:\n  24,666 (QC: 24,515)",
        fc=NAVY_SOFT, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.2, title_fs=7.8, body_fs=6.8,
    )

    draw_arrow(ax, 0.102, y_banner, 0.102, y_bot + bot_h, color=NAVY, lw=1.05)
    draw_arrow(ax, 0.264, y_banner, 0.264, y_bot + bot_h, color=BORDER_DARK, lw=1.05)
    draw_arrow(ax, 0.423, y_banner, 0.423, y_bot + bot_h, color=NAVY, lw=1.05)

    ax.text(
        0.02, 0.014,
        "*Partial-label cohorts supervised via sample-level 13-channel masked binary cross-entropy (unobserved classes masked out).",
        fontsize=6.6, color=TEXT_SUB, ha="left", va="center", style="italic",
    )

    # =========================================================================
    # PANEL B (x: 0.545 .. 0.980)
    # =========================================================================
    bx = 0.545
    bw = 0.435
    bcx = bx + bw / 2.0

    draw_box(
        ax, bx, 0.842, bw, 0.096,
        "1. Standardized Diagnostic Preprocessing",
        "• Standard 12-lead (I–V6), 500 Hz, physical millivolts (per-record Z-score disabled)\n"
        "• Zero-phase 2nd-order Butterworth bandpass (0.05–150 Hz) before windowing\n"
        "• Pre-training Einthoven/Goldberger residual and 6-center PSD checks passed",
        fc=WHITE, ec=BORDER_DARK, title_color=TEXT_MAIN, body_color=TEXT_SUB, title_fs=8.3, body_fs=7.1,
    )

    draw_box(
        ax, bx, 0.706, bw, 0.104,
        "2. 13-Class Multi-Label Deep Learning (5-Fold Grouped CV; n = 65,075)",
        "• Primary: SE-ResNet1D (34-layer, dual Avg+Max pool, 16.8M params, 500 Hz)\n"
        "• Comparator: Inception1D (Strodthoff 2021 benchmark, 0.48M params, 100 Hz)\n"
        "• Unweighted masked BCE loss, prevalence bias init, per-fold early stopping",
        fc=NAVY_SOFT, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.1, title_fs=8.3, body_fs=7.1,
    )
    draw_arrow(ax, bcx, 0.842, bcx, 0.810, color=NAVY, lw=1.05)

    draw_box(
        ax, bx, 0.556, 0.21, 0.116,
        "3a. OOF Recalibration\n& Threshold Selection",
        "Per-class 2-parameter Platt\nscaling on 5-fold OOF:\nECE 0.0057 -> 0.0024\nFix F1 & Spec = 0.90 / 0.95",
        fc=WHITE, ec=BORDER_DARK, title_color=TEXT_MAIN, body_color=TEXT_SUB, title_fs=7.8, body_fs=6.9,
    )
    draw_box(
        ax, bx + 0.225, 0.556, 0.21, 0.116,
        "3b. Pre-Specified OOF\nWindow Selection",
        "Protocol 2 selected over P1:\n• Max-pool: 2AVB, PVC, PAC\n• Mean-pool: 9 sustained\n• Min-pool: NORM (5 s stride)",
        fc=WHITE, ec=BORDER_DARK, title_color=TEXT_MAIN, body_color=TEXT_SUB, title_fs=7.8, body_fs=6.9,
    )
    draw_arrow(ax, bx + 0.105, 0.706, bx + 0.105, 0.672, color=NAVY, lw=1.05)
    draw_arrow(ax, bx + 0.330, 0.706, bx + 0.330, 0.672, color=NAVY, lw=1.05)

    draw_box(
        ax, bx, 0.422, bw, 0.098,
        "4. Deterministic Ventricular-Rate & RR-Interval Post-Processing",
        "• Decouples sinus rate variants (SB / ST / SA) from CNN supervision\n"
        "• Primary rule: HR <60 or >100 bpm overrides candidate NORM -> 0\n"
        "• RR range >160 ms flagged as advisory (Chapman validation: 99.96% QRS detection)",
        fc=SLATE_SOFT, ec=BORDER_DARK, title_color=TEXT_MAIN, body_color=TEXT_SUB, title_fs=8.2, body_fs=7.1,
    )
    draw_arrow(ax, bx + 0.105, 0.556, bx + 0.105, 0.520, color=BORDER_DARK, lw=1.05)
    draw_arrow(ax, bx + 0.330, 0.556, bx + 0.330, 0.520, color=BORDER_DARK, lw=1.05)

    draw_box(
        ax, bx, 0.316, bw, 0.068,
        "5. Pre-Unblinding Local SHA-256 Lock Gate",
        "30 frozen artifacts hashed (weights, Platt params, thresholds, HR rules, eval scripts) prior to SPH access",
        fc=GATE_BG, ec=GATE_EC, title_color=GATE_TXT, body_color=TEXT_SUB, title_fs=8.2, body_fs=7.0, lw=1.15,
    )
    draw_arrow(ax, bcx, 0.422, bcx, 0.384, color=BORDER_DARK, lw=1.05)

    y_t = 0.036
    th = 0.240
    tw = 0.137
    gap = 0.012
    draw_box(
        ax, bx, y_t, tw, th,
        "Tier 1: Primary\n(N = 21,275)",
        "SE-ResNet1D (P2):\n• Macro-AUROC 0.9787\n• Macro-AUPRC 0.7420\n• Sample-F1 0.8256\n• vs Inception1D:\n  +0.0102 (p = 0.0005)\n• P2 vs P1 (>10 s):\n  PVC +0.032, PAC +0.034",
        fc=NAVY_SOFT, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.1, title_fs=7.8, body_fs=6.7,
    )
    draw_box(
        ax, bx + tw + gap, y_t, tw, th,
        "Tier 2: Subgroups\n(Exploratory)",
        "• Pure 13-class (19,401):\n  Macro-AUROC 0.9783\n• Comorbid (1,874):\n  Macro-AUROC 0.9675\n• CRBBB Sens 98.1% vs\n  IRBBB Sens 36.4%\n• AFIB 99.4% vs\n  AFLT 84.6%",
        fc=WHITE, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.0, title_fs=7.8, body_fs=6.7,
    )
    draw_box(
        ax, bx + 2 * (tw + gap), y_t, tw, th,
        "Tier 3: All-Comers\n(N = 24,666)",
        "• QC pass: 24,515\n  (0.61% rejected)\n• HR detect: 100.0%\n• Pure sinus (2,699):\n  NORM FP 40.9% ->\n  22.1% (HR) / 9.2% (+RR)\n• True NORM cost:\n  1.59% (HR) / 4.08%",
        fc=WHITE, ec=NAVY, title_color=NAVY, body_color=TEXT_SUB, lw=1.0, title_fs=7.8, body_fs=6.7,
    )

    draw_arrow(ax, bx + tw / 2, 0.316, bx + tw / 2, y_t + th, color=NAVY, lw=1.05)
    draw_arrow(ax, bx + tw + gap + tw / 2, 0.316, bx + tw + gap + tw / 2, y_t + th, color=NAVY, lw=1.05)
    draw_arrow(ax, bx + 2 * (tw + gap) + tw / 2, 0.316, bx + 2 * (tw + gap) + tw / 2, y_t + th, color=NAVY, lw=1.05)

    for png_p, pdf_p in OUT_PAIRS:
        fig.savefig(png_p, dpi=300, facecolor="white")
        fig.savefig(pdf_p, facecolor="white", metadata={"Creator": "", "Producer": "", "Author": ""})
    plt.close(fig)
    print("Saved minimalist Figure 1 pairs.")


if __name__ == "__main__":
    main()
