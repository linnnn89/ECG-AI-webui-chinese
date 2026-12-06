"""
Calculate expected 95% CI precision for blinded external validation on SPH (N = 21,275)
following Riley et al. (Stat Med 2021; BMJ 2024 Part 3: e074821).

Uses ONLY frozen aggregate class event counts from ALL_6_COHORTS_SUMMARY.md;
never touches SPH waveforms or record-level labels.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

# Frozen SPH Primary 13-Class External Validation Cohort (N = 21,275, 1 patient = 1 index ECG)
SPH_N = 21275

SPH_CLASS_EVENTS: List[tuple[str, str, int]] = [
    ("NORM", "Normal ECG", 13345),
    ("MI", "Myocardial infarction", 239),
    ("STTC", "ST-T wave abnormalities", 4804),
    ("LVH", "Left ventricular hypertrophy", 195),
    ("LBBB", "Left bundle branch block", 79),
    ("RBBB", "Right bundle branch block", 1854),
    ("1AVB", "First-degree AV block", 225),
    ("2AVB", "Second-degree AV block", 41),
    ("3AVB", "Third-degree AV block", 19),
    ("WPW", "Ventricular pre-excitation / WPW", 26),
    ("AFIB_AFL", "Atrial fibrillation or flutter", 668),
    ("PVC", "Premature ventricular contraction", 993),
    ("PAC", "Premature atrial contraction", 506),
]


def auroc_se_hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley-McNeil / Riley (2021) closed-form SE for expected c-statistic."""
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    var = (
        auc * (1.0 - auc)
        + (n_pos - 1) * (q1 - auc * auc)
        + (n_neg - 1) * (q2 - auc * auc)
    ) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def auroc_ci_logit(auc: float, se: float) -> tuple[float, float, float]:
    """Logit-scale 95% CI for AUROC (Newcombe/Riley recommendation near 1.0)."""
    z = 1.959963984540054
    logit_auc = math.log(auc / (1.0 - auc))
    se_logit = se / (auc * (1.0 - auc))
    lo = float(expit(logit_auc - z * se_logit))
    hi = float(expit(logit_auc + z * se_logit))
    return lo, hi, hi - lo


def oe_ratio_ci(n_total: int, n_pos: int) -> tuple[float, float, float, float]:
    """Riley (2021 / BMJ 2024 Part 3) SE and 95% CI for O/E ratio (centered at 1.0)."""
    phi = n_pos / n_total
    se_log_oe = math.sqrt((1.0 - phi) / (n_total * phi))
    z = 1.959963984540054
    lo = math.exp(-z * se_log_oe)
    hi = math.exp(+z * se_log_oe)
    return se_log_oe, lo, hi, hi - lo


def calibration_slope_se(n_total: int, phi: float, expected_auc: float) -> tuple[float, float]:
    """
    Riley et al. (Stat Med 2021; BMJ 2024 Part 3) asymptotic SE for calibration slope
    under the normal linear predictor (LP) model:
      LP ~ Normal(mu_LP, sigma_LP^2), with sigma_LP = sqrt(2) * Phi^{-1}(AUROC)
      (exact under equal-variance binormal model; standard Riley approximation),
      and mu_LP solved so that E[expit(LP)] = phi.
      Fisher information for logistic recalibration logit(p) = alpha + beta * LP
      at true (alpha=0, beta=1):
        I_00 = E[w], I_01 = E[w * LP], I_11 = E[w * LP^2], w = p(1-p).
      Var(beta_hat) = (1 / N) * I_00 / (I_00 * I_11 - I_01^2).
    """
    sigma_lp = math.sqrt(2.0) * float(norm.ppf(expected_auc))

    def mean_prob(mu: float) -> float:
        def integrand(z_val: float) -> float:
            return float(expit(mu + sigma_lp * z_val) * norm.pdf(z_val))
        val, _ = quad(integrand, -8.0, 8.0, epsabs=1e-10, epsrel=1e-10)
        return val

    mu_lp = brentq(lambda m: mean_prob(m) - phi, -20.0, 20.0, xtol=1e-10)

    def fisher_moment(power: int) -> float:
        def integrand(z_val: float) -> float:
            lp = mu_lp + sigma_lp * z_val
            p = float(expit(lp))
            w = p * (1.0 - p)
            return w * (lp ** power) * float(norm.pdf(z_val))
        val, _ = quad(integrand, -8.0, 8.0, epsabs=1e-10, epsrel=1e-10)
        return val

    i00 = fisher_moment(0)
    i01 = fisher_moment(1)
    i11 = fisher_moment(2)
    det = i00 * i11 - i01 * i01
    se_slope = math.sqrt(i00 / (n_total * det))
    ci_width = 2.0 * 1.959963984540054 * se_slope
    return se_slope, ci_width


def main() -> None:
    root = os.environ.get(
        "ECG_AI_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
    )
    out_dir = os.path.join(root, "study paper")
    os.makedirs(out_dir, exist_ok=True)

    rows: List[Dict] = []
    for cls, name, n_pos in SPH_CLASS_EVENTS:
        n_neg = SPH_N - n_pos
        phi = n_pos / SPH_N

        # Expected AUROC = 0.90 (conservative) and 0.95 (target)
        se_auc_90 = auroc_se_hanley_mcneil(0.90, n_pos, n_neg)
        lo_90, hi_90, w_90 = auroc_ci_logit(0.90, se_auc_90)

        se_auc_95 = auroc_se_hanley_mcneil(0.95, n_pos, n_neg)
        lo_95, hi_95, w_95 = auroc_ci_logit(0.95, se_auc_95)

        se_log_oe, oe_lo, oe_hi, oe_w = oe_ratio_ci(SPH_N, n_pos)

        se_slope_90, slope_w_90 = calibration_slope_se(SPH_N, phi, 0.90)
        se_slope_95, slope_w_95 = calibration_slope_se(SPH_N, phi, 0.95)

        # Precision tier per Riley BMJ 2024 Part 3 guidance:
        # Target precision benchmarks: AUROC 95% CI width <= 0.10, O/E width <= 0.30, Slope width <= 0.40
        if n_pos >= 200:
            tier = "High-precision primary"
        elif n_pos >= 100:
            tier = "Adequate-precision primary"
        else:
            tier = "Low-prevalence exploratory (<100 events)"

        rows.append({
            "class_code": cls,
            "clinical_name": name,
            "sph_n_total": SPH_N,
            "sph_events": n_pos,
            "sph_prevalence_pct": round(phi * 100.0, 3),
            "auc90_se": round(se_auc_90, 4),
            "auc90_ci95_lo": round(lo_90, 4),
            "auc90_ci95_hi": round(hi_90, 4),
            "auc90_ci95_width": round(w_90, 4),
            "auc95_se": round(se_auc_95, 4),
            "auc95_ci95_lo": round(lo_95, 4),
            "auc95_ci95_hi": round(hi_95, 4),
            "auc95_ci95_width": round(w_95, 4),
            "oe_se_log": round(se_log_oe, 4),
            "oe_ci95_lo": round(oe_lo, 3),
            "oe_ci95_hi": round(oe_hi, 3),
            "oe_ci95_width": round(oe_w, 3),
            "slope_at_auc90_se": round(se_slope_90, 4),
            "slope_at_auc90_ci95_width": round(slope_w_90, 3),
            "slope_at_auc95_se": round(se_slope_95, 4),
            "slope_at_auc95_ci95_width": round(slope_w_95, 3),
            "precision_tier": tier,
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "Riley_External_Validation_Precision_SPH.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"Saved: {csv_path}")
    print(df[[
        "class_code", "sph_events", "sph_prevalence_pct",
        "auc90_ci95_width", "auc95_ci95_width",
        "oe_ci95_width", "slope_at_auc90_ci95_width", "precision_tier"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
