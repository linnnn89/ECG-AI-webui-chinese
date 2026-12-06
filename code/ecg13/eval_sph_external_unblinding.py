"""
D3 Step 2: One-Shot Blinded External Validation on SPH (Shandong Provincial Hospital).
Strictly uses pre-unblinding locked weights, Platt recalibration parameters, Protocol 2 &
Protocol 1 thresholds, and deterministic HR/RR rule module (verified against lock manifest).

Evaluates:
  - Tier 1: SPH Primary 13-class cohort (N=21,275, 1 patient=1 earliest index ECG)
      * SE-ResNet1D (P2 primary & P1 sensitivity) vs Inception1D (P2 primary & P1 sensitivity)
      * Paired bootstrap (2,000 resamples) for Macro-AUROC/AUPRC/ECE/F1 + exact paired DeLong
        (with Holm adjustment) for all 13 per-class AUROC comparisons
      * Strict separation of OOF-frozen Spec=0.90/0.95 actual SPH Sens/Spec vs SPH ROC Sens
      * Calibration slope, intercept, ECE, Brier score
  - Tier 2: Subgroups (Pure 19,401 vs Comorbid 1,874; Sex; Age strata; IRBBB vs CRBBB, AFIB vs AFLT)
  - Tier 3: SPH All-Comers Safety Cohort (N=24,666; QC-pass 24,515)
      * Before vs After Primary locked HR rule (<60/>100 bpm override, RR>160ms advisory)
        and Secondary comparator (HR + RR>160ms override)
      * Both benefit (NORM FP reduction on 2,699 pure sinus variants + SB/ST/SA breakdown) AND
        cost (true-NORM override rate on true NORM records)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.dataset import CLASSES_13, LABEL_COLS
from ecg13.eval_oof_and_internal_test import (
    PAROXYSMAL_CLASSES,
    SUSTAINED_CLASSES,
    compute_ece,
    fit_calibration_slope_intercept,
    window_passes_qc,
)
from ecg13.hr_rr_rule_module import apply_hierarchical_hr_rules, batch_measure_h5
from ecg13.models import build_model

SPH_H5 = r"O:\ECG AI project\data\AfterPolish\_cache_sph\sph_0p05_150hz_mv.h5"
SPH_PRIMARY_CSV = r"O:\ECG AI project\data\AfterPolish\sph\sph_cleaned_13class.csv"
SPH_ALLCOMERS_CSV = r"O:\ECG AI project\data\AfterPolish\sph\sph_all_comers_cohort.csv"
SE_DIR = r"O:\ECG AI project\runs\se_resnet1d_5fold"
INC_DIR = r"O:\ECG AI project\runs\inception1d_5fold"
OUT_DIR = r"O:\ECG AI project\runs\sph_external_validation"


# ---- Fast exact paired DeLong test (DeLong et al., Biometrics 1988; Sun & Xu 2014) ----
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = t
    return out


def _fast_delong_auc_and_cov(y_true: np.ndarray, preds_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    preds_2d: shape (K, N) predictions for K correlated classifiers on identical labels y_true (N,).
    Returns: (aucs (K,), covariance_matrix (K, K)).
    """
    pos_mask = y_true == 1
    m = int(np.sum(pos_mask))
    n = int(len(y_true) - m)
    k = preds_2d.shape[0]
    pos_preds = preds_2d[:, pos_mask]
    neg_preds = preds_2d[:, ~pos_mask]

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(np.concatenate([pos_preds[r], neg_preds[r]]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    cov = sx / m + sy / n
    return aucs, cov


def paired_delong_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> Dict[str, float]:
    aucs, cov = _fast_delong_auc_and_cov(y_true, np.vstack([p1, p2]))
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-18:
        se = 0.0
        z = 0.0
        pval = 1.0
    else:
        se = float(np.sqrt(var_diff))
        z = diff / se
        pval = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_1": round(float(aucs[0]), 5),
        "auc_2": round(float(aucs[1]), 5),
        "delta": round(diff, 5),
        "se_delta": round(se, 5),
        "ci95": [round(diff - 1.959964 * se, 5), round(diff + 1.959964 * se, 5)],
        "z_stat": round(z, 4),
        "p_raw": round(pval, 6),
    }


def holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    keys = list(pvals.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: pvals[k])
    adj: Dict[str, float] = {}
    rmax = 0.0
    for rank, k in enumerate(order):
        val = min(1.0, pvals[k] * (m - rank))
        rmax = max(rmax, val)
        adj[k] = round(float(rmax), 6)
    return adj


def run_ensemble_inference_on_sph_union(
    arch: str,
    run_dir: str,
    platt_params: Dict[str, Dict[str, float]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Run 5-fold equal-weight ensemble inference on ALL 24,594 unique SPH union records
    under BOTH Protocol 1 (centered 10s) and Protocol 2 (per-window QC-gated 50%-overlapping
    multi-window mechanism-specific aggregation).
    """
    t0 = time.time()
    models = []
    for fold in range(5):
        ckpt = torch.load(os.path.join(run_dir, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
        m = build_model(arch, in_channels=12, num_classes=len(CLASSES_13)).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models.append(m)

    a_vec = np.array([platt_params[c]["a"] for c in CLASSES_13], dtype=np.float64)
    b_vec = np.array([platt_params[c]["b"] for c in CLASSES_13], dtype=np.float64)
    parox_idx = [i for i, c in enumerate(CLASSES_13) if c in PAROXYSMAL_CLASSES]
    sust_idx = [i for i, c in enumerate(CLASSES_13) if c in SUSTAINED_CLASSES]
    norm_idx = CLASSES_13.index("NORM")

    def forward_ens(xb_np: np.ndarray) -> np.ndarray:
        xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
        z_sum = np.zeros((len(xb_np), len(CLASSES_13)), dtype=np.float64)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for mdl in models:
                z_sum += mdl(xb).float().cpu().numpy()
        z_mean = z_sum / 5.0
        return expit(z_mean * a_vec[None, :] + b_vec[None, :])

    with h5py.File(SPH_H5, "r") as hf:
        n_total = len(hf["n_samples"])
        offsets = hf["offsets"][:]
        cstarts = hf["center10s_starts"][:]
        lengths = hf["n_samples"][:]
        sigs = hf["signals"]

        # Pass 1: Centered 10s (Protocol 1) for all records
        p1_all = np.zeros((n_total, len(CLASSES_13)), dtype=np.float64)
        bs = 256
        for st in range(0, n_total, bs):
            ed = min(st + bs, n_total)
            batch = np.empty((ed - st, 12, 5000), dtype=np.float32)
            for j, idx in enumerate(range(st, ed)):
                s = int(cstarts[idx])
                batch[j] = sigs[:, s : s + 5000]
            p1_all[st:ed] = forward_ens(batch)

        # Pass 2: Protocol 2 multi-window for extended (> 10s) records
        p2_all = p1_all.copy()
        ext_indices = np.where(lengths > 5000)[0]
        total_ext_win = 0
        total_ext_rej = 0
        fallback_center_n = 0

        batch_wins: List[np.ndarray] = []
        batch_owners: List[int] = []
        rec_win_probs: Dict[int, List[np.ndarray]] = {int(i): [] for i in ext_indices}

        def flush_ext() -> None:
            if not batch_wins:
                return
            probs = forward_ens(np.stack(batch_wins, axis=0))
            for owner, pr in zip(batch_owners, probs):
                rec_win_probs[owner].append(pr)
            batch_wins.clear()
            batch_owners.clear()

        for idx in ext_indices:
            s0 = int(offsets[idx])
            s1 = int(offsets[idx + 1])
            L = s1 - s0
            sig = sigs[:, s0:s1]
            starts = list(range(0, L - 5000 + 1, 2500))
            if starts[-1] != L - 5000:
                starts.append(L - 5000)
            for w_st in starts:
                w = sig[:, w_st : w_st + 5000]
                total_ext_win += 1
                if window_passes_qc(w):
                    batch_wins.append(w)
                    batch_owners.append(int(idx))
                    if len(batch_wins) >= 256:
                        flush_ext()
                else:
                    total_ext_rej += 1
        flush_ext()

        for idx in ext_indices:
            plist = rec_win_probs[int(idx)]
            if not plist:
                fallback_center_n += 1
                continue
            arr = np.stack(plist, axis=0)
            agg = np.zeros(len(CLASSES_13), dtype=np.float64)
            agg[parox_idx] = np.max(arr[:, parox_idx], axis=0)
            agg[sust_idx] = np.mean(arr[:, sust_idx], axis=0)
            agg[norm_idx] = np.min(arr[:, norm_idx], axis=0)
            p2_all[idx] = agg

    stats = {
        "n_union": int(n_total),
        "n_extended": int(len(ext_indices)),
        "ext_windows_evaluated": int(total_ext_win),
        "ext_windows_qc_rejected": int(total_ext_rej),
        "ext_fallback_to_center_n": int(fallback_center_n),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [{arch}] SPH union inference done: {stats}", flush=True)
    return p1_all, p2_all, stats


def evaluate_primary_cohort(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Dict[str, Dict[str, float]],
    boot_indices: np.ndarray,
) -> Dict:
    """Evaluate a model/protocol on SPH Primary 13-class (N=21,275) using shared bootstrap indices."""
    n_boot = boot_indices.shape[0]
    thrs_f1 = np.array([thresholds[c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)
    y_pred_bin = (probs >= thrs_f1[None, :]).astype(np.int32)
    y_pred_bin[np.any(y_pred_bin[:, 1:] == 1, axis=1), 0] = 0

    boot_aucs = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    boot_aps = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    boot_eces = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    boot_sf1 = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_true[idx]
        pb = probs[idx]
        boot_sf1[b] = f1_score(yb, y_pred_bin[idx], average="samples", zero_division=0)
        for ci in range(len(CLASSES_13)):
            pos = int(yb[:, ci].sum())
            if 1 <= pos < len(yb):
                boot_aucs[b, ci] = roc_auc_score(yb[:, ci], pb[:, ci])
                boot_aps[b, ci] = average_precision_score(yb[:, ci], pb[:, ci])
                boot_eces[b, ci] = compute_ece(yb[:, ci], pb[:, ci])

    per_class = {}
    for ci, cname in enumerate(CLASSES_13):
        yt = y_true[:, ci]
        yp = probs[:, ci]
        yb_hat = y_pred_bin[:, ci]
        n_pos = int(yt.sum())
        n_neg = int(len(yt) - n_pos)

        auc = float(roc_auc_score(yt, yp))
        ap = float(average_precision_score(yt, yp))
        ece = compute_ece(yt, yp)
        brier = float(np.mean((yp - yt) ** 2))
        slp, icpt = fit_calibration_slope_intercept(yt, yp)

        tp = int(np.sum((yt == 1) & (yb_hat == 1)))
        tn = int(np.sum((yt == 0) & (yb_hat == 0)))
        fp = int(np.sum((yt == 0) & (yb_hat == 1)))
        fn = int(np.sum((yt == 1) & (yb_hat == 0)))
        sens_f1 = tp / max(tp + fn, 1)
        spec_f1 = tn / max(tn + fp, 1)
        f1_val = (2 * tp) / max(2 * tp + fp + fn, 1)

        # Strict Hughes JAMA Cardiol 2021 separation:
        # (A) OOF-frozen Spec=0.90 / 0.95 thresholds applied to SPH
        t90 = thresholds[cname]["thr_spec90"]
        t95 = thresholds[cname]["thr_spec95"]
        p90 = (yp >= t90).astype(np.int32)
        p95 = (yp >= t95).astype(np.int32)
        oof90_sens = float(np.sum((yt == 1) & (p90 == 1)) / max(n_pos, 1))
        oof90_spec = float(np.sum((yt == 0) & (p90 == 0)) / max(n_neg, 1))
        oof95_sens = float(np.sum((yt == 1) & (p95 == 1)) / max(n_pos, 1))
        oof95_spec = float(np.sum((yt == 0) & (p95 == 0)) / max(n_neg, 1))

        # (B) Retrospective SPH own ROC sensitivity at Spec=0.90 / 0.95
        fpr, tpr, _ = roc_curve(yt, yp)
        idx90 = np.where((1.0 - fpr) >= 0.90)[0]
        idx95 = np.where((1.0 - fpr) >= 0.95)[0]
        sph_roc_sens90 = float(tpr[idx90[-1]]) if len(idx90) > 0 else float("nan")
        sph_roc_sens95 = float(tpr[idx95[-1]]) if len(idx95) > 0 else float("nan")

        ci_auc = np.nanpercentile(boot_aucs[:, ci], [2.5, 97.5])
        ci_ap = np.nanpercentile(boot_aps[:, ci], [2.5, 97.5])

        per_class[cname] = {
            "n_pos": n_pos,
            "prevalence_pct": round(100.0 * n_pos / len(yt), 2),
            "auroc": round(auc, 4),
            "auroc_ci95": [round(float(ci_auc[0]), 4), round(float(ci_auc[1]), 4)],
            "auprc": round(ap, 4),
            "auprc_ci95": [round(float(ci_ap[0]), 4), round(float(ci_ap[1]), 4)],
            "ece": round(ece, 4),
            "brier": round(brier, 4),
            "cal_slope": round(slp, 3),
            "cal_intercept": round(icpt, 3),
            "sens_f1thr": round(sens_f1, 4),
            "spec_f1thr": round(spec_f1, 4),
            "f1_f1thr": round(f1_val, 4),
            "oof_spec90_actual_sens": round(oof90_sens, 4),
            "oof_spec90_actual_spec": round(oof90_spec, 4),
            "oof_spec95_actual_sens": round(oof95_sens, 4),
            "oof_spec95_actual_spec": round(oof95_spec, 4),
            "sph_own_roc_sens_at_spec90": round(sph_roc_sens90, 4),
            "sph_own_roc_sens_at_spec95": round(sph_roc_sens95, 4),
        }

    boot_m_auc = np.nanmean(boot_aucs, axis=1)
    boot_m_ap = np.nanmean(boot_aps, axis=1)
    boot_m_ece = np.nanmean(boot_eces, axis=1)

    summary = {
        "macro_auroc": round(float(np.mean([v["auroc"] for v in per_class.values()])), 4),
        "macro_auroc_ci95": [round(float(x), 4) for x in np.nanpercentile(boot_m_auc, [2.5, 97.5])],
        "macro_auprc": round(float(np.mean([v["auprc"] for v in per_class.values()])), 4),
        "macro_auprc_ci95": [round(float(x), 4) for x in np.nanpercentile(boot_m_ap, [2.5, 97.5])],
        "macro_ece": round(float(np.mean([v["ece"] for v in per_class.values()])), 4),
        "macro_ece_ci95": [round(float(x), 4) for x in np.nanpercentile(boot_m_ece, [2.5, 97.5])],
        "macro_f1_oof_thr": round(float(np.mean([v["f1_f1thr"] for v in per_class.values()])), 4),
        "sample_averaged_f1_oof_thr": round(float(f1_score(y_true, y_pred_bin, average="samples", zero_division=0)), 4),
        "sample_averaged_f1_ci95": [round(float(x), 4) for x in np.nanpercentile(boot_sf1, [2.5, 97.5])],
        "per_class": per_class,
        "_boot_arrays": {
            "macro_auc": boot_m_auc,
            "macro_ap": boot_m_ap,
            "macro_ece": boot_m_ece,
            "sample_f1": boot_sf1,
        },
    }
    return summary


def paired_boot_diff(a: np.ndarray, b: np.ndarray, pt_diff: float) -> Dict:
    d = a - b
    ci = np.nanpercentile(d, [2.5, 97.5])
    p2 = 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)))
    p2 = min(1.0, max(p2, 1.0 / (len(d) + 1)))
    return {
        "delta": round(float(pt_diff), 5),
        "ci95": [round(float(ci[0]), 5), round(float(ci[1]), 5)],
        "p_two_sided": round(float(p2), 6),
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load frozen Platt params & thresholds
    with open(os.path.join(SE_DIR, "frozen_platt_calibration_and_thresholds.json"), "r", encoding="utf-8") as f:
        se_p1_cal = json.load(f)
    with open(os.path.join(SE_DIR, "frozen_protocol2_thresholds_and_audit.json"), "r", encoding="utf-8") as f:
        se_p2_cal = json.load(f)
    with open(os.path.join(INC_DIR, "frozen_platt_calibration_and_thresholds.json"), "r", encoding="utf-8") as f:
        inc_p1_cal = json.load(f)
    with open(os.path.join(INC_DIR, "frozen_protocol2_thresholds_and_audit.json"), "r", encoding="utf-8") as f:
        inc_p2_cal = json.load(f)

    # 1. Run 5-fold ensemble inference for BOTH models on SPH union (24,594)
    print("=== 1. SPH Union Ensemble Inference (SE-ResNet1D & Inception1D, P1 & P2) ===", flush=True)
    se_p1_u, se_p2_u, se_stats = run_ensemble_inference_on_sph_union("se_resnet1d", SE_DIR, se_p1_cal["platt_params"], device)
    inc_p1_u, inc_p2_u, inc_stats = run_ensemble_inference_on_sph_union("inception1d", INC_DIR, inc_p1_cal["platt_params"], device)

    np.save(os.path.join(OUT_DIR, "sph_union_se_p1.npy"), se_p1_u.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "sph_union_se_p2.npy"), se_p2_u.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "sph_union_inc_p1.npy"), inc_p1_u.astype(np.float32))
    np.save(os.path.join(OUT_DIR, "sph_union_inc_p2.npy"), inc_p2_u.astype(np.float32))

    # 2. Deterministic HR/RR extraction on all 24,594 SPH union records
    print("\n=== 2. SPH Deterministic XQRS HR/RR Measurement (24,594 union records) ===", flush=True)
    with h5py.File(SPH_H5, "r") as hf:
        union_members = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in hf["tar_members"][:]]
    member_to_u = {m: i for i, m in enumerate(union_members)}
    hr_u, rrr_u, ld_u, npk_u = batch_measure_h5(SPH_H5, np.arange(len(union_members), dtype=np.int64), n_workers=8)
    np.savez(
        os.path.join(OUT_DIR, "sph_union_hr_rr.npz"),
        hr_bpm=hr_u,
        rr_range_ms=rrr_u,
        lead_used=ld_u,
        n_peaks=npk_u,
    )
    print(f"  SPH HR detection success: {100.0 * float(np.mean(ld_u >= 0)):.2f}% (Lead II: {100.0 * float(np.mean(ld_u == 1)):.2f}%)", flush=True)

    # 3. Tier 1: SPH Primary 13-Class Cohort (N=21,275)
    print("\n=== 3. Tier 1: SPH Primary 13-Class Evaluation (N=21,275) ===", flush=True)
    df_p = pd.read_csv(SPH_PRIMARY_CSV)
    assert len(df_p) == 21275
    p_u_idx = np.array([member_to_u[m] for m in df_p["tar_member"]], dtype=np.int64)
    y_p = df_p[LABEL_COLS].to_numpy(dtype=np.int32)

    se_p2 = se_p2_u[p_u_idx]
    se_p1 = se_p1_u[p_u_idx]
    inc_p2 = inc_p2_u[p_u_idx]
    inc_p1 = inc_p1_u[p_u_idx]

    # Shared 2,000 bootstrap indices for exact paired comparisons (1 patient = 1 ECG in SPH)
    rng = np.random.default_rng(2026)
    n_boot = 2000
    boot_indices = rng.integers(0, len(df_p), size=(n_boot, len(df_p)), dtype=np.int32)

    res_se_p2 = evaluate_primary_cohort(y_p, se_p2, se_p2_cal["thresholds_protocol2"], boot_indices)
    res_se_p1 = evaluate_primary_cohort(y_p, se_p1, se_p1_cal["thresholds"], boot_indices)
    res_inc_p2 = evaluate_primary_cohort(y_p, inc_p2, inc_p2_cal["thresholds_protocol2"], boot_indices)
    res_inc_p1 = evaluate_primary_cohort(y_p, inc_p1, inc_p1_cal["thresholds"], boot_indices)

    # Formal paired comparisons: SE-ResNet1D (P2) vs Inception1D (P2)
    delong_se_vs_inc = {}
    raw_p_se_inc = {}
    for ci, cname in enumerate(CLASSES_13):
        dl = paired_delong_test(y_p[:, ci], se_p2[:, ci], inc_p2[:, ci])
        delong_se_vs_inc[cname] = dl
        raw_p_se_inc[cname] = dl["p_raw"]
    holm_se_inc = holm_adjust(raw_p_se_inc)
    for cname in CLASSES_13:
        delong_se_vs_inc[cname]["p_holm"] = holm_se_inc[cname]

    se_vs_inc_macro = {
        "macro_auroc": paired_boot_diff(
            res_se_p2["_boot_arrays"]["macro_auc"],
            res_inc_p2["_boot_arrays"]["macro_auc"],
            res_se_p2["macro_auroc"] - res_inc_p2["macro_auroc"],
        ),
        "macro_auprc": paired_boot_diff(
            res_se_p2["_boot_arrays"]["macro_ap"],
            res_inc_p2["_boot_arrays"]["macro_ap"],
            res_se_p2["macro_auprc"] - res_inc_p2["macro_auprc"],
        ),
        "macro_ece": paired_boot_diff(
            res_se_p2["_boot_arrays"]["macro_ece"],
            res_inc_p2["_boot_arrays"]["macro_ece"],
            res_se_p2["macro_ece"] - res_inc_p2["macro_ece"],
        ),
        "sample_f1": paired_boot_diff(
            res_se_p2["_boot_arrays"]["sample_f1"],
            res_inc_p2["_boot_arrays"]["sample_f1"],
            res_se_p2["sample_averaged_f1_oof_thr"] - res_inc_p2["sample_averaged_f1_oof_thr"],
        ),
        "per_class_delong": delong_se_vs_inc,
    }

    # Formal windowing comparison: SE-ResNet1D (P2) vs SE-ResNet1D (P1) on full SPH and >10s subset
    ext_mask_p = df_p["duration_s"].to_numpy() > 10.0
    p2_vs_p1_parox = {}
    for cname in ["2AVB", "PVC", "PAC"]:
        ci = CLASSES_13.index(cname)
        dl_all = paired_delong_test(y_p[:, ci], se_p2[:, ci], se_p1[:, ci])
        dl_ext = paired_delong_test(y_p[ext_mask_p, ci], se_p2[ext_mask_p, ci], se_p1[ext_mask_p, ci])
        ap_all_p2 = float(average_precision_score(y_p[:, ci], se_p2[:, ci]))
        ap_all_p1 = float(average_precision_score(y_p[:, ci], se_p1[:, ci]))
        ap_ext_p2 = float(average_precision_score(y_p[ext_mask_p, ci], se_p2[ext_mask_p, ci]))
        ap_ext_p1 = float(average_precision_score(y_p[ext_mask_p, ci], se_p1[ext_mask_p, ci]))
        p2_vs_p1_parox[cname] = {
            "full_sph_delong": dl_all,
            "full_sph_delta_auprc": round(ap_all_p2 - ap_all_p1, 5),
            "ext_gt10s_n_pos": int(y_p[ext_mask_p, ci].sum()),
            "ext_gt10s_delong": dl_ext,
            "ext_gt10s_auprc_p2": round(ap_ext_p2, 4),
            "ext_gt10s_auprc_p1": round(ap_ext_p1, 4),
            "ext_gt10s_delta_auprc": round(ap_ext_p2 - ap_ext_p1, 5),
        }

    # Strip internal bootstrap arrays before JSON serialization
    for d in (res_se_p2, res_se_p1, res_inc_p2, res_inc_p1):
        d.pop("_boot_arrays", None)

    print(f"  SE-ResNet1D (P2 Primary): Macro-AUROC={res_se_p2['macro_auroc']:.4f} {res_se_p2['macro_auroc_ci95']} | Macro-AUPRC={res_se_p2['macro_auprc']:.4f} | Sample-F1={res_se_p2['sample_averaged_f1_oof_thr']:.4f} | ECE={res_se_p2['macro_ece']:.4f}")
    print(f"  SE-ResNet1D (P1 Sens.):   Macro-AUROC={res_se_p1['macro_auroc']:.4f} {res_se_p1['macro_auroc_ci95']} | Macro-AUPRC={res_se_p1['macro_auprc']:.4f} | Sample-F1={res_se_p1['sample_averaged_f1_oof_thr']:.4f} | ECE={res_se_p1['macro_ece']:.4f}")
    print(f"  Inception1D (P2 Primary): Macro-AUROC={res_inc_p2['macro_auroc']:.4f} {res_inc_p2['macro_auroc_ci95']} | Macro-AUPRC={res_inc_p2['macro_auprc']:.4f} | Sample-F1={res_inc_p2['sample_averaged_f1_oof_thr']:.4f} | ECE={res_inc_p2['macro_ece']:.4f}")
    print(f"  SE vs Inc ΔMacro-AUROC = {se_vs_inc_macro['macro_auroc']['delta']:+.4f} {se_vs_inc_macro['macro_auroc']['ci95']} (p={se_vs_inc_macro['macro_auroc']['p_two_sided']:.4f})")

    # 4. Tier 2: Subgroups on SPH Primary 13-Class (SE-ResNet1D P2)
    print("\n=== 4. Tier 2: SPH Subgroup & Clinical Subtype Analyses (SE-ResNet1D P2) ===", flush=True)
    def eval_subgroup(mask: np.ndarray, name: str) -> Dict:
        yt = y_p[mask]
        yp = se_p2[mask]
        aucs = {}
        aps = {}
        for ci, cname in enumerate(CLASSES_13):
            pos = int(yt[:, ci].sum())
            if pos >= 2 and pos < len(yt):
                aucs[cname] = round(float(roc_auc_score(yt[:, ci], yp[:, ci])), 4)
                aps[cname] = round(float(average_precision_score(yt[:, ci], yp[:, ci])), 4)
        return {
            "subgroup": name,
            "n_ecgs": int(mask.sum()),
            "n_evaluable_classes": int(len(aucs)),
            "macro_auroc": round(float(np.mean(list(aucs.values()))), 4),
            "macro_auprc": round(float(np.mean(list(aps.values()))), 4),
            "per_class_auroc": aucs,
        }

    is_pure = df_p["is_pure_13class"].astype(bool).to_numpy()
    sex = df_p["gender"].astype(str).str.upper().to_numpy()
    age = df_p["age_years"].to_numpy(dtype=np.float64)

    subgroups = {
        "pure_13class": eval_subgroup(is_pure, "Pure 13-class (no OOS comorbidity)"),
        "comorbid_oos": eval_subgroup(~is_pure, "Comorbid with OOS diagnoses"),
        "sex_male": eval_subgroup(sex == "M", "Male"),
        "sex_female": eval_subgroup(sex == "F", "Female"),
        "age_18_44": eval_subgroup((age >= 18) & (age < 45), "Age 18-44"),
        "age_45_64": eval_subgroup((age >= 45) & (age < 65), "Age 45-64"),
        "age_ge_65": eval_subgroup(age >= 65, "Age >= 65"),
    }

    # Clinical subtypes (C5): IRBBB (AHA 105) vs CRBBB (AHA 106), AFIB (AHA 50) vs AFLT (AHA 51)
    def has_aha_code(series: pd.Series, code: str) -> np.ndarray:
        # Match standalone AHA integer code in diagnosis_raw (codes separated by ; or + or , or whitespace)
        pat = rf"(?:^|[^0-9]){code}(?:$|[^0-9])"
        return series.fillna("").astype(str).str.contains(pat, regex=True).to_numpy()

    diag_p = df_p["diagnosis_raw"]
    se_thrs_f1 = np.array([se_p2_cal["thresholds_protocol2"][c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)
    se_p2_bin = (se_p2 >= se_thrs_f1[None, :]).astype(np.int32)
    se_p2_bin[np.any(se_p2_bin[:, 1:] == 1, axis=1), 0] = 0

    def subtype_sens(mask_sub: np.ndarray, cls_name: str) -> Dict:
        ci = CLASSES_13.index(cls_name)
        n_sub = int(mask_sub.sum())
        sens_f1 = float(np.mean(se_p2_bin[mask_sub, ci] == 1)) if n_sub > 0 else float("nan")
        med_p = float(np.median(se_p2[mask_sub, ci])) if n_sub > 0 else float("nan")
        return {"n": n_sub, "sens_at_oof_f1_thr": round(sens_f1, 4), "median_prob": round(med_p, 4)}

    m_irbbb = has_aha_code(diag_p, "105") & (~has_aha_code(diag_p, "106"))
    m_crbbb = has_aha_code(diag_p, "106")
    m_afib = has_aha_code(diag_p, "50") & (~has_aha_code(diag_p, "51"))
    m_aflt = has_aha_code(diag_p, "51") & (~has_aha_code(diag_p, "50"))
    clinical_subtypes = {
        "IRBBB_AHA105_only": subtype_sens(m_irbbb, "RBBB"),
        "CRBBB_AHA106": subtype_sens(m_crbbb, "RBBB"),
        "AFIB_AHA50_only": subtype_sens(m_afib, "AFIB_AFL"),
        "AFLT_AHA51_only": subtype_sens(m_aflt, "AFIB_AFL"),
    }
    print(f"  Pure 13-class mAUC={subgroups['pure_13class']['macro_auroc']:.4f} vs Comorbid mAUC={subgroups['comorbid_oos']['macro_auroc']:.4f}")
    print(f"  Subtypes: {clinical_subtypes}")

    # 5. Tier 3: SPH All-Comers Safety Cohort (N=24,666; QC-pass 24,515)
    print("\n=== 5. Tier 3: SPH All-Comers Safety Evaluation (N=24,666; QC-pass=24,515) ===", flush=True)
    df_a = pd.read_csv(SPH_ALLCOMERS_CSV)
    assert len(df_a) == 24666
    qc_pass_mask = df_a["qc_pass"] == True
    df_a_qc = df_a[qc_pass_mask].reset_index(drop=True)
    assert len(df_a_qc) == 24515
    a_u_idx = np.array([member_to_u[m] for m in df_a_qc["tar_member"]], dtype=np.int64)

    def eval_allcomers_for_model(probs_u: np.ndarray, thresholds: Dict[str, Dict[str, float]], model_name: str) -> Dict:
        probs_a = probs_u[a_u_idx]
        hr_a = hr_u[a_u_idx]
        rrr_a = rrr_u[a_u_idx]
        t_vec = np.array([thresholds[c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)
        y_bin_raw = (probs_a >= t_vec[None, :]).astype(np.int32)
        y_bin_raw[np.any(y_bin_raw[:, 1:] == 1, axis=1), 0] = 0

        hr_res = apply_hierarchical_hr_rules(y_bin_raw, hr_a, rrr_a)
        y_hr = hr_res["y_pred_primary_hr_only"]
        y_hr_rr = hr_res["y_pred_comparator_hr_plus_rr"]
        sa_adv = hr_res["flag_sinus_arrhythmia_advisory"]

        strata = df_a_qc["all_comers_stratum"].astype(str).to_numpy()
        diag_a = df_a_qc["diagnosis_raw"]

        def stratum_stats(mask: np.ndarray) -> Dict:
            n = int(mask.sum())
            if n == 0:
                return {"n": 0}
            return {
                "n": n,
                "norm_pred_before_hr_pct": round(100.0 * float(np.mean(y_bin_raw[mask, 0] == 1)), 2),
                "norm_pred_after_hr_only_pct": round(100.0 * float(np.mean(y_hr[mask, 0] == 1)), 2),
                "norm_pred_after_hr_plus_rr_pct": round(100.0 * float(np.mean(y_hr_rr[mask, 0] == 1)), 2),
                "sa_advisory_flagged_pct": round(100.0 * float(np.mean(sa_adv[mask])), 2),
                "any_12abn_alarm_pct": round(100.0 * float(np.mean(np.any(y_bin_raw[mask, 1:] == 1, axis=1))), 2),
            }

        by_stratum = {}
        for sname in sorted(np.unique(strata)):
            by_stratum[sname] = stratum_stats(strata == sname)

        # Breakdown of 2,699 pure sinus rate/rhythm variants into SB (22), ST (21), SA (23)
        m_sinus = strata == "oos_pure_sinus_rate_rhythm_only"
        sinus_breakdown = {
            "all_pure_sinus_2699": stratum_stats(m_sinus),
            "pure_SB_AHA22": stratum_stats(m_sinus & has_aha_code(diag_a, "22")),
            "pure_ST_AHA21": stratum_stats(m_sinus & has_aha_code(diag_a, "21")),
            "pure_SA_AHA23": stratum_stats(m_sinus & has_aha_code(diag_a, "23")),
        }

        # Cost side: True NORM records in All-Comers (AHA 1 / label_NORM == 1)
        m_true_norm = df_a_qc["label_NORM"].to_numpy() == 1
        n_tn = int(m_true_norm.sum())
        tn_before = int(np.sum(y_bin_raw[m_true_norm, 0] == 1))
        tn_after_hr = int(np.sum(y_hr[m_true_norm, 0] == 1))
        tn_after_hrrr = int(np.sum(y_hr_rr[m_true_norm, 0] == 1))
        true_norm_cost = {
            "n_true_norm_allcomers": n_tn,
            "norm_sensitivity_before_hr_pct": round(100.0 * tn_before / max(n_tn, 1), 2),
            "norm_sensitivity_after_hr_only_pct": round(100.0 * tn_after_hr / max(n_tn, 1), 2),
            "true_norm_overridden_by_hr_only_n": int(tn_before - tn_after_hr),
            "true_norm_overridden_by_hr_only_pct": round(100.0 * (tn_before - tn_after_hr) / max(n_tn, 1), 2),
            "norm_sensitivity_after_hr_plus_rr_pct": round(100.0 * tn_after_hrrr / max(n_tn, 1), 2),
            "true_norm_overridden_by_hr_plus_rr_n": int(tn_before - tn_after_hrrr),
            "true_norm_overridden_by_hr_plus_rr_pct": round(100.0 * (tn_before - tn_after_hrrr) / max(n_tn, 1), 2),
            "true_norm_sa_advisory_pct": round(100.0 * float(np.mean(sa_adv[m_true_norm])), 2),
        }

        return {
            "model": model_name,
            "all_comers_total": 24666,
            "qc_pass_n": 24515,
            "qc_rejected_n": 151,
            "qc_rejection_rate_pct": round(100.0 * 151 / 24666, 2),
            "hr_detection_success_pct": round(100.0 * float(np.mean(ld_u[a_u_idx] >= 0)), 2),
            "pure_sinus_breakdown": sinus_breakdown,
            "true_norm_cost_audit": true_norm_cost,
            "by_all_comers_stratum": by_stratum,
        }

    allcomers_se = eval_allcomers_for_model(se_p2_u, se_p2_cal["thresholds_protocol2"], "SE-ResNet1D (P2)")
    allcomers_inc = eval_allcomers_for_model(inc_p2_u, inc_p2_cal["thresholds_protocol2"], "Inception1D (P2)")

    sb_s = allcomers_se["pure_sinus_breakdown"]["all_pure_sinus_2699"]
    tn_c = allcomers_se["true_norm_cost_audit"]
    print(
        f"  SE-ResNet1D Pure Sinus (n={sb_s['n']}): NORM FP {sb_s['norm_pred_before_hr_pct']}% -> "
        f"{sb_s['norm_pred_after_hr_only_pct']}% (HR_ONLY) / {sb_s['norm_pred_after_hr_plus_rr_pct']}% (HR+RR)"
    )
    print(
        f"  SE-ResNet1D True NORM cost (n={tn_c['n_true_norm_allcomers']}): "
        f"Sens {tn_c['norm_sensitivity_before_hr_pct']}% -> {tn_c['norm_sensitivity_after_hr_only_pct']}% "
        f"(overridden {tn_c['true_norm_overridden_by_hr_only_pct']}% HR_ONLY vs {tn_c['true_norm_overridden_by_hr_plus_rr_pct']}% HR+RR)"
    )

    final_report = {
        "cohort": "SPH (Shandong Provincial Hospital) Independent External Validation",
        "unblinded_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inference_stats": {"se_resnet1d": se_stats, "inception1d": inc_stats},
        "tier1_primary_13class": {
            "n_patients_ecgs": 21275,
            "bootstrap_resamples": n_boot,
            "se_resnet1d_protocol2_primary": res_se_p2,
            "se_resnet1d_protocol1_sensitivity": res_se_p1,
            "inception1d_protocol2_primary": res_inc_p2,
            "inception1d_protocol1_sensitivity": res_inc_p1,
            "paired_comparison_se_vs_inc_p2": se_vs_inc_macro,
            "windowing_comparison_se_p2_vs_p1_paroxysmal": p2_vs_p1_parox,
        },
        "tier2_subgroups_se_resnet1d_p2": {
            "demographic_and_comorbidity": subgroups,
            "clinical_subtypes_c5": clinical_subtypes,
        },
        "tier3_all_comers_safety": {
            "se_resnet1d_p2": allcomers_se,
            "inception1d_p2": allcomers_inc,
        },
        "total_elapsed_s": round(time.time() - t0, 1),
    }

    out_json = os.path.join(OUT_DIR, "sph_external_validation_full_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print(f"\nSaved complete SPH external validation report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
