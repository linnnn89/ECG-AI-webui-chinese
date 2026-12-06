"""
D1 Post-Training Evaluation:
  1. Fit Inception1D's own per-class 2-parameter Logistic (Platt) recalibration on 65,075 OOF logits
     (comparing Raw vs Temp1P vs Platt2P) and freeze Protocol 1 thresholds.
  2. Run Protocol 2 (per-window QC-gated 50%-overlapping multi-window mechanism-specific aggregation)
     on the 18,819 extended dev recordings, persist OOF probs, and freeze Protocol 2 thresholds +
     duration-stratified specificity audit.
  3. Evaluate 5-fold Inception1D ensemble on PTB-XL Fold 10 (1,888 ECGs / 1,652 patients) with
     patient-clustered bootstrap 95% CIs (1,000 resamples).
  4. Perform patient-clustered paired bootstrap comparison of SE-ResNet1D vs Inception1D on
     PTB-XL Fold 10 (Macro-AUROC, Macro-AUPRC, Macro-ECE, Sample-F1, and per-class AUROC with
     Holm-adjusted two-sided p-values).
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.dataset import CLASSES_13, H5_CACHE_DIR, LABEL_COLS, MASK_COLS
from ecg13.eval_oof_and_internal_test import (
    PAROXYSMAL_CLASSES,
    PTBXL_CSV,
    SPLITS_CSV,
    SUSTAINED_CLASSES,
    compute_ece,
    find_thresholds,
    fit_calibration_slope_intercept,
    fit_platt_2param,
    fit_temp_1param,
    window_passes_qc,
)
from ecg13.models import Inception1D

RUN_DIR = r"O:\ECG AI project\runs\inception1d_5fold"
SE_DIR = r"O:\ECG AI project\runs\se_resnet1d_5fold"


def holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    keys = list(pvals.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: pvals[k])
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, k in enumerate(order):
        val = min(1.0, pvals[k] * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(float(running_max), 6)
    return adj


def eval_at_thr(yt: np.ndarray, yp: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (yp >= thr).astype(np.int32)
    tp = int(np.sum((yt == 1) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    return {
        "sens": round(float(tp / max(tp + fn, 1)), 4),
        "spec": round(float(tn / max(tn + fp, 1)), 4),
        "f1": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(SPLITS_CSV)
    oof_logits = np.load(os.path.join(RUN_DIR, "oof_logits_65075x13.npy"))
    y_all = df[LABEL_COLS].to_numpy(dtype=np.int32)
    m_all = df[MASK_COLS].to_numpy(dtype=np.float64)

    # 1. Per-class Platt calibration on OOF logits
    print("=== 1. Inception1D OOF Per-Class Platt Calibration ===", flush=True)
    platt_params: Dict[str, Tuple[float, float]] = {}
    p1_thresholds: Dict[str, Dict[str, float]] = {}
    cal_report: Dict[str, Dict] = {}

    for ci, cname in enumerate(CLASSES_13):
        valid = m_all[:, ci] > 0.5
        z = oof_logits[valid, ci].astype(np.float64)
        y = y_all[valid, ci].astype(np.float64)
        n_pos = int(y.sum())
        reg = 1e-2 if n_pos < 200 else 1e-3

        p_raw = expit(z)
        T = fit_temp_1param(z, y)
        p_temp = expit(z / T)
        a, b = fit_platt_2param(z, y, l2_reg=reg)
        p_platt = expit(a * z + b)

        platt_params[cname] = (a, b)
        p1_thresholds[cname] = find_thresholds(y, p_platt)
        slp_raw, int_raw = fit_calibration_slope_intercept(y, p_raw)
        slp_pl, int_pl = fit_calibration_slope_intercept(y, p_platt)

        cal_report[cname] = {
            "n_valid": int(len(y)),
            "n_pos": n_pos,
            "auroc": round(float(roc_auc_score(y, p_platt)), 5),
            "auprc": round(float(average_precision_score(y, p_platt)), 5),
            "raw_ece": round(compute_ece(y, p_raw), 5),
            "temp_ece": round(compute_ece(y, p_temp), 5),
            "platt_ece": round(compute_ece(y, p_platt), 5),
            "raw_brier": round(float(np.mean((p_raw - y) ** 2)), 5),
            "platt_brier": round(float(np.mean((p_platt - y) ** 2)), 5),
            "raw_slope": round(slp_raw, 3),
            "raw_intercept": round(int_raw, 3),
            "platt_a": round(a, 5),
            "platt_b": round(b, 5),
            "platt_slope": round(slp_pl, 3),
            "platt_intercept": round(int_pl, 3),
            "temp_T": round(T, 4),
            "thresholds": p1_thresholds[cname],
        }
        print(
            f"  {cname:8s} | AUROC={cal_report[cname]['auroc']:.4f} | "
            f"ECE raw={cal_report[cname]['raw_ece']:.4f} -> platt={cal_report[cname]['platt_ece']:.4f} | "
            f"Platt(a={a:.3f}, b={b:.3f})",
            flush=True,
        )

    mean_raw_ece = float(np.mean([v["raw_ece"] for v in cal_report.values()]))
    mean_temp_ece = float(np.mean([v["temp_ece"] for v in cal_report.values()]))
    mean_platt_ece = float(np.mean([v["platt_ece"] for v in cal_report.values()]))
    print(f"OOF Mean ECE: Raw={mean_raw_ece:.5f} | Temp1P={mean_temp_ece:.5f} | Platt2P={mean_platt_ece:.5f}", flush=True)

    cal_payload = {
        "model": "Inception1D_100Hz_Strodthoff2021",
        "method": "Per-class two-parameter Logistic (Platt) recalibration on 5-fold OOF logits",
        "mean_oof_ece_raw": round(mean_raw_ece, 5),
        "mean_oof_ece_temp1p": round(mean_temp_ece, 5),
        "mean_oof_ece_platt2p": round(mean_platt_ece, 5),
        "platt_params": {c: {"a": platt_params[c][0], "b": platt_params[c][1]} for c in CLASSES_13},
        "thresholds": p1_thresholds,
        "per_class_report": cal_report,
    }
    with open(os.path.join(RUN_DIR, "frozen_platt_calibration_and_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(cal_payload, f, indent=2)

    # 2. Protocol 2 OOF inference & threshold freezing
    print("\n=== 2. Inception1D Protocol 2 OOF Inference & Threshold Freezing ===", flush=True)
    a_vec = np.array([platt_params[c][0] for c in CLASSES_13], dtype=np.float64)
    b_vec = np.array([platt_params[c][1] for c in CLASSES_13], dtype=np.float64)
    p_single_all = expit(oof_logits.astype(np.float64) * a_vec[None, :] + b_vec[None, :])
    p_multi_all = p_single_all.copy()

    ext_mask = df["n_samples"].to_numpy() > 5000
    ext_indices = np.where(ext_mask)[0]
    ext_cohorts = sorted(df.loc[ext_mask, "cohort"].unique().tolist())
    h5s = {c: h5py.File(os.path.join(H5_CACHE_DIR, f"{c}_0p05_150hz_mv.h5"), "r") for c in ext_cohorts}

    parox_idx = [i for i, c in enumerate(CLASSES_13) if c in PAROXYSMAL_CLASSES]
    sust_idx = [i for i, c in enumerate(CLASSES_13) if c in SUSTAINED_CLASSES]
    norm_idx = CLASSES_13.index("NORM")

    total_win = 0
    total_rej = 0
    try:
        for fold in range(5):
            fold_ext = ext_indices[df["cv_fold"].to_numpy()[ext_indices] == fold]
            if len(fold_ext) == 0:
                continue
            ckpt = torch.load(os.path.join(RUN_DIR, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
            model = Inception1D(in_channels=12, num_classes=len(CLASSES_13)).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            batch_wins: List[np.ndarray] = []
            batch_owners: List[int] = []
            rec_win_probs: Dict[int, List[np.ndarray]] = {int(gi): [] for gi in fold_ext}

            def flush_batch() -> None:
                if not batch_wins:
                    return
                xb = torch.from_numpy(np.stack(batch_wins, axis=0)).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    z = model(xb).float().cpu().numpy()
                probs = expit(z.astype(np.float64) * a_vec[None, :] + b_vec[None, :])
                for owner, pr in zip(batch_owners, probs):
                    rec_win_probs[owner].append(pr)
                batch_wins.clear()
                batch_owners.clear()

            for gi in fold_ext:
                c = str(df.at[gi, "cohort"])
                hi = int(df.at[gi, "h5_index"])
                hf = h5s[c]
                s0 = int(hf["offsets"][hi])
                s1 = int(hf["offsets"][hi + 1])
                L = s1 - s0
                sig = hf["signals"][:, s0:s1]

                starts = list(range(0, L - 5000 + 1, 2500))
                if starts[-1] != L - 5000:
                    starts.append(L - 5000)

                for st in starts:
                    w = sig[:, st : st + 5000]
                    total_win += 1
                    if window_passes_qc(w):
                        batch_wins.append(w)
                        batch_owners.append(int(gi))
                        if len(batch_wins) >= 256:
                            flush_batch()
                    else:
                        total_rej += 1

            flush_batch()

            for gi in fold_ext:
                plist = rec_win_probs[int(gi)]
                if not plist:
                    continue
                arr = np.stack(plist, axis=0)
                agg = np.zeros(len(CLASSES_13), dtype=np.float64)
                agg[parox_idx] = np.max(arr[:, parox_idx], axis=0)
                agg[sust_idx] = np.mean(arr[:, sust_idx], axis=0)
                agg[norm_idx] = np.min(arr[:, norm_idx], axis=0)
                p_multi_all[gi] = agg
    finally:
        for hf in h5s.values():
            hf.close()

    np.save(os.path.join(RUN_DIR, "oof_probs_p1_65075x13.npy"), p_single_all.astype(np.float32))
    np.save(os.path.join(RUN_DIR, "oof_probs_p2_65075x13.npy"), p_multi_all.astype(np.float32))

    eq10_mask = ~ext_mask
    p2_thresholds: Dict[str, Dict[str, float]] = {}
    audit_per_class: Dict[str, Dict] = {}
    for ci, cname in enumerate(CLASSES_13):
        valid_all = m_all[:, ci] > 0.5
        yt_all = y_all[valid_all, ci]
        yp_all = p_multi_all[valid_all, ci]
        thrs = find_thresholds(yt_all, yp_all)
        p2_thresholds[cname] = thrs

        valid_10 = eq10_mask & valid_all
        valid_gt = ext_mask & valid_all
        audit_per_class[cname] = {
            "p2_auroc": round(float(roc_auc_score(yt_all, yp_all)), 5),
            "p2_auprc": round(float(average_precision_score(yt_all, yp_all)), 5),
            "p2_ece": round(compute_ece(yt_all, yp_all), 5),
            "p2_thr_f1": thrs["thr_f1"],
            "p2_thr_spec90": thrs["thr_spec90"],
            "p2_thr_spec95": thrs["thr_spec95"],
            "eq10s_at_p2_spec95": eval_at_thr(y_all[valid_10, ci], p_multi_all[valid_10, ci], thrs["thr_spec95"]),
            "gt10s_at_p2_spec95": eval_at_thr(y_all[valid_gt, ci], p_multi_all[valid_gt, ci], thrs["thr_spec95"]),
        }

    p2_payload = {
        "model": "Inception1D_100Hz_Strodthoff2021",
        "protocol": "Protocol_2_MultiWindow_MechanismSpecific",
        "total_windows_evaluated": int(total_win),
        "total_windows_qc_rejected": int(total_rej),
        "p2_macro_auroc": round(float(np.mean([v["p2_auroc"] for v in audit_per_class.values()])), 5),
        "p2_macro_auprc": round(float(np.mean([v["p2_auprc"] for v in audit_per_class.values()])), 5),
        "p2_mean_ece": round(float(np.mean([v["p2_ece"] for v in audit_per_class.values()])), 5),
        "thresholds_protocol2": p2_thresholds,
        "duration_stratified_audit": audit_per_class,
    }
    with open(os.path.join(RUN_DIR, "frozen_protocol2_thresholds_and_audit.json"), "w", encoding="utf-8") as f:
        json.dump(p2_payload, f, indent=2)

    # 3. PTB-XL Fold 10 internal test (1,888 ECGs / 1,652 patients)
    print("\n=== 3. Inception1D PTB-XL Fold 10 Internal Test ===", flush=True)
    ptb = pd.read_csv(PTBXL_CSV)
    ptb["h5_index"] = np.arange(len(ptb), dtype=np.int64)
    f10 = ptb[ptb["strat_fold"] == 10].reset_index(drop=True)
    assert len(f10) == 1888

    h5_p = os.path.join(H5_CACHE_DIR, "ptbxl_0p05_150hz_mv.h5")
    X = np.empty((len(f10), 12, 5000), dtype=np.float32)
    with h5py.File(h5_p, "r") as hf:
        starts = hf["center10s_starts"][:]
        for i, hi in enumerate(f10["h5_index"].to_numpy()):
            s = int(starts[hi])
            X[i] = hf["signals"][:, s : s + 5000]

    ens_logits = np.zeros((len(f10), len(CLASSES_13)), dtype=np.float64)
    for fold in range(5):
        ckpt = torch.load(os.path.join(RUN_DIR, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
        model = Inception1D(in_channels=12, num_classes=len(CLASSES_13)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        fold_z = []
        with torch.no_grad():
            for st in range(0, len(f10), 256):
                xb = torch.from_numpy(X[st : st + 256]).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    z = model(xb).float().cpu().numpy()
                fold_z.append(z)
        ens_logits += np.concatenate(fold_z, axis=0) / 5.0

    probs_cal = expit(ens_logits * a_vec[None, :] + b_vec[None, :])
    np.save(os.path.join(RUN_DIR, "ptbxl_fold10_ensemble_logits.npy"), ens_logits.astype(np.float32))
    np.save(os.path.join(RUN_DIR, "ptbxl_fold10_calibrated_probs.npy"), probs_cal.astype(np.float32))

    y_true = f10[LABEL_COLS].to_numpy(dtype=np.int32)
    pids = f10["patient_id"].astype(str).to_numpy()
    se_probs = np.load(os.path.join(SE_DIR, "ptbxl_fold10_calibrated_probs.npy")).astype(np.float64)
    with open(os.path.join(SE_DIR, "frozen_protocol2_thresholds_and_audit.json"), "r", encoding="utf-8") as f:
        se_p2_thrs = json.load(f)["thresholds_protocol2"]

    # Patient-clustered paired bootstrap (1,000 resamples, seed=2026)
    unique_pats = np.unique(pids)
    pat_to_rows = {p: np.where(pids == p)[0] for p in unique_pats}
    rng = np.random.default_rng(2026)
    n_boot = 1000

    inc_boot_aucs = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    inc_boot_aps = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    se_boot_aucs = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    se_boot_aps = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    inc_boot_eces = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    se_boot_eces = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)

    inc_thrs_f1 = np.array([p2_thresholds[c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)
    se_thrs_f1 = np.array([se_p2_thrs[c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)

    def make_bin(p_mat: np.ndarray, t_vec: np.ndarray) -> np.ndarray:
        yb_hat = (p_mat >= t_vec[None, :]).astype(np.int32)
        yb_hat[np.any(yb_hat[:, 1:] == 1, axis=1), 0] = 0
        return yb_hat

    inc_bin_full = make_bin(probs_cal, inc_thrs_f1)
    se_bin_full = make_bin(se_probs, se_thrs_f1)

    boot_inc_sf1 = np.zeros(n_boot, dtype=np.float64)
    boot_se_sf1 = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled_pats = rng.choice(unique_pats, size=len(unique_pats), replace=True)
        row_idx = np.concatenate([pat_to_rows[p] for p in sampled_pats])
        yb = y_true[row_idx]
        pb_inc = probs_cal[row_idx]
        pb_se = se_probs[row_idx]
        boot_inc_sf1[b] = f1_score(yb, inc_bin_full[row_idx], average="samples", zero_division=0)
        boot_se_sf1[b] = f1_score(yb, se_bin_full[row_idx], average="samples", zero_division=0)
        for ci in range(len(CLASSES_13)):
            pos = int(yb[:, ci].sum())
            if 1 <= pos < len(yb):
                inc_boot_aucs[b, ci] = roc_auc_score(yb[:, ci], pb_inc[:, ci])
                inc_boot_aps[b, ci] = average_precision_score(yb[:, ci], pb_inc[:, ci])
                se_boot_aucs[b, ci] = roc_auc_score(yb[:, ci], pb_se[:, ci])
                se_boot_aps[b, ci] = average_precision_score(yb[:, ci], pb_se[:, ci])
                inc_boot_eces[b, ci] = compute_ece(yb[:, ci], pb_inc[:, ci])
                se_boot_eces[b, ci] = compute_ece(yb[:, ci], pb_se[:, ci])

    per_class = {}
    paired_per_class = {}
    raw_pvals: Dict[str, float] = {}

    for ci, cname in enumerate(CLASSES_13):
        yt = y_true[:, ci]
        yp = probs_cal[:, ci]
        yp_se = se_probs[:, ci]
        yp_bin = inc_bin_full[:, ci]
        n_pos = int(yt.sum())
        auc = float(roc_auc_score(yt, yp))
        auc_se = float(roc_auc_score(yt, yp_se))
        ap = float(average_precision_score(yt, yp))
        ece = compute_ece(yt, yp)
        brier = float(np.mean((yp - yt) ** 2))
        slp, icpt = fit_calibration_slope_intercept(yt, yp) if n_pos >= 5 else (float("nan"), float("nan"))

        m_f1 = eval_at_thr(yt, yp, p2_thresholds[cname]["thr_f1"])
        # Note: apply NORM mutual exclusion for NORM F1/Sens/Spec
        tp = int(np.sum((yt == 1) & (yp_bin == 1)))
        tn = int(np.sum((yt == 0) & (yp_bin == 0)))
        fp = int(np.sum((yt == 0) & (yp_bin == 1)))
        fn = int(np.sum((yt == 1) & (yp_bin == 0)))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)

        t95 = p2_thresholds[cname]["thr_spec95"]
        p95 = (yp >= t95).astype(np.int32)
        sens95 = float(np.sum((yt == 1) & (p95 == 1)) / max(n_pos, 1))
        spec95 = float(np.sum((yt == 0) & (p95 == 0)) / max(len(yt) - n_pos, 1))

        ci_auc = np.nanpercentile(inc_boot_aucs[:, ci], [2.5, 97.5])
        ci_ap = np.nanpercentile(inc_boot_aps[:, ci], [2.5, 97.5])

        per_class[cname] = {
            "n_pos": n_pos,
            "prevalence_pct": round(100.0 * n_pos / len(yt), 2),
            "auroc": round(auc, 4),
            "auroc_ci95": [round(float(ci_auc[0]), 4), round(float(ci_auc[1]), 4)],
            "auprc": round(ap, 4),
            "auprc_ci95": [round(float(ci_ap[0]), 4), round(float(ci_ap[1]), 4)],
            "ece": round(ece, 4),
            "brier": round(brier, 4),
            "cal_slope": round(slp, 3) if np.isfinite(slp) else None,
            "cal_intercept": round(icpt, 3) if np.isfinite(icpt) else None,
            "sens_f1thr": round(sens, 4),
            "spec_f1thr": round(spec, 4),
            "f1_f1thr": round(f1, 4),
            "sens_at_oof_spec95_thr": round(sens95, 4),
            "actual_spec_at_oof_spec95_thr": round(spec95, 4),
        }

        diff_boot = se_boot_aucs[:, ci] - inc_boot_aucs[:, ci]
        diff_valid = diff_boot[np.isfinite(diff_boot)]
        d_ci = np.percentile(diff_valid, [2.5, 97.5])
        p_two = 2.0 * min(float(np.mean(diff_valid <= 0.0)), float(np.mean(diff_valid >= 0.0)))
        p_two = min(1.0, max(p_two, 1.0 / (len(diff_valid) + 1)))
        raw_pvals[cname] = p_two
        paired_per_class[cname] = {
            "se_resnet_auroc": round(auc_se, 4),
            "inception1d_auroc": round(auc, 4),
            "delta_se_minus_inc": round(auc_se - auc, 4),
            "delta_ci95": [round(float(d_ci[0]), 4), round(float(d_ci[1]), 4)],
            "p_raw": round(p_two, 6),
        }

    holm_p = holm_adjust(raw_pvals)
    for cname in CLASSES_13:
        paired_per_class[cname]["p_holm"] = holm_p[cname]

    inc_macro_auc = float(np.mean([v["auroc"] for v in per_class.values()]))
    se_macro_auc = float(np.mean([paired_per_class[c]["se_resnet_auroc"] for c in CLASSES_13]))
    inc_macro_ap = float(np.mean([v["auprc"] for v in per_class.values()]))
    inc_macro_ece = float(np.mean([v["ece"] for v in per_class.values()]))
    inc_macro_f1 = float(np.mean([v["f1_f1thr"] for v in per_class.values()]))
    inc_sample_f1 = float(f1_score(y_true, inc_bin_full, average="samples", zero_division=0))
    se_sample_f1 = float(f1_score(y_true, se_bin_full, average="samples", zero_division=0))

    inc_boot_m_auc = np.nanmean(inc_boot_aucs, axis=1)
    se_boot_m_auc = np.nanmean(se_boot_aucs, axis=1)
    inc_boot_m_ap = np.nanmean(inc_boot_aps, axis=1)
    se_boot_m_ap = np.nanmean(se_boot_aps, axis=1)
    inc_boot_m_ece = np.nanmean(inc_boot_eces, axis=1)
    se_boot_m_ece = np.nanmean(se_boot_eces, axis=1)

    def summarize_diff(se_v: np.ndarray, inc_v: np.ndarray, pt_diff: float) -> Dict:
        d = se_v - inc_v
        ci = np.nanpercentile(d, [2.5, 97.5])
        p2 = 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)))
        p2 = min(1.0, max(p2, 1.0 / (len(d) + 1)))
        return {
            "delta_se_minus_inc": round(pt_diff, 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "p_two_sided": round(p2, 6),
        }

    f10_report = {
        "cohort": "PTB-XL Fold 10 (Independent Internal Test)",
        "model": "Inception1D_100Hz_Strodthoff2021",
        "n_params": sum(p.numel() for p in Inception1D().parameters()),
        "n_ecgs": int(len(f10)),
        "n_unique_patients": int(len(unique_pats)),
        "bootstrap_method": f"Patient-clustered bootstrap ({n_boot} resamples)",
        "macro_auroc": round(inc_macro_auc, 4),
        "macro_auroc_ci95": [round(float(x), 4) for x in np.nanpercentile(inc_boot_m_auc, [2.5, 97.5])],
        "macro_auprc": round(inc_macro_ap, 4),
        "macro_auprc_ci95": [round(float(x), 4) for x in np.nanpercentile(inc_boot_m_ap, [2.5, 97.5])],
        "macro_ece": round(inc_macro_ece, 4),
        "macro_f1_oof_thr": round(inc_macro_f1, 4),
        "sample_averaged_f1_oof_thr": round(inc_sample_f1, 4),
        "per_class": per_class,
    }
    with open(os.path.join(RUN_DIR, "ptbxl_fold10_internal_test_report.json"), "w", encoding="utf-8") as f:
        json.dump(f10_report, f, indent=2)

    se_macro_ap = float(np.mean([average_precision_score(y_true[:, ci], se_probs[:, ci]) for ci in range(len(CLASSES_13))]))
    se_macro_ece = float(np.mean([compute_ece(y_true[:, ci], se_probs[:, ci]) for ci in range(len(CLASSES_13))]))

    paired_report = {
        "cohort": "PTB-XL Fold 10 (1,888 ECGs / 1,652 patients)",
        "method": "Patient-clustered paired bootstrap (1,000 resamples, seed=2026); Holm adjustment across 13 per-class AUROC tests",
        "macro_auroc_comparison": {
            "se_resnet1d": round(se_macro_auc, 4),
            "inception1d": round(inc_macro_auc, 4),
            **summarize_diff(se_boot_m_auc, inc_boot_m_auc, se_macro_auc - inc_macro_auc),
        },
        "macro_auprc_comparison": {
            "se_resnet1d": round(se_macro_ap, 4),
            "inception1d": round(inc_macro_ap, 4),
            **summarize_diff(se_boot_m_ap, inc_boot_m_ap, se_macro_ap - inc_macro_ap),
        },
        "macro_ece_comparison": {
            "se_resnet1d": round(se_macro_ece, 4),
            "inception1d": round(inc_macro_ece, 4),
            **summarize_diff(se_boot_m_ece, inc_boot_m_ece, se_macro_ece - inc_macro_ece),
        },
        "sample_f1_comparison": {
            "se_resnet1d": round(se_sample_f1, 4),
            "inception1d": round(inc_sample_f1, 4),
            **summarize_diff(boot_se_sf1, boot_inc_sf1, se_sample_f1 - inc_sample_f1),
        },
        "per_class_auroc_comparison": paired_per_class,
    }
    with open(os.path.join(RUN_DIR, "ptbxl_fold10_paired_comparison_vs_se_resnet1d.json"), "w", encoding="utf-8") as f:
        json.dump(paired_report, f, indent=2)

    print(
        f"\nInception1D Fold 10: Macro-AUROC={f10_report['macro_auroc']:.4f} {f10_report['macro_auroc_ci95']} | "
        f"Macro-AUPRC={f10_report['macro_auprc']:.4f} | Sample-F1={f10_report['sample_averaged_f1_oof_thr']:.4f}"
    )
    mc = paired_report["macro_auroc_comparison"]
    print(
        f"Paired vs SE-ResNet1D: SE={mc['se_resnet1d']:.4f} vs Inc={mc['inception1d']:.4f} | "
        f"Delta={mc['delta_se_minus_inc']:+.4f} {mc['ci95']} (p={mc['p_two_sided']:.4f})"
    )
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
