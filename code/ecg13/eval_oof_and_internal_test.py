"""
Stage C Post-Training Pipeline (Strictly Blinded to SPH):
  1. Per-class two-parameter Logistic (Platt) recalibration on 65,075 OOF logits
     vs raw logits vs 1-parameter temperature scaling (ECE, Brier, calibration intercept/slope).
  2. Freeze OOF operating thresholds (F1-optimal, Specificity=0.90, Specificity=0.95).
  3. M2/S3 head-to-head comparison on extended-recording development pool (>10s, n=18,819):
     Protocol 1 (centered 10s single-window) vs Protocol 2 (per-window QC-gated 50%-overlapping
     multi-window mechanism-specific aggregation: max for 2AVB/PVC/PAC, mean for sustained, min for NORM).
  4. 5-fold equal-weight ensemble evaluation on independent internal test set PTB-XL Fold 10
     (1,888 ECGs / 1,652 patients) with patient-clustered bootstrap 95% CIs (1,000 resamples).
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
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.dataset import CLASSES_13, H5_CACHE_DIR, LABEL_COLS, MASK_COLS
from ecg13.models import SEResNet1D

RUN_DIR = r"O:\ECG AI project\runs\se_resnet1d_5fold"
SPLITS_CSV = r"O:\ECG AI project\data\AfterPolish\dev_65075_splits_frozen.csv"
PTBXL_CSV = r"O:\ECG AI project\data\AfterPolish\ptbxl\ptbxl_cleaned_13class.csv"

PAROXYSMAL_CLASSES = {"2AVB", "PVC", "PAC"}
SUSTAINED_CLASSES = {"MI", "STTC", "LVH", "LBBB", "RBBB", "1AVB", "3AVB", "WPW", "AFIB_AFL"}

# QC-4 0.5 Hz 2nd-order Butterworth high-pass coefficients (at 500 Hz)
B_HP05, A_HP05 = butter(2, 0.5, btype="highpass", fs=500.0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc = float(np.mean(y_true[in_bin]))
            conf = float(np.mean(y_prob[in_bin]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def fit_platt_2param(z: np.ndarray, y: np.ndarray, l2_reg: float = 1e-3) -> Tuple[float, float]:
    """Fit p = sigmoid(a * z + b) with mild L2 penalty toward (a=1, b=0)."""
    z = z.astype(np.float64)
    y = y.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        lp = a * z + b
        loss = np.mean(np.maximum(lp, 0.0) - lp * y + np.log1p(np.exp(-np.abs(lp))))
        reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def fit_temp_1param(z: np.ndarray, y: np.ndarray) -> float:
    """Fit 1-parameter temperature scaling p = sigmoid(z / T)."""
    z = z.astype(np.float64)
    y = y.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        t = max(float(params[0]), 0.05)
        lp = z / t
        return float(np.mean(np.maximum(lp, 0.0) - lp * y + np.log1p(np.exp(-np.abs(lp)))))

    res = minimize(nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def fit_calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Calibration slope & intercept (in-the-large) per Van Calster / Riley BMJ 2024 Part 2."""
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_clip / (1.0 - p_clip))
    y = y.astype(np.float64)
    # 1. Intercept (slope fixed = 1)
    def nll_int(b_arr: np.ndarray) -> float:
        s = lp + b_arr[0]
        return float(np.mean(np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))))
    res_int = minimize(nll_int, x0=np.array([0.0]), method="BFGS")
    cal_int = float(res_int.x[0])

    # 2. Slope & intercept jointly
    def nll_slp(ab: np.ndarray) -> float:
        s = ab[0] * lp + ab[1]
        return float(np.mean(np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))))
    res_slp = minimize(nll_slp, x0=np.array([1.0, 0.0]), method="BFGS")
    cal_slp = float(res_slp.x[0])
    return cal_slp, cal_int


def find_thresholds(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    fpr, tpr, thr = roc_curve(y, p)
    spec = 1.0 - fpr
    # Spec >= 0.90 and Spec >= 0.95 (smallest threshold achieving target specificity -> highest sensitivity)
    idx90 = np.where(spec >= 0.90)[0]
    thr_spec90 = float(thr[idx90[-1]]) if len(idx90) > 0 else 0.5
    idx95 = np.where(spec >= 0.95)[0]
    thr_spec95 = float(thr[idx95[-1]]) if len(idx95) > 0 else 0.5

    # F1-optimal over 200 quantile/grid thresholds
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 199), np.quantile(p, np.linspace(0.5, 0.999, 100))]))
    best_f1, best_t = -1.0, 0.5
    for t in grid:
        f1 = f1_score(y, (p >= t).astype(np.int32), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return {
        "thr_f1": round(best_t, 5),
        "oof_f1_at_thr": round(best_f1, 4),
        "thr_spec90": round(thr_spec90, 5),
        "thr_spec95": round(thr_spec95, 5),
    }


def window_passes_qc(w_mv: np.ndarray) -> bool:
    """Fast QC-1..4 check on a 10s (12, 5000) window in physical mV."""
    if w_mv.shape != (12, 5000) or not np.isfinite(w_mv).all():
        return False
    # QC-3: |x| >= 20 mV
    if np.max(np.abs(w_mv)) >= 20.0:
        return False
    # QC-2a: full-window dead lead (< 1e-6 mV)
    if np.min(np.std(w_mv, axis=1)) < 1e-6:
        return False
    # QC-2b: contiguous >= 2.0s (1000 samples) flatline |dx| < 1e-6 mV
    dx = np.abs(np.diff(w_mv, axis=1)) < 1e-6
    for ch in range(12):
        if np.sum(dx[ch]) >= 1000:
            # Check max contiguous run
            padded = np.concatenate(([0], dx[ch].view(np.int8), [0]))
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            if len(starts) > 0 and np.max(ends - starts) >= 1000:
                return False
    # QC-4: 0.5 Hz HP detrended |x_hp| > 10 mV or mean_std > 1.0 mV
    w_hp = filtfilt(B_HP05, A_HP05, w_mv.astype(np.float64), axis=1)
    if np.max(np.abs(w_hp)) > 10.0 or np.mean(np.std(w_hp, axis=1)) > 1.0:
        return False
    return True


def run_m2_s3_window_comparison(
    df: pd.DataFrame,
    oof_logits_center: np.ndarray,
    platt_params: Dict[str, Tuple[float, float]],
) -> Dict:
    """
    Compare Protocol 1 (centered 10s single window) vs Protocol 2 (per-window QC-gated
    50%-overlapping multi-window mechanism-specific aggregation) strictly on OOF models
    over extended recordings (> 10 s, n = 18,819).
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext_mask = df["n_samples"].to_numpy() > 5000
    ext_indices = np.where(ext_mask)[0]
    print(f"\n=== M2/S3 OOF Multi-Window Evaluation on {len(ext_indices):,} extended recordings (>10s) ===", flush=True)

    # Pre-open H5 files for extended cohorts
    ext_cohorts = sorted(df.loc[ext_mask, "cohort"].unique().tolist())
    h5s = {c: h5py.File(os.path.join(H5_CACHE_DIR, f"{c}_0p05_150hz_mv.h5"), "r") for c in ext_cohorts}

    # Build calibrated single-window probabilities for all 65,075
    a_vec = np.array([platt_params[c][0] for c in CLASSES_13], dtype=np.float64)
    b_vec = np.array([platt_params[c][1] for c in CLASSES_13], dtype=np.float64)
    p_single_all = expit(oof_logits_center.astype(np.float64) * a_vec[None, :] + b_vec[None, :])
    p_multi_all = p_single_all.copy()

    parox_idx = [i for i, c in enumerate(CLASSES_13) if c in PAROXYSMAL_CLASSES]
    sust_idx = [i for i, c in enumerate(CLASSES_13) if c in SUSTAINED_CLASSES]
    norm_idx = CLASSES_13.index("NORM")

    total_windows_eval = 0
    total_windows_qc_rej = 0

    try:
        for fold in range(5):
            fold_ext = ext_indices[df["cv_fold"].to_numpy()[ext_indices] == fold]
            if len(fold_ext) == 0:
                continue
            ckpt = torch.load(os.path.join(RUN_DIR, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
            model = SEResNet1D(in_channels=12, num_classes=len(CLASSES_13)).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            # Collect all valid 50%-overlapping windows for this fold in batches
            batch_wins = []
            batch_owners = []  # global row index in df

            # Store per-record window probs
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
                sig = hf["signals"][:, s0:s1]  # (12, L)

                # 50%-overlapping 10s windows (stride 2500) + tail-aligned final window
                starts = list(range(0, L - 5000 + 1, 2500))
                if starts[-1] != L - 5000:
                    starts.append(L - 5000)

                for st in starts:
                    w = sig[:, st : st + 5000]
                    total_windows_eval += 1
                    if window_passes_qc(w):
                        batch_wins.append(w)
                        batch_owners.append(int(gi))
                        if len(batch_wins) >= 256:
                            flush_batch()
                    else:
                        total_windows_qc_rej += 1

            flush_batch()

            # Aggregate per-record mechanism-specific probabilities
            for gi in fold_ext:
                plist = rec_win_probs[int(gi)]
                if len(plist) == 0:
                    continue  # fallback to centered 10s
                arr = np.stack(plist, axis=0)  # (W, 13)
                agg = np.zeros(len(CLASSES_13), dtype=np.float64)
                agg[parox_idx] = np.max(arr[:, parox_idx], axis=0)
                agg[sust_idx] = np.mean(arr[:, sust_idx], axis=0)
                agg[norm_idx] = np.min(arr[:, norm_idx], axis=0)
                p_multi_all[gi] = agg
    finally:
        for hf in h5s.values():
            hf.close()

    # Evaluate Protocol 1 vs Protocol 2 on extended-recording subset AND full 65,075 OOF
    y_all = df[LABEL_COLS].to_numpy(dtype=np.float64)
    m_all = df[MASK_COLS].to_numpy(dtype=np.float64)

    def summarize_subset(mask_rows: np.ndarray, p_mat: np.ndarray) -> Dict:
        res = {}
        for ci, cname in enumerate(CLASSES_13):
            valid = mask_rows & (m_all[:, ci] > 0.5)
            yt = y_all[valid, ci]
            yp = p_mat[valid, ci]
            n_pos = int(np.sum(yt))
            if n_pos < 2 or n_pos == len(yt):
                continue
            auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            ece = compute_ece(yt, yp)
            # Sensitivity at Specificity = 0.95 on this subset
            fpr, tpr, _ = roc_curve(yt, yp)
            idx95 = np.where((1.0 - fpr) >= 0.95)[0]
            sens95 = float(tpr[idx95[-1]]) if len(idx95) > 0 else float("nan")
            res[cname] = {
                "n_valid": int(len(yt)),
                "n_pos": n_pos,
                "auroc": round(auc, 5),
                "auprc": round(ap, 5),
                "ece": round(ece, 5),
                "sens_at_spec95": round(sens95, 5),
            }
        return res

    ext_p1 = summarize_subset(ext_mask, p_single_all)
    ext_p2 = summarize_subset(ext_mask, p_multi_all)
    all_p1 = summarize_subset(np.ones(len(df), dtype=bool), p_single_all)
    all_p2 = summarize_subset(np.ones(len(df), dtype=bool), p_multi_all)

    # Pre-specified decision check on paroxysmal classes (PVC, PAC, 2AVB) & overall ECE
    mean_ece_p1 = float(np.mean([v["ece"] for v in all_p1.values()]))
    mean_ece_p2 = float(np.mean([v["ece"] for v in all_p2.values()]))
    parox_delta_auc = {
        c: round(ext_p2[c]["auroc"] - ext_p1[c]["auroc"], 5)
        for c in ["2AVB", "PVC", "PAC"] if c in ext_p1 and c in ext_p2
    }
    parox_delta_ap = {
        c: round(ext_p2[c]["auprc"] - ext_p1[c]["auprc"], 5)
        for c in ["2AVB", "PVC", "PAC"] if c in ext_p1 and c in ext_p2
    }

    # Lock decision per pre-specified rule
    parox_improved = (
        parox_delta_auc.get("PVC", 0.0) > 0.002
        and parox_delta_auc.get("PAC", 0.0) > 0.002
        and (mean_ece_p2 <= mean_ece_p1 + 0.001)
    )
    selected = "Protocol_2_MultiWindow_MechanismSpecific" if parox_improved else "Protocol_1_Centered10s_SingleWindow"

    print(f"Extended windows evaluated: {total_windows_eval:,} (QC rejected: {total_windows_qc_rej:,}, {100*total_windows_qc_rej/max(total_windows_eval,1):.2f}%) in {time.time()-t0:.1f}s")
    print(f"Paroxysmal extended-subset AUROC delta (P2 - P1): {parox_delta_auc}")
    print(f"Paroxysmal extended-subset AUPRC delta (P2 - P1): {parox_delta_ap}")
    print(f"Full OOF Mean ECE: P1={mean_ece_p1:.5f} vs P2={mean_ece_p2:.5f} -> Locked Primary: {selected}")

    return {
        "extended_records_n": int(len(ext_indices)),
        "total_windows_evaluated": int(total_windows_eval),
        "total_windows_qc_rejected": int(total_windows_qc_rej),
        "parox_extended_auroc_delta_p2_minus_p1": parox_delta_auc,
        "parox_extended_auprc_delta_p2_minus_p1": parox_delta_ap,
        "full_oof_mean_ece_p1": round(mean_ece_p1, 5),
        "full_oof_mean_ece_p2": round(mean_ece_p2, 5),
        "locked_primary_protocol": selected,
        "extended_subset_protocol1": ext_p1,
        "extended_subset_protocol2": ext_p2,
        "full_oof_protocol1": all_p1,
        "full_oof_protocol2": all_p2,
    }


def eval_ptbxl_fold10(
    platt_params: Dict[str, Tuple[float, float]],
    thresholds: Dict[str, Dict[str, float]],
    n_boot: int = 1000,
) -> Dict:
    """
    Evaluate 5-fold equal-weight ensemble on independent internal test set PTB-XL Fold 10
    (1,888 ECGs / 1,652 patients) with patient-clustered bootstrap 95% CIs.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ptb = pd.read_csv(PTBXL_CSV)
    ptb["h5_index"] = np.arange(len(ptb), dtype=np.int64)
    f10 = ptb[ptb["strat_fold"] == 10].reset_index(drop=True)
    assert len(f10) == 1888, f"Expected 1,888 PTB-XL Fold 10 rows, got {len(f10)}"

    # Load all 1,888 centered 10s waveforms (exact 10s in PTB-XL) from ptbxl H5
    h5_p = os.path.join(H5_CACHE_DIR, "ptbxl_0p05_150hz_mv.h5")
    X = np.empty((len(f10), 12, 5000), dtype=np.float32)
    with h5py.File(h5_p, "r") as hf:
        starts = hf["center10s_starts"][:]
        for i, hi in enumerate(f10["h5_index"].to_numpy()):
            s = int(starts[hi])
            X[i] = hf["signals"][:, s : s + 5000]

    # 5-fold equal-weight ensemble logits
    ens_logits = np.zeros((len(f10), len(CLASSES_13)), dtype=np.float64)
    for fold in range(5):
        ckpt = torch.load(os.path.join(RUN_DIR, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
        model = SEResNet1D(in_channels=12, num_classes=len(CLASSES_13)).to(device)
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

    a_vec = np.array([platt_params[c][0] for c in CLASSES_13], dtype=np.float64)
    b_vec = np.array([platt_params[c][1] for c in CLASSES_13], dtype=np.float64)
    probs_cal = expit(ens_logits * a_vec[None, :] + b_vec[None, :])
    probs_raw = expit(ens_logits)

    np.save(os.path.join(RUN_DIR, "ptbxl_fold10_ensemble_logits.npy"), ens_logits.astype(np.float32))
    np.save(os.path.join(RUN_DIR, "ptbxl_fold10_calibrated_probs.npy"), probs_cal.astype(np.float32))

    y_true = f10[LABEL_COLS].to_numpy(dtype=np.int32)
    pids = f10["patient_id"].astype(str).to_numpy()

    # Patient-clustered bootstrap (1,000 resamples by unique patient_id)
    unique_pats = np.unique(pids)
    pat_to_rows = {p: np.where(pids == p)[0] for p in unique_pats}
    rng = np.random.default_rng(2026)

    boot_aucs = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    boot_aps = np.full((n_boot, len(CLASSES_13)), np.nan, dtype=np.float64)
    for b in range(n_boot):
        sampled_pats = rng.choice(unique_pats, size=len(unique_pats), replace=True)
        row_idx = np.concatenate([pat_to_rows[p] for p in sampled_pats])
        yb = y_true[row_idx]
        pb = probs_cal[row_idx]
        for ci in range(len(CLASSES_13)):
            pos = int(yb[:, ci].sum())
            if pos >= 1 and pos < len(yb):
                boot_aucs[b, ci] = roc_auc_score(yb[:, ci], pb[:, ci])
                boot_aps[b, ci] = average_precision_score(yb[:, ci], pb[:, ci])

    boot_macro_aucs = np.nanmean(boot_aucs, axis=1)
    boot_macro_aps = np.nanmean(boot_aps, axis=1)

    # Binary predictions at frozen OOF F1 thresholds + NORM mutual-exclusion rule
    thrs_f1 = np.array([thresholds[c]["thr_f1"] for c in CLASSES_13], dtype=np.float64)
    y_pred_bin = (probs_cal >= thrs_f1[None, :]).astype(np.int32)
    # NORM mutual exclusion: if any of the 12 abnormal classes is positive, set NORM = 0
    any_abn = np.any(y_pred_bin[:, 1:] == 1, axis=1)
    y_pred_bin[any_abn, 0] = 0

    per_class = {}
    for ci, cname in enumerate(CLASSES_13):
        yt = y_true[:, ci]
        yp = probs_cal[:, ci]
        yp_bin = y_pred_bin[:, ci]
        n_pos = int(yt.sum())
        auc = float(roc_auc_score(yt, yp))
        ap = float(average_precision_score(yt, yp))
        ece = compute_ece(yt, yp)
        brier = float(np.mean((yp - yt) ** 2))
        slp, icpt = fit_calibration_slope_intercept(yt, yp) if n_pos >= 5 else (float("nan"), float("nan"))

        tp = int(np.sum((yt == 1) & (yp_bin == 1)))
        tn = int(np.sum((yt == 0) & (yp_bin == 0)))
        fp = int(np.sum((yt == 0) & (yp_bin == 1)))
        fn = int(np.sum((yt == 1) & (yp_bin == 0)))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)

        # Sensitivity at frozen OOF Spec=0.95 threshold
        t95 = thresholds[cname]["thr_spec95"]
        p95 = (yp >= t95).astype(np.int32)
        sens_at_oof95 = float(np.sum((yt == 1) & (p95 == 1)) / max(n_pos, 1))
        spec_at_oof95 = float(np.sum((yt == 0) & (p95 == 0)) / max(len(yt) - n_pos, 1))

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
            "cal_slope": round(slp, 3) if np.isfinite(slp) else None,
            "cal_intercept": round(icpt, 3) if np.isfinite(icpt) else None,
            "sens_f1thr": round(sens, 4),
            "spec_f1thr": round(spec, 4),
            "f1_f1thr": round(f1, 4),
            "sens_at_oof_spec95_thr": round(sens_at_oof95, 4),
            "actual_spec_at_oof_spec95_thr": round(spec_at_oof95, 4),
        }

    macro_auc = float(np.mean([v["auroc"] for v in per_class.values()]))
    macro_ap = float(np.mean([v["auprc"] for v in per_class.values()]))
    macro_ece = float(np.mean([v["ece"] for v in per_class.values()]))
    macro_f1 = float(np.mean([v["f1_f1thr"] for v in per_class.values()]))
    sample_f1 = float(f1_score(y_true, y_pred_bin, average="samples", zero_division=0))

    ci_m_auc = np.nanpercentile(boot_macro_aucs, [2.5, 97.5])
    ci_m_ap = np.nanpercentile(boot_macro_aps, [2.5, 97.5])

    return {
        "cohort": "PTB-XL Fold 10 (Independent Internal Test)",
        "n_records": int(len(f10)),
        "n_unique_patients": int(len(unique_pats)),
        "bootstrap_method": f"Patient-clustered bootstrap ({n_boot} resamples)",
        "macro_auroc": round(macro_auc, 4),
        "macro_auroc_ci95": [round(float(ci_m_auc[0]), 4), round(float(ci_m_auc[1]), 4)],
        "macro_auprc": round(macro_ap, 4),
        "macro_auprc_ci95": [round(float(ci_m_ap[0]), 4), round(float(ci_m_ap[1]), 4)],
        "macro_ece": round(macro_ece, 4),
        "macro_f1_oof_thr": round(macro_f1, 4),
        "sample_averaged_f1_oof_thr": round(sample_f1, 4),
        "per_class": per_class,
    }


def main() -> None:
    df = pd.read_csv(SPLITS_CSV)
    oof_logits = np.load(os.path.join(RUN_DIR, "oof_logits_65075x13.npy"))
    y_all = df[LABEL_COLS].to_numpy(dtype=np.float64)
    m_all = df[MASK_COLS].to_numpy(dtype=np.float64)

    print("=== 1. OOF Per-Class Platt (2-Param Logistic) vs Temp Scaling vs Raw ===", flush=True)
    platt_params: Dict[str, Tuple[float, float]] = {}
    thresholds: Dict[str, Dict[str, float]] = {}
    cal_report = {}

    for ci, cname in enumerate(CLASSES_13):
        valid = m_all[:, ci] > 0.5
        z = oof_logits[valid, ci].astype(np.float64)
        y = y_all[valid, ci].astype(np.float64)
        n_pos = int(y.sum())

        p_raw = expit(z)
        T = fit_temp_1param(z, y)
        p_temp = expit(z / T)

        # Mild L2 regularization stronger for ultra-rare classes (< 200 events)
        reg = 5e-3 if n_pos < 200 else 1e-3
        a, b = fit_platt_2param(z, y, l2_reg=reg)
        p_platt = expit(a * z + b)

        platt_params[cname] = (a, b)
        thresholds[cname] = find_thresholds(y, p_platt)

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
            "thresholds": thresholds[cname],
        }
        print(
            f"  {cname:<10} n+={n_pos:>5} | AUC={cal_report[cname]['auroc']:.4f} | "
            f"ECE raw={cal_report[cname]['raw_ece']:.4f} temp={cal_report[cname]['temp_ece']:.4f} platt={cal_report[cname]['platt_ece']:.4f} | "
            f"Platt(a={a:.3f}, b={b:.3f}) | thr_F1={thresholds[cname]['thr_f1']:.3f} (F1={thresholds[cname]['oof_f1_at_thr']:.3f})",
            flush=True,
        )

    mean_raw_ece = float(np.mean([v["raw_ece"] for v in cal_report.values()]))
    mean_temp_ece = float(np.mean([v["temp_ece"] for v in cal_report.values()]))
    mean_platt_ece = float(np.mean([v["platt_ece"] for v in cal_report.values()]))
    print(f"OOF Mean ECE: Raw={mean_raw_ece:.5f} | Temp1P={mean_temp_ece:.5f} | Platt2P={mean_platt_ece:.5f}", flush=True)

    # Save frozen calibration & thresholds artifact
    frozen_cal = {
        "method": "Per-class two-parameter Logistic (Platt) recalibration on 5-fold OOF logits",
        "mean_oof_ece_raw": round(mean_raw_ece, 5),
        "mean_oof_ece_temp1p": round(mean_temp_ece, 5),
        "mean_oof_ece_platt2p": round(mean_platt_ece, 5),
        "platt_params": {c: {"a": platt_params[c][0], "b": platt_params[c][1]} for c in CLASSES_13},
        "thresholds": thresholds,
        "per_class_report": cal_report,
    }
    with open(os.path.join(RUN_DIR, "frozen_platt_calibration_and_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(frozen_cal, f, indent=2)

    # 2. M2/S3 OOF Single-Window vs Multi-Window Head-to-Head Comparison
    win_report = run_m2_s3_window_comparison(df, oof_logits, platt_params)
    with open(os.path.join(RUN_DIR, "m2_s3_oof_window_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(win_report, f, indent=2)

    # 3. Independent Internal Test: PTB-XL Fold 10 (1,888 ECGs / 1,652 patients)
    print("\n=== 3. Evaluating 5-Fold Ensemble on Independent Internal Test (PTB-XL Fold 10) ===", flush=True)
    f10_report = eval_ptbxl_fold10(platt_params, thresholds, n_boot=1000)
    with open(os.path.join(RUN_DIR, "ptbxl_fold10_internal_test_report.json"), "w", encoding="utf-8") as f:
        json.dump(f10_report, f, indent=2)

    print(
        f"PTB-XL Fold 10 (N=1,888, 1,652 patients) | "
        f"Macro-AUROC = {f10_report['macro_auroc']:.4f} (95% CI {f10_report['macro_auroc_ci95']}) | "
        f"Macro-AUPRC = {f10_report['macro_auprc']:.4f} (95% CI {f10_report['macro_auprc_ci95']}) | "
        f"Macro-ECE = {f10_report['macro_ece']:.4f} | Sample-F1 = {f10_report['sample_averaged_f1_oof_thr']:.4f}",
        flush=True,
    )
    for cname in CLASSES_13:
        r = f10_report["per_class"][cname]
        print(
            f"  {cname:<10} n+={r['n_pos']:>3} | AUC={r['auroc']:.4f} {r['auroc_ci95']} | "
            f"AP={r['auprc']:.4f} | ECE={r['ece']:.4f} | F1={r['f1_f1thr']:.4f} | Sens@OOF95={r['sens_at_oof_spec95_thr']:.4f} (Spec={r['actual_spec_at_oof_spec95_thr']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
