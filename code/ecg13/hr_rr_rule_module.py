"""
D2: Standalone Deterministic Ventricular Rate / RR-Interval Post-Processing Rule Module
(Strodthoff et al., Sci Data 2023; Reyna et al., Physiol Meas 2022).

Locked Hierarchical Decision Order:
  Step 1: 13-class binary predictions at frozen OOF Protocol 2 thresholds
  Step 2: NORM mutual-exclusion rule (if any of 12 abnormal classes == 1 -> NORM = 0)
  Step 3: Deterministic HR/RR rule strictly on candidate NORM (NORM == 1 after Step 2):
          - Primary locked rule (HR_ONLY):
              hr_bpm < 60.0  -> flag sinus_bradycardia, override NORM = 0
              hr_bpm > 100.0 -> flag sinus_tachycardia, override NORM = 0
              rr_range_ms > 160.0 -> flag sinus_arrhythmia_advisory (advisory only; keeps NORM)
          - Secondary comparator (HR_PLUS_RR_RANGE):
              additionally overrides NORM = 0 when rr_range_ms > 160.0.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from wfdb import processing

FS = 500
FALLBACK_LEADS = [1, 10, 9, 0, 5, 11]  # II, V5, V4, I, aVF, V6
HR_BRADY_CUTOFF = 60.0
HR_TACHY_CUTOFF = 100.0
RR_RANGE_CUTOFF_MS = 160.0
RR_MIN_VALID_S = 0.20  # 300 bpm ceiling
RR_MAX_VALID_S = 2.50  # 24 bpm floor


def _detect_single_lead(sig_1d: np.ndarray, fs: int = FS) -> Tuple[bool, float, float, int]:
    """Run wfdb XQRS on a 1D physical mV lead and return (ok, hr_bpm, rr_range_ms, n_peaks)."""
    try:
        peaks = processing.xqrs_detect(sig=sig_1d.astype(np.float64), fs=fs, verbose=False)
    except Exception:
        return False, float("nan"), float("nan"), 0
    if peaks is None or len(peaks) < 4:
        return False, float("nan"), float("nan"), int(0 if peaks is None else len(peaks))

    rr_s = np.diff(peaks) / float(fs)
    valid = (rr_s >= RR_MIN_VALID_S) & (rr_s <= RR_MAX_VALID_S)
    if np.sum(valid) < 3 or (np.sum(valid) / len(rr_s)) < 0.60:
        return False, float("nan"), float("nan"), int(len(peaks))

    rr_v = rr_s[valid]
    med_rr = float(np.median(rr_v))
    hr_bpm = 60.0 / med_rr
    if not (25.0 <= hr_bpm <= 250.0):
        return False, float("nan"), float("nan"), int(len(peaks))

    rr_range_ms = float((np.max(rr_v) - np.min(rr_v)) * 1000.0) if len(rr_v) >= 4 else float("nan")
    return True, hr_bpm, rr_range_ms, int(len(peaks))


def measure_hr_rr_12lead(sig_12x5000: np.ndarray, fs: int = FS) -> Tuple[float, float, int, int]:
    """
    Deterministic 12-lead HR/RR measurement on a centered 10s (12, 5000) window in mV.
    Returns: (hr_bpm, rr_range_ms, lead_used, n_peaks); lead_used == -1 if detection failed.
    """
    for ld in FALLBACK_LEADS:
        ok, hr, rrr, npk = _detect_single_lead(sig_12x5000[ld], fs=fs)
        if ok:
            return hr, rrr, ld, npk
    return float("nan"), float("nan"), -1, 0


def _worker_batch(args: Tuple[str, np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h5_path, indices, starts = args
    n = len(indices)
    hr_arr = np.full(n, np.nan, dtype=np.float32)
    rrr_arr = np.full(n, np.nan, dtype=np.float32)
    ld_arr = np.full(n, -1, dtype=np.int16)
    npk_arr = np.zeros(n, dtype=np.int16)
    with h5py.File(h5_path, "r") as hf:
        sigs = hf["signals"]
        for i in range(n):
            s = int(starts[i])
            w = sigs[:, s : s + 5000]
            hr, rrr, ld, npk = measure_hr_rr_12lead(w, fs=FS)
            hr_arr[i] = hr
            rrr_arr[i] = rrr
            ld_arr[i] = ld
            npk_arr[i] = npk
    return hr_arr, rrr_arr, ld_arr, npk_arr


def batch_measure_h5(
    h5_path: str,
    h5_indices: np.ndarray,
    n_workers: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel deterministic HR/RR extraction from an ecg13_h5_v1 cache file."""
    with h5py.File(h5_path, "r") as hf:
        all_starts = hf["center10s_starts"][:]
    starts = all_starts[h5_indices]

    chunks = np.array_split(np.arange(len(h5_indices)), max(n_workers * 2, 1))
    tasks = [(h5_path, h5_indices[ch], starts[ch]) for ch in chunks if len(ch) > 0]

    hrs, rrrs, lds, npks = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for hr, rrr, ld, npk in ex.map(_worker_batch, tasks):
            hrs.append(hr)
            rrrs.append(rrr)
            lds.append(ld)
            npks.append(npk)
    return (
        np.concatenate(hrs),
        np.concatenate(rrrs),
        np.concatenate(lds),
        np.concatenate(npks),
    )


def apply_hierarchical_hr_rules(
    y_pred_bin_after_mutex: np.ndarray,
    hr_bpm: np.ndarray,
    rr_range_ms: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Apply locked Step 3 deterministic HR/RR rules strictly on candidate NORM records
    (where y_pred_bin_after_mutex[:, 0] == 1).
    """
    cand_norm = y_pred_bin_after_mutex[:, 0] == 1
    valid_hr = np.isfinite(hr_bpm)
    valid_rr = np.isfinite(rr_range_ms)

    flag_brady = cand_norm & valid_hr & (hr_bpm < HR_BRADY_CUTOFF)
    flag_tachy = cand_norm & valid_hr & (hr_bpm > HR_TACHY_CUTOFF)
    flag_sa_adv = cand_norm & valid_rr & (rr_range_ms > RR_RANGE_CUTOFF_MS)

    # Primary locked rule: only HR < 60 or HR > 100 overrides NORM = 0
    y_primary = y_pred_bin_after_mutex.copy()
    y_primary[flag_brady | flag_tachy, 0] = 0

    # Secondary comparator: also override NORM = 0 when RR range > 160 ms
    y_with_sa = y_primary.copy()
    y_with_sa[flag_sa_adv, 0] = 0

    return {
        "y_pred_primary_hr_only": y_primary,
        "y_pred_comparator_hr_plus_rr": y_with_sa,
        "flag_sinus_brady": flag_brady,
        "flag_sinus_tachy": flag_tachy,
        "flag_sinus_arrhythmia_advisory": flag_sa_adv,
    }


def validate_on_dev_pool() -> None:
    """
    Validate deterministic XQRS HR/RR detector strictly on development pool (Chapman & PTB-XL Folds 1-9)
    before freezing module parameters (zero SPH access).
    """
    t0 = time.time()
    out_dir = r"O:\ECG AI project\runs\hr_rr_rule_module"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate on Chapman (25,662 dev records with explicit SNOMED SB=426177001 / ST=427084000 / SA=427393009)
    chap_csv = r"O:\ECG AI project\data\AfterPolish\chapman\chapman_cleaned_13class.csv"
    chap_h5 = r"O:\ECG AI project\data\AfterPolish\_cache\chapman_0p05_150hz_mv.h5"
    df_c = pd.read_csv(chap_csv, usecols=["record_id", "diagnosis_raw", "label_NORM", "label_AFIB_AFL"])
    idx_c = np.arange(len(df_c), dtype=np.int64)
    print(f"Running deterministic XQRS HR/RR validation on Chapman ({len(df_c):,} dev records)...", flush=True)
    hr_c, rrr_c, ld_c, npk_c = batch_measure_h5(chap_h5, idx_c, n_workers=8)

    diag = df_c["diagnosis_raw"].fillna("").astype(str)
    is_sb = diag.str.contains("426177001").to_numpy()
    is_st = diag.str.contains("427084000").to_numpy()
    is_sa = diag.str.contains("427393009").to_numpy()
    is_norm = (df_c["label_NORM"].to_numpy() == 1)
    is_non_af = (df_c["label_AFIB_AFL"].to_numpy() == 0)

    det_ok_c = ld_c >= 0
    lead2_ok_c = ld_c == 1
    pred_sb = det_ok_c & (hr_c < HR_BRADY_CUTOFF)
    pred_st = det_ok_c & (hr_c > HR_TACHY_CUTOFF)
    pred_sa = det_ok_c & np.isfinite(rrr_c) & (rrr_c > RR_RANGE_CUTOFF_MS)

    def bin_metrics(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        yt_m, yp_m = yt[mask], yp[mask]
        tp = int(np.sum((yt_m == 1) & (yp_m == 1)))
        tn = int(np.sum((yt_m == 0) & (yp_m == 0)))
        fp = int(np.sum((yt_m == 0) & (yp_m == 1)))
        fn = int(np.sum((yt_m == 1) & (yp_m == 0)))
        return {
            "n_eval": int(len(yt_m)),
            "n_pos": int(tp + fn),
            "sensitivity": round(tp / max(tp + fn, 1), 4),
            "specificity": round(tn / max(tn + fp, 1), 4),
            "accuracy": round((tp + tn) / max(len(yt_m), 1), 4),
        }

    # Evaluate SB and ST strictly on non-AF records with valid detection
    eval_mask_c = det_ok_c & is_non_af
    sb_metrics = bin_metrics(is_sb, pred_sb, eval_mask_c)
    st_metrics = bin_metrics(is_st, pred_st, eval_mask_c)
    sa_metrics = bin_metrics(is_sa, pred_sa, eval_mask_c)

    chap_norm_mask = det_ok_c & is_norm
    chap_norm_stats = {
        "n_pure_norm": int(np.sum(chap_norm_mask)),
        "hr_median_bpm": round(float(np.nanmedian(hr_c[chap_norm_mask])), 1),
        "hr_iqr_bpm": [
            round(float(np.nanpercentile(hr_c[chap_norm_mask], 25)), 1),
            round(float(np.nanpercentile(hr_c[chap_norm_mask], 75)), 1),
        ],
        "pct_lt60_bpm": round(100.0 * float(np.mean(hr_c[chap_norm_mask] < 60.0)), 2),
        "pct_gt100_bpm": round(100.0 * float(np.mean(hr_c[chap_norm_mask] > 100.0)), 2),
        "pct_rr_range_gt160ms": round(100.0 * float(np.nanmean(rrr_c[chap_norm_mask] > 160.0)), 2),
    }

    # 2. Descriptive audit on PTB-XL Folds 1-9 pure NORM (dev pool only)
    ptb_csv = r"O:\ECG AI project\data\AfterPolish\ptbxl\ptbxl_cleaned_13class.csv"
    ptb_h5 = r"O:\ECG AI project\data\AfterPolish\_cache\ptbxl_0p05_150hz_mv.h5"
    df_p = pd.read_csv(ptb_csv, usecols=["record_id", "strat_fold", "label_NORM"])
    df_p["h5_index"] = np.arange(len(df_p), dtype=np.int64)
    p_dev_norm = df_p[(df_p["strat_fold"] != 10) & (df_p["label_NORM"] == 1)].reset_index(drop=True)
    print(f"Running descriptive HR/RR audit on PTB-XL Folds 1-9 pure NORM ({len(p_dev_norm):,} records)...", flush=True)
    hr_p, rrr_p, ld_p, _ = batch_measure_h5(ptb_h5, p_dev_norm["h5_index"].to_numpy(), n_workers=8)
    det_ok_p = ld_p >= 0
    ptb_norm_stats = {
        "n_pure_norm": int(len(p_dev_norm)),
        "detection_success_pct": round(100.0 * float(np.mean(det_ok_p)), 2),
        "hr_median_bpm": round(float(np.nanmedian(hr_p[det_ok_p])), 1),
        "hr_iqr_bpm": [
            round(float(np.nanpercentile(hr_p[det_ok_p], 25)), 1),
            round(float(np.nanpercentile(hr_p[det_ok_p], 75)), 1),
        ],
        "pct_lt60_bpm": round(100.0 * float(np.mean(hr_p[det_ok_p] < 60.0)), 2),
        "pct_gt100_bpm": round(100.0 * float(np.mean(hr_p[det_ok_p] > 100.0)), 2),
        "pct_rr_range_gt160ms": round(100.0 * float(np.nanmean(rrr_p[det_ok_p] > 160.0)), 2),
    }

    frozen_spec = {
        "module_name": "Deterministic_XQRS_VentricularRate_RR_Rule_Module_v1",
        "detector": "wfdb.processing.xqrs_detect (fs=500 Hz, primary Lead II with fallback [V5, V4, I, aVF, V6])",
        "locked_parameters": {
            "hr_brady_cutoff_bpm": HR_BRADY_CUTOFF,
            "hr_tachy_cutoff_bpm": HR_TACHY_CUTOFF,
            "rr_range_cutoff_ms": RR_RANGE_CUTOFF_MS,
            "rr_valid_bounds_s": [RR_MIN_VALID_S, RR_MAX_VALID_S],
            "decision_order": [
                "1. 13-class Protocol 2 frozen binary thresholds",
                "2. NORM mutual-exclusion rule (any abnormal == 1 -> NORM = 0)",
                "3. Primary HR rule on candidate NORM: HR < 60 or HR > 100 overrides NORM = 0; RR range > 160 ms is advisory only",
            ],
            "secondary_comparator": "HR_PLUS_RR_RANGE (also overrides NORM = 0 when RR range > 160 ms)",
        },
        "chapman_dev_validation": {
            "n_total": int(len(df_c)),
            "detection_success_pct": round(100.0 * float(np.mean(det_ok_c)), 3),
            "lead2_primary_pct": round(100.0 * float(np.mean(lead2_ok_c)), 3),
            "fallback_lead_pct": round(100.0 * float(np.mean(det_ok_c & (~lead2_ok_c))), 3),
            "detection_failure_n": int(np.sum(~det_ok_c)),
            "sinus_bradycardia_vs_snomed426177001": sb_metrics,
            "sinus_tachycardia_vs_snomed427084000": st_metrics,
            "sinus_arrhythmia_vs_snomed427393009": sa_metrics,
            "pure_norm_hr_distribution": chap_norm_stats,
        },
        "ptbxl_dev_pure_norm_audit": ptb_norm_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = os.path.join(out_dir, "frozen_hr_rr_rule_validation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(frozen_spec, f, indent=2)

    print("\n=== D2 Deterministic HR/RR Rule Module Validation Summary ===", flush=True)
    print(f"Chapman detection success: {frozen_spec['chapman_dev_validation']['detection_success_pct']:.2f}% (Lead II: {frozen_spec['chapman_dev_validation']['lead2_primary_pct']:.2f}%, fallback: {frozen_spec['chapman_dev_validation']['fallback_lead_pct']:.2f}%)")
    print(f"  SB (<60 bpm vs SNOMED): Sens={sb_metrics['sensitivity']:.4f}, Spec={sb_metrics['specificity']:.4f}, Acc={sb_metrics['accuracy']:.4f}")
    print(f"  ST (>100 bpm vs SNOMED): Sens={st_metrics['sensitivity']:.4f}, Spec={st_metrics['specificity']:.4f}, Acc={st_metrics['accuracy']:.4f}")
    print(f"  SA (RR>160ms vs SNOMED): Sens={sa_metrics['sensitivity']:.4f}, Spec={sa_metrics['specificity']:.4f}, Acc={sa_metrics['accuracy']:.4f}")
    print(f"  Chapman pure NORM: <60bpm={chap_norm_stats['pct_lt60_bpm']}%, >100bpm={chap_norm_stats['pct_gt100_bpm']}%, RR>160ms={chap_norm_stats['pct_rr_range_gt160ms']}%")
    print(f"  PTB-XL pure NORM:  <60bpm={ptb_norm_stats['pct_lt60_bpm']}%, >100bpm={ptb_norm_stats['pct_gt100_bpm']}%, RR>160ms={ptb_norm_stats['pct_rr_range_gt160ms']}%")
    print(f"Saved frozen D2 spec & validation to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    validate_on_dev_pool()
