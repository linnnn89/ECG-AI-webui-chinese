"""
Post-Unblinding Exploratory CaseBank Retrieval & Missed-Diagnosis Rescue Audit
(13-Class SE-ResNet1D Hybrid Framework -> Blinded SPH All-Comers Cohort).

Faithfully reproduces the V3 CaseBank pure-vector retrieval design:
  - 91-dim retrieval vector: [13 calibrated P2 probs, 13 threshold margins (p - thr_f1),
    65 waveform summary features (per-lead mean/std/min/max/mean_sq x 12 + global 5)]
  - Z-standardized using reference-set statistics; cosine similarity rescaled to [0, 1].
  - Strictly read-only on frozen Protocol 2 probabilities and cached 0.05-150 Hz mV HDF5s.
  - Zero SPH records indexed in CaseBank (reference pool = Dev 65,075 only).

Evaluates:
  1. Target 13-class False-Negative (FN) Rescue: when SE-ResNet1D (P2) misses a true
     abnormal class at frozen OOF F1 thresholds, how often does CaseBank Top-5 / Top-10
     retrieve at least one matching reference case vs prevalence-aware random expectation?
  2. Out-of-Scope (OOS) Term Retrieval (Expanded Experimental vs Restricted Control vs
     Prevalence-Aware Random vs 50x Equal-Size Subsampling + exact McNemar & paired bootstrap).
  3. Same-Target-13-Class Retrieval stability & Precision@10 trade-off.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

BASE = Path(os.environ.get("ECG_AI_ROOT", str(Path(__file__).resolve().parents[2])))
DEV_SPLITS_CSV = BASE / "data/AfterPolish/dev_65075_splits_frozen.csv"
DEV_CACHE_DIR = BASE / "data/AfterPolish/_cache"
SPH_H5 = BASE / "data/AfterPolish/_cache_sph/sph_0p05_150hz_mv.h5"
SPH_ALLCOMERS_CSV = BASE / "data/AfterPolish/sph/sph_all_comers_cohort.csv"
SE_DIR = BASE / "runs/se_resnet1d_5fold"
SPH_RUN_DIR = BASE / "runs/sph_external_validation"
OUT_DIR = BASE / "runs/casebank_retrieval"

CLASSES_13 = [
    "NORM", "MI", "STTC", "LVH", "LBBB", "RBBB",
    "1AVB", "2AVB", "3AVB", "WPW", "AFIB_AFL", "PVC", "PAC",
]
ABNORMAL_12 = CLASSES_13[1:]

# Cross-center harmonized auditable OOS clinical terminology dictionary
OOS_TERMS = [
    "SINUS_BRADY",
    "SINUS_TACHY",
    "SINUS_ARRHYTHMIA",
    "FASCICULAR_BLOCK",
    "AXIS_DEVIATION",
    "LOW_VOLTAGE",
    "QT_PROLONGATION",
    "EARLY_REPOL",
    "JUNCTIONAL_RHYTHM",
    "ATRIAL_ENLARGEMENT",
    "IVCD",
]
OOS_TERM_TO_IDX = {t: i for i, t in enumerate(OOS_TERMS)}

CODE_TO_OOS_TERM = {
    # PTB-XL SCP codes
    "SBRAD": "SINUS_BRADY",
    "STACH": "SINUS_TACHY",
    "SARRH": "SINUS_ARRHYTHMIA",
    "LAFB": "FASCICULAR_BLOCK",
    "LPFB": "FASCICULAR_BLOCK",
    "LNGQT": "QT_PROLONGATION",
    "LAO/LAE": "ATRIAL_ENLARGEMENT",
    "RAO/RAE": "ATRIAL_ENLARGEMENT",
    "IVCD": "IVCD",
    # Chapman-Ningbo / CPSC Extra SNOMED codes
    "426177001": "SINUS_BRADY",
    "427084000": "SINUS_TACHY",
    "427393009": "SINUS_ARRHYTHMIA",
    "445118002": "FASCICULAR_BLOCK",
    "445211001": "FASCICULAR_BLOCK",
    "39732003": "AXIS_DEVIATION",
    "47665007": "AXIS_DEVIATION",
    "251146004": "LOW_VOLTAGE",
    "111975006": "QT_PROLONGATION",
    "428417006": "EARLY_REPOL",
    "29320008": "JUNCTIONAL_RHYTHM",
    "426995002": "JUNCTIONAL_RHYTHM",
    "446813000": "ATRIAL_ENLARGEMENT",
    "67741000119109": "ATRIAL_ENLARGEMENT",
    "698252002": "IVCD",
    # SPH AHA codes
    "22": "SINUS_BRADY",
    "21": "SINUS_TACHY",
    "23": "SINUS_ARRHYTHMIA",
    "101": "FASCICULAR_BLOCK",
    "102": "FASCICULAR_BLOCK",
    "120": "AXIS_DEVIATION",
    "121": "AXIS_DEVIATION",
    "125": "LOW_VOLTAGE",
    "148": "QT_PROLONGATION",
    "155": "EARLY_REPOL",
    "36": "JUNCTIONAL_RHYTHM",
    "37": "JUNCTIONAL_RHYTHM",
    "140": "ATRIAL_ENLARGEMENT",
    "141": "ATRIAL_ENLARGEMENT",
    "108": "IVCD",
}

COHORT_H5_MAP = {
    "PTB-XL": DEV_CACHE_DIR / "ptbxl_0p05_150hz_mv.h5",
    "Chapman-Ningbo": DEV_CACHE_DIR / "chapman_0p05_150hz_mv.h5",
    "CPSC 2018 Extra": DEV_CACHE_DIR / "cpsc_2018_extra_0p05_150hz_mv.h5",
    "CPSC 2018": DEV_CACHE_DIR / "cpsc_2018_0p05_150hz_mv.h5",
    "ZZU-ZUA 2026": DEV_CACHE_DIR / "zzu_critical_2026_0p05_150hz_mv.h5",
}


def parse_oos_matrix(series: pd.Series) -> np.ndarray:
    mat = np.zeros((len(series), len(OOS_TERMS)), dtype=np.uint8)
    for row_i, val in enumerate(series):
        if pd.isna(val):
            continue
        for tok in str(val).replace("|", ";").replace(",", ";").split(";"):
            t = tok.strip()
            mapped = CODE_TO_OOS_TERM.get(t)
            if mapped is not None:
                mat[row_i, OOS_TERM_TO_IDX[mapped]] = 1
    return mat


def compute_65_waveform_features(sig_12x5000: np.ndarray) -> np.ndarray:
    """65 basic waveform features matching V3: per-lead (mean, std, min, max, mean_sq) x 12 + global 5."""
    x = sig_12x5000.astype(np.float64, copy=False)
    m = x.mean(axis=1)
    s = x.std(axis=1)
    mn = x.min(axis=1)
    mx = x.max(axis=1)
    msq = (x * x).mean(axis=1)
    g = np.array([x.mean(), x.std(), x.min(), x.max(), (x * x).mean()], dtype=np.float64)
    return np.concatenate([m, s, mn, mx, msq, g], axis=0).astype(np.float32)


def extract_dev_waveform_features(dev_df: pd.DataFrame) -> np.ndarray:
    feats = np.zeros((len(dev_df), 65), dtype=np.float32)
    for cohort_name, h5_path in COHORT_H5_MAP.items():
        idx_rows = np.where(dev_df["cohort"].values == cohort_name)[0]
        if len(idx_rows) == 0:
            continue
        h5_indices = dev_df["h5_index"].values[idx_rows]
        with h5py.File(h5_path, "r") as f:
            offsets = f["offsets"][:]
            c_starts = f["center10s_starts"][:]
            signals = f["signals"]
            for row_pos, hi in zip(idx_rows, h5_indices):
                st = int(c_starts[hi])
                seg = signals[:, st : st + 5000]
                feats[row_pos] = compute_65_waveform_features(seg)
    return feats


def extract_sph_waveform_features(sph_tar_members: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (union_indices for sph_tar_members, 65-dim waveform features)."""
    with h5py.File(SPH_H5, "r") as f:
        h5_members = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in f["tar_members"][:]]
        member_to_idx = {m: i for i, m in enumerate(h5_members)}
        u_idx = np.array([member_to_idx[str(m)] for m in sph_tar_members], dtype=np.int64)
        offsets = f["offsets"][:]
        c_starts = f["center10s_starts"][:]
        signals = f["signals"]
        feats = np.zeros((len(u_idx), 65), dtype=np.float32)
        for i, hi in enumerate(u_idx):
            st = int(c_starts[hi])
            seg = signals[:, st : st + 5000]
            feats[i] = compute_65_waveform_features(seg)
    return u_idx, feats


def build_dev_oos_matrix(dev_df: pd.DataFrame) -> np.ndarray:
    """Map (cohort, record_id) -> oos_codes from individual cohort cleaned_13class CSVs."""
    rec_to_oos: Dict[Tuple[str, str], str] = {}
    cohort_csvs = [
        ("ptbxl", BASE / "data/AfterPolish/ptbxl/ptbxl_cleaned_13class.csv"),
        ("chapman", BASE / "data/AfterPolish/chapman/chapman_cleaned_13class.csv"),
        ("cpsc_2018_extra", BASE / "data/AfterPolish/cpsc_2018_extra/cpsc_2018_extra_cleaned_13class.csv"),
        ("cpsc_2018", BASE / "data/AfterPolish/cpsc_2018/cpsc_2018_cleaned_13class.csv"),
    ]
    for cname, p in cohort_csvs:
        sub = pd.read_csv(p, usecols=["record_id", "oos_codes"], low_memory=False)
        for rid, oos in zip(sub["record_id"], sub["oos_codes"]):
            if pd.notna(oos) and str(oos).strip():
                rec_to_oos[(cname, str(rid))] = str(oos)
    oos_series = pd.Series(
        [rec_to_oos.get((str(c), str(r)), np.nan) for c, r in zip(dev_df["cohort"], dev_df["record_id"])]
    )
    return parse_oos_matrix(oos_series)


def gpu_topk_cosine(
    ref_raw: np.ndarray,
    qry_raw: np.ndarray,
    k: int = 10,
    batch_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Z-standardize using reference-set mean/std, L2-normalize, compute exact Top-K
    cosine similarity rescaled to [0, 1] on GPU.
    """
    mu = ref_raw.mean(axis=0, keepdims=True)
    sd = ref_raw.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    ref_z = ((ref_raw - mu) / sd).astype(np.float32)
    qry_z = ((qry_raw - mu) / sd).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_t = torch.from_numpy(ref_z).to(device)
    ref_norm = torch.linalg.norm(ref_t, dim=1, keepdim=True).clamp(min=1e-8)
    ref_t = ref_t / ref_norm

    n_q = qry_z.shape[0]
    topk_idx = np.zeros((n_q, k), dtype=np.int32)
    topk_sim = np.zeros((n_q, k), dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n_q, batch_size):
            e = min(s + batch_size, n_q)
            q_t = torch.from_numpy(qry_z[s:e]).to(device)
            q_norm = torch.linalg.norm(q_t, dim=1, keepdim=True).clamp(min=1e-8)
            q_t = q_t / q_norm
            sims = torch.matmul(q_t, ref_t.T)  # (B, N_ref)
            vals, inds = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
            topk_sim[s:e] = ((vals.cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
            topk_idx[s:e] = inds.cpu().numpy().astype(np.int32)

    return topk_idx, topk_sim


def prevalence_aware_random_expectations(
    ref_bin_mat: np.ndarray,
    qry_bin_mat: np.ndarray,
    k_list: Tuple[int, ...] = (5, 10),
) -> Dict[str, float]:
    """
    Exact prevalence-aware random retrieval expectation (without replacement) for:
      - any-match hit rate in Top-k
      - mean matching precision@10
    """
    n_ref = ref_bin_mat.shape[0]
    # For each query i, count how many reference items share >=1 active bit
    # Compute via bit-overlap: overlap = (qry @ ref.T) > 0 in chunks
    m_counts = np.zeros(qry_bin_mat.shape[0], dtype=np.int64)
    ref_f = ref_bin_mat.astype(np.float32)
    qry_f = qry_bin_mat.astype(np.float32)
    for s in range(0, len(qry_f), 2048):
        e = min(s + 2048, len(qry_f))
        ov = qry_f[s:e] @ ref_f.T
        m_counts[s:e] = (ov > 0).sum(axis=1)

    out: Dict[str, float] = {}
    out["random_precision_at_10"] = float(np.mean(m_counts / n_ref))
    for k in k_list:
        # P(at least 1 hit in k draws without replacement) = 1 - prod_{j=0}^{k-1} (N - M - j)/(N - j)
        p_miss = np.ones(len(m_counts), dtype=np.float64)
        for j in range(k):
            p_miss *= np.maximum(n_ref - m_counts - j, 0) / (n_ref - j)
        out[f"random_top{k}_hit"] = float(np.mean(1.0 - p_miss))
    return out


def eval_overlap_metrics(
    topk_idx: np.ndarray,
    ref_bin_mat: np.ndarray,
    qry_bin_mat: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Return summary dict + per-query top10_hit (bool) and top10_prec (float)."""
    n_q, k = topk_idx.shape
    hits = np.zeros((n_q, k), dtype=np.uint8)
    for j in range(k):
        ref_j = ref_bin_mat[topk_idx[:, j]]
        hits[:, j] = ((ref_j & qry_bin_mat).sum(axis=1) > 0).astype(np.uint8)

    top1_hit = hits[:, 0]
    top5_hit = (hits[:, :5].sum(axis=1) > 0).astype(np.uint8)
    top10_hit = (hits[:, :10].sum(axis=1) > 0).astype(np.uint8)
    prec10 = hits[:, :10].mean(axis=1)
    return (
        {
            "n_queries": int(n_q),
            "top1_hit": float(top1_hit.mean()),
            "top5_hit": float(top5_hit.mean()),
            "top10_hit": float(top10_hit.mean()),
            "precision_at_10": float(prec10.mean()),
        },
        top10_hit,
        prec10,
    )


def exact_mcnemar_and_bootstrap(
    hit_exp: np.ndarray, hit_ctrl: np.ndarray, n_boot: int = 1000, seed: int = 2026
) -> Dict[str, float]:
    diff = hit_exp.astype(np.float64) - hit_ctrl.astype(np.float64)
    delta = float(diff.mean())
    b = int(((hit_exp == 1) & (hit_ctrl == 0)).sum())
    c = int(((hit_exp == 0) & (hit_ctrl == 1)).sum())
    p_mcnemar = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "delta": delta,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "discordant_exp_only": b,
        "discordant_ctrl_only": c,
        "exact_mcnemar_p": p_mcnemar,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading frozen Dev 65,075 & SPH All-Comers QC-pass metadata and probabilities...")
    dev_df = pd.read_csv(DEV_SPLITS_CSV, low_memory=False)
    dev_probs = np.load(SE_DIR / "oof_probs_p2_65075x13.npy").astype(np.float32)
    p2_audit = json.loads((SE_DIR / "frozen_protocol2_thresholds_and_audit.json").read_text(encoding="utf-8"))
    thr_f1 = np.array([p2_audit["thresholds_protocol2"][c]["thr_f1"] for c in CLASSES_13], dtype=np.float32)
    thr_spec95 = np.array([p2_audit["thresholds_protocol2"][c]["thr_spec95"] for c in CLASSES_13], dtype=np.float32)

    sph_all = pd.read_csv(SPH_ALLCOMERS_CSV, low_memory=False)
    sph_qc = sph_all[sph_all["qc_pass"] == 1].reset_index(drop=True)
    sph_union_probs = np.load(SPH_RUN_DIR / "sph_union_se_p2.npy").astype(np.float32)

    print("2. Extracting 65-dim waveform features from cached 0.05-150 Hz mV HDF5s...")
    dev_w = extract_dev_waveform_features(dev_df)
    sph_u_idx, sph_w = extract_sph_waveform_features(sph_qc["tar_member"].values)
    sph_probs = sph_union_probs[sph_u_idx]

    # Build 91-dim V3-style pure retrieval vectors: [13 probs, 13 margins, 65 waveform features]
    dev_vec = np.concatenate([dev_probs, dev_probs - thr_f1[None, :], dev_w], axis=1)
    sph_vec = np.concatenate([sph_probs, sph_probs - thr_f1[None, :], sph_w], axis=1)

    print("3. Harmonizing 13-class and auditable OOS term matrices...")
    dev_y13 = dev_df[[f"label_{c}" for c in CLASSES_13]].to_numpy(dtype=np.uint8)
    sph_y13 = sph_qc[[f"label_{c}" for c in CLASSES_13]].fillna(0).to_numpy(dtype=np.uint8)
    dev_oos = build_dev_oos_matrix(dev_df)
    sph_oos = parse_oos_matrix(sph_qc["oos_codes"])

    dev_has_oos = dev_oos.sum(axis=1) > 0
    ctrl_mask = ~dev_has_oos
    ctrl_indices = np.where(ctrl_mask)[0]
    n_exp = len(dev_df)
    n_ctrl = len(ctrl_indices)
    print(f"   Expanded Experimental CaseBank: N = {n_exp} (with auditable OOS terms: {int(dev_has_oos.sum())})")
    print(f"   13-Class-Restricted Control CaseBank: N = {n_ctrl} (pure 13-class without auditable OOS)")

    # Run exact GPU Top-10 retrieval for both arms
    print("4. Running exact Top-10 pure-vector cosine retrieval on GPU...")
    exp_idx, exp_sim = gpu_topk_cosine(dev_vec, sph_vec, k=10)
    ctrl_local_idx, ctrl_sim = gpu_topk_cosine(dev_vec[ctrl_indices], sph_vec, k=10)
    ctrl_idx = ctrl_indices[ctrl_local_idx]

    overall_similarity = {
        "n_all_comers_queries": int(len(sph_qc)),
        "experimental": {
            "top1_mean": float(exp_sim[:, 0].mean()),
            "top5_mean": float(exp_sim[:, :5].mean()),
            "top10_mean": float(exp_sim.mean()),
            "top1_ge_0p90_pct": float((exp_sim[:, 0] >= 0.90).mean() * 100.0),
        },
        "control": {
            "top1_mean": float(ctrl_sim[:, 0].mean()),
            "top5_mean": float(ctrl_sim[:, :5].mean()),
            "top10_mean": float(ctrl_sim.mean()),
            "top1_ge_0p90_pct": float((ctrl_sim[:, 0] >= 0.90).mean() * 100.0),
        },
    }

    # =========================================================================
    # ENDPOINT 1: Target 13-Class False-Negative (Missed-Diagnosis) Rescue Audit
    # =========================================================================
    print("5. Evaluating Target 13-Class False-Negative (Missed-Diagnosis) Rescue...")
    is_primary_13 = sph_qc["all_comers_stratum"].isin(["primary_13class_pure", "primary_13class_comorbid"]).values
    fn_rescue_report: Dict[str, Dict] = {}

    # Aggregate across all 12 abnormal classes (instance-level FN events at frozen F1 threshold)
    total_fn_instances = 0
    total_fn_top5_rescued = 0
    total_fn_top10_rescued = 0
    total_fn_prec10_sum = 0.0
    total_fn_rand_top10_sum = 0.0

    for c_i, cname in enumerate(CLASSES_13):
        if cname == "NORM":
            continue
        pos_q = is_primary_13 & (sph_y13[:, c_i] == 1)
        pred_pos_f1 = sph_probs[:, c_i] >= thr_f1[c_i]
        fn_mask = pos_q & (~pred_pos_f1)
        fn_rows = np.where(fn_mask)[0]
        n_pos = int(pos_q.sum())
        n_fn = int(len(fn_rows))
        ref_pos_count = int(dev_y13[:, c_i].sum())
        # Random Top-10 hit prob for single class c_i
        p_miss_10 = 1.0
        for j in range(10):
            p_miss_10 *= max(n_exp - ref_pos_count - j, 0) / (n_exp - j)
        rand_top10 = 1.0 - p_miss_10
        rand_prec10 = ref_pos_count / n_exp

        if n_fn > 0:
            nbr_has_c = dev_y13[exp_idx[fn_rows], c_i]  # (n_fn, 10)
            t5 = (nbr_has_c[:, :5].sum(axis=1) > 0)
            t10 = (nbr_has_c[:, :10].sum(axis=1) > 0)
            p10 = nbr_has_c[:, :10].mean(axis=1)

            total_fn_instances += n_fn
            total_fn_top5_rescued += int(t5.sum())
            total_fn_top10_rescued += int(t10.sum())
            total_fn_prec10_sum += float(p10.sum())
            total_fn_rand_top10_sum += rand_top10 * n_fn

            fn_rescue_report[cname] = {
                "n_pos_sph": n_pos,
                "n_missed_at_f1_thr": n_fn,
                "classifier_sens_at_f1_thr": round((n_pos - n_fn) / max(n_pos, 1), 4),
                "casebank_top5_rescue_rate": round(float(t5.mean()), 4),
                "casebank_top10_rescue_rate": round(float(t10.mean()), 4),
                "casebank_top10_precision": round(float(p10.mean()), 4),
                "random_top10_expectation": round(float(rand_top10), 4),
                "random_precision_expectation": round(float(rand_prec10), 4),
                "rescue_excess_over_random_pp": round(float((t10.mean() - rand_top10) * 100.0), 2),
                "combined_sens_if_top10_reviewed": round((n_pos - n_fn + int(t10.sum())) / max(n_pos, 1), 4),
            }
        else:
            fn_rescue_report[cname] = {
                "n_pos_sph": n_pos,
                "n_missed_at_f1_thr": 0,
                "classifier_sens_at_f1_thr": 1.0,
                "casebank_top5_rescue_rate": None,
                "casebank_top10_rescue_rate": None,
                "casebank_top10_precision": None,
                "random_top10_expectation": round(float(rand_top10), 4),
                "random_precision_expectation": round(float(rand_prec10), 4),
                "rescue_excess_over_random_pp": None,
                "combined_sens_if_top10_reviewed": 1.0,
            }

    # Special clinical subtype FN rescue: IRBBB (AHA 105) missed by RBBB classifier
    raw_diag = sph_qc["diagnosis_raw"].fillna("").astype(str)
    is_irbbb = is_primary_13 & (sph_y13[:, CLASSES_13.index("RBBB")] == 1) & raw_diag.str.contains(r"(?:^|;|,|\s)105(?:$|;|,|\s|\+)", regex=True) & (~raw_diag.str.contains(r"(?:^|;|,|\s)106(?:$|;|,|\s|\+)", regex=True))
    irbbb_fn = np.where(is_irbbb & (sph_probs[:, CLASSES_13.index("RBBB")] < thr_f1[CLASSES_13.index("RBBB")]))[0]
    irbbb_nbr = dev_y13[exp_idx[irbbb_fn], CLASSES_13.index("RBBB")]
    irbbb_rescue = {
        "n_irbbb_total": int(is_irbbb.sum()),
        "n_irbbb_missed_at_f1_thr": int(len(irbbb_fn)),
        "top5_rescue_rate": round(float((irbbb_nbr[:, :5].sum(axis=1) > 0).mean()), 4),
        "top10_rescue_rate": round(float((irbbb_nbr[:, :10].sum(axis=1) > 0).mean()), 4),
        "precision_at_10": round(float(irbbb_nbr[:, :10].mean()), 4),
        "random_top10_expectation": fn_rescue_report["RBBB"]["random_top10_expectation"],
    }

    fn_rescue_overall = {
        "total_abnormal_fn_instances_at_f1_thr": total_fn_instances,
        "top5_rescue_rate": round(total_fn_top5_rescued / max(total_fn_instances, 1), 4),
        "top10_rescue_rate": round(total_fn_top10_rescued / max(total_fn_instances, 1), 4),
        "mean_precision_at_10": round(total_fn_prec10_sum / max(total_fn_instances, 1), 4),
        "prevalence_weighted_random_top10": round(total_fn_rand_top10_sum / max(total_fn_instances, 1), 4),
        "rescue_excess_over_random_pp": round(
            (total_fn_top10_rescued / max(total_fn_instances, 1) - total_fn_rand_top10_sum / max(total_fn_instances, 1)) * 100.0, 2
        ),
        "irbbb_missed_rescue": irbbb_rescue,
        "per_class": fn_rescue_report,
    }

    # =========================================================================
    # ENDPOINT 2: Out-of-Scope (OOS) Term Retrieval (Expanded vs Control + Equal-Size)
    # =========================================================================
    print("6. Evaluating Out-of-Scope (OOS) Retrieval (Expanded vs Control + Equal-Size Subsampling)...")
    oos_only_mask = (~is_primary_13) & (sph_oos.sum(axis=1) > 0)
    oos_only_rows = np.where(oos_only_mask)[0]
    all_oos_rows = np.where(sph_oos.sum(axis=1) > 0)[0]

    exp_oos_only, exp_oos_hit10, exp_oos_p10 = eval_overlap_metrics(exp_idx[oos_only_rows], dev_oos, sph_oos[oos_only_rows])
    ctrl_oos_only, ctrl_oos_hit10, ctrl_oos_p10 = eval_overlap_metrics(ctrl_idx[oos_only_rows], dev_oos, sph_oos[oos_only_rows])
    rand_oos_exp = prevalence_aware_random_expectations(dev_oos, sph_oos[oos_only_rows])
    rand_oos_ctrl = prevalence_aware_random_expectations(dev_oos[ctrl_indices], sph_oos[oos_only_rows])
    paired_oos_only = exact_mcnemar_and_bootstrap(exp_oos_hit10, ctrl_oos_hit10)

    # All-auditable combined (13-class + OOS terms) across all QC-pass queries with >=1 term
    dev_comb = np.concatenate([dev_y13, dev_oos], axis=1)
    sph_comb = np.concatenate([sph_y13, sph_oos], axis=1)
    all_aud_rows = np.where(sph_comb.sum(axis=1) > 0)[0]
    exp_all_aud, exp_aud_hit10, _ = eval_overlap_metrics(exp_idx[all_aud_rows], dev_comb, sph_comb[all_aud_rows])
    ctrl_all_aud, ctrl_aud_hit10, _ = eval_overlap_metrics(ctrl_idx[all_aud_rows], dev_comb, sph_comb[all_aud_rows])
    paired_all_aud = exact_mcnemar_and_bootstrap(exp_aud_hit10, ctrl_aud_hit10)

    # =========================================================================
    # ENDPOINT 3: Same-Target-13-Class Retrieval Stability & Equal-Size Subsampling
    # =========================================================================
    print("7. Evaluating Same-Target-13-Class Retrieval & 50x Equal-Size Subsampling...")
    p13_rows = np.where(is_primary_13)[0]
    exp_t13, exp_t13_hit10, exp_t13_p10 = eval_overlap_metrics(exp_idx[p13_rows], dev_y13, sph_y13[p13_rows])
    ctrl_t13, ctrl_t13_hit10, ctrl_t13_p10 = eval_overlap_metrics(ctrl_idx[p13_rows], dev_y13, sph_y13[p13_rows])
    rand_t13_exp = prevalence_aware_random_expectations(dev_y13, sph_y13[p13_rows])
    rand_t13_ctrl = prevalence_aware_random_expectations(dev_y13[ctrl_indices], sph_y13[p13_rows])
    paired_t13 = exact_mcnemar_and_bootstrap(exp_t13_hit10, ctrl_t13_hit10)

    # Equal-size subsampling: 50 random subsamples of size n_ctrl from Expanded pool (65,075)
    # Use unified Expanded Z-normalization for fast, fair equal-size comparison
    rng = np.random.default_rng(2026)
    mu_e = dev_vec.mean(axis=0, keepdims=True)
    sd_e = np.where(dev_vec.std(axis=0, keepdims=True) < 1e-8, 1.0, dev_vec.std(axis=0, keepdims=True))
    ref_e_z = ((dev_vec - mu_e) / sd_e).astype(np.float32)
    qry_oos_z = ((sph_vec[oos_only_rows] - mu_e) / sd_e).astype(np.float32)
    qry_p13_z = ((sph_vec[p13_rows] - mu_e) / sd_e).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_e_t = torch.from_numpy(ref_e_z).to(device)
    ref_e_t = ref_e_t / torch.linalg.norm(ref_e_t, dim=1, keepdim=True).clamp(min=1e-8)
    qo_t = torch.from_numpy(qry_oos_z).to(device)
    qo_t = qo_t / torch.linalg.norm(qo_t, dim=1, keepdim=True).clamp(min=1e-8)

    eq_oos_hits, eq_oos_precs = [], []
    n_sub = 50
    with torch.no_grad():
        # Precompute full similarity matrix for OOS-only queries (3,200 x 65,075 -> ~800 MB float32, fits easily on 16GB GPU!)
        full_sim_oos = torch.matmul(qo_t, ref_e_t.T)
        for _ in range(n_sub):
            sub_idx_np = rng.choice(n_exp, size=n_ctrl, replace=False)
            sub_idx_t = torch.from_numpy(sub_idx_np).to(device)
            sub_sims = full_sim_oos[:, sub_idx_t]
            _, top_local = torch.topk(sub_sims, k=10, dim=1, largest=True, sorted=False)
            top_global = sub_idx_np[top_local.cpu().numpy()]
            m_dict, _, _ = eval_overlap_metrics(top_global, dev_oos, sph_oos[oos_only_rows])
            eq_oos_hits.append(m_dict["top10_hit"])
            eq_oos_precs.append(m_dict["precision_at_10"])
        del full_sim_oos
        torch.cuda.empty_cache()

    equal_size_summary = {
        "n_subsamples": n_sub,
        "subsample_size": int(n_ctrl),
        "oos_only_top10_hit_mean": round(float(np.mean(eq_oos_hits)), 4),
        "oos_only_top10_hit_min": round(float(np.min(eq_oos_hits)), 4),
        "oos_only_top10_hit_max": round(float(np.max(eq_oos_hits)), 4),
        "oos_only_precision10_mean": round(float(np.mean(eq_oos_precs)), 4),
        "oos_only_precision10_min": round(float(np.min(eq_oos_precs)), 4),
        "oos_only_precision10_max": round(float(np.max(eq_oos_precs)), 4),
    }

    report = {
        "analysis_status": "Post-unblinding exploratory case-based retrieval audit (frozen SE-ResNet1D P2 probabilities + 65-dim waveform features; zero SPH records indexed)",
        "reference_sets": {
            "expanded_experimental_n": int(n_exp),
            "expanded_with_auditable_oos_n": int(dev_has_oos.sum()),
            "control_pure_13class_n": int(n_ctrl),
            "vector_dim": 91,
        },
        "overall_similarity": overall_similarity,
        "endpoint1_target_13class_fn_rescue": fn_rescue_overall,
        "endpoint2_oos_retrieval": {
            "oos_only_queries_n": int(len(oos_only_rows)),
            "expanded": exp_oos_only,
            "control": ctrl_oos_only,
            "random_expanded": rand_oos_exp,
            "random_control": rand_oos_ctrl,
            "paired_exp_vs_ctrl": paired_oos_only,
            "equal_size_subsampling_50x": equal_size_summary,
            "all_auditable_queries": {
                "expanded": exp_all_aud,
                "control": ctrl_all_aud,
                "paired_exp_vs_ctrl": paired_all_aud,
            },
        },
        "endpoint3_same_target_13class_retrieval": {
            "expanded": exp_t13,
            "control": ctrl_t13,
            "random_expanded": rand_t13_exp,
            "random_control": rand_t13_ctrl,
            "paired_exp_vs_ctrl": paired_t13,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_json = OUT_DIR / "casebank_13class_sph_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json} (elapsed {report['elapsed_s']} s)")
    print(json.dumps(report, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
