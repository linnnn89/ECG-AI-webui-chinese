"""
Stage 2 Exploratory CaseBank Retrieval Audit (CaseBank v2: Route 1+2 Fusion)
(13-Class SE-ResNet1D Hybrid Framework -> Held-Out SPH All-Comers Cohort).

Multi-granularity hubness-corrected retrieval design (strictly derivation-fitted; zero SPH records indexed):
  1. Global deep representation: 5-fold SE-ResNet1D penultimate dual-pooling embeddings
     (5 x 1024-dim -> per-fold PCA-64 whitened & L2-normalized -> 320-dim).
  2. Dominant beat morphology: 100 Hz 12-lead R-peak-aligned median beat ([-250, +450] ms,
     840-dim -> PCA-128 whitened & L2-normalized -> 128-dim), fused with global embedding
     into a 448-dim L2-normalized coarse descriptor (weights 0.70 / 0.30).
  3. Hubness reduction (CSLS, k = 10): Cross-Domain Similarity Local Scaling using
     derivation-only reference neighborhood mean cosine r_T to retrieve Top-200 candidates.
  4. Adaptive local outlier-beat refinement: uncentered orthogonal SVD-128 beat subspace
     evaluates MaxSim between the query's most deviant beat and candidate outlier/median
     beats, weighted by query beat deviance w2 = min(0.35, 0.10 + 0.50 * outlier_dist).
  5. Symmetric per-row int8 storage identical to deployed WebUI (code/service/engine13.py).

Evaluates:
  1. Target 13-class False-Negative (FN) Recall at frozen derivation F1 thresholds.
  2. Out-of-Scope (OOS) 11-term Retrieval (Expanded n=65,075 vs 13-Class-Only Control n=49,999,
     50x Equal-Size Subsampling, Prevalence-Aware Random, exact McNemar & paired bootstrap).
  3. Same-Target-13-Class Retrieval stability & Precision@10.
  4. Single-query end-to-end CPU Stage 2 retrieval latency over 65,075 reference ECGs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

BASE = Path(os.environ.get("ECG_AI_ROOT", str(Path(__file__).resolve().parents[2])))
if str(BASE / "code") not in sys.path:
    sys.path.insert(0, str(BASE / "code"))

from ecg13.casebank_v2 import (
    COARSE_TOPK,
    CSLS_K,
    OUTLIER_MED_DISCOUNT,
    W2_BASE,
    W2_MAX,
    W2_SLOPE,
    extract_beat_morphology_batch,
    fit_casebank_index_from_raw,
    search_route12_batch_gpu,
    search_route12_single_cpu,
    transform_queries_batch,
    transform_query_from_index,
)
from ecg13.models import SEResNet1D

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

# Cross-center harmonized auditable OOS clinical terminology dictionary (11 terms)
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

# Exact cohort keys matching dev_65075_splits_frozen.csv
COHORT_H5_MAP = {
    "ptbxl": DEV_CACHE_DIR / "ptbxl_0p05_150hz_mv.h5",
    "chapman": DEV_CACHE_DIR / "chapman_0p05_150hz_mv.h5",
    "cpsc_2018_extra": DEV_CACHE_DIR / "cpsc_2018_extra_0p05_150hz_mv.h5",
    "cpsc_2018": DEV_CACHE_DIR / "cpsc_2018_0p05_150hz_mv.h5",
    "zzu_critical_2026": DEV_CACHE_DIR / "zzu_critical_2026_0p05_150hz_mv.h5",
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


def load_5fold_seresnet(device: torch.device):
    models = []
    for fold in range(5):
        ckpt = torch.load(SE_DIR / f"fold_{fold}_best.pt", map_location="cpu", weights_only=False)
        m = SEResNet1D(in_channels=12, num_classes=13)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        m.load_state_dict(sd, strict=True)
        m.eval().to(device)
        models.append(m)
    return models


@torch.no_grad()
def extract_h5_penultimate_and_beats(
    h5_path: Path,
    h5_indices: np.ndarray,
    models,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (5, N, 1024) float16 penultimate features + (N, 840) float16 median/outlier beats + (N,) dist."""
    n = len(h5_indices)
    feats_5f = np.zeros((5, n, 1024), dtype=np.float16)
    med_all = np.zeros((n, 840), dtype=np.float16)
    out_all = np.zeros((n, 840), dtype=np.float16)
    dist_all = np.zeros(n, dtype=np.float32)

    with h5py.File(h5_path, "r") as hf:
        starts = hf["center10s_starts"][:]
        sigs = hf["signals"]
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            b_idx = h5_indices[s:e]
            bx = np.empty((e - s, 12, 5000), dtype=np.float32)
            for j, ii in enumerate(b_idx):
                st = int(starts[int(ii)])
                bx[j] = sigs[:, st : st + 5000]
            tx = torch.from_numpy(bx).to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for fi, m in enumerate(models):
                        f = m.forward_features(tx)
                        feats_5f[fi, s:e] = f.float().cpu().numpy().astype(np.float16)
            else:
                for fi, m in enumerate(models):
                    f = m.forward_features(tx)
                    feats_5f[fi, s:e] = f.float().cpu().numpy().astype(np.float16)
            med_b, out_b, dist_b = extract_beat_morphology_batch(bx)
            med_all[s:e] = med_b.astype(np.float16)
            out_all[s:e] = out_b.astype(np.float16)
            dist_all[s:e] = dist_b
    return feats_5f, med_all, out_all, dist_all


def extract_dev_all_raw_features(
    dev_df: pd.DataFrame,
    models,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw penultimate + beat features for all 65,075 Dev records with 100% coverage assertion."""
    n_dev = len(dev_df)
    feats_5f = np.zeros((5, n_dev, 1024), dtype=np.float16)
    med_all = np.zeros((n_dev, 840), dtype=np.float16)
    out_all = np.zeros((n_dev, 840), dtype=np.float16)
    dist_all = np.zeros(n_dev, dtype=np.float32)
    covered = 0

    for cohort_name, h5_path in COHORT_H5_MAP.items():
        pos = np.where(dev_df["cohort"].values == cohort_name)[0]
        if len(pos) == 0:
            continue
        t1 = time.time()
        h5_idx = dev_df["h5_index"].values[pos]
        f5, med, out, dist = extract_h5_penultimate_and_beats(h5_path, h5_idx, models, device, batch_size=batch_size)
        feats_5f[:, pos, :] = f5
        med_all[pos] = med
        out_all[pos] = out
        dist_all[pos] = dist
        covered += len(pos)
        print(f"   Dev {cohort_name}: {len(pos)} records extracted in {time.time() - t1:.1f} s", flush=True)

    if covered != n_dev:
        raise RuntimeError(f"Dev cohort coverage mismatch: covered={covered} != expected={n_dev}")
    return feats_5f, med_all, out_all, dist_all


def prevalence_aware_random_expectations(
    ref_bin_mat: np.ndarray,
    qry_bin_mat: np.ndarray,
    k_list: Tuple[int, ...] = (5, 10),
) -> Dict[str, float]:
    n_ref = ref_bin_mat.shape[0]
    m_counts = np.zeros(qry_bin_mat.shape[0], dtype=np.int64)
    ref_f = ref_bin_mat.astype(np.float32)
    qry_f = qry_bin_mat.astype(np.float32)
    for s in range(0, len(qry_f), 2048):
        e = min(s + 2048, len(qry_f))
        ov = qry_f[s:e] @ ref_f.T
        m_counts[s:e] = (ov > 0).sum(axis=1)

    out: Dict[str, float] = {"random_precision_at_10": float(np.mean(m_counts / n_ref))}
    for k in k_list:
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


def save_webui_index_npz(
    out_npz: Path,
    dev_df: pd.DataFrame,
    dev_y13: np.ndarray,
    dev_oos: np.ndarray,
    exp_pack: dict,
) -> None:
    """Save compact CaseBank v2 int8 index strictly from Dev 65,075 for WebUI deployment."""
    labels_str = ["|".join([CLASSES_13[i] for i, v in enumerate(row) if v == 1]) for row in dev_y13]
    oos_str = ["|".join([OOS_TERMS[i] for i, v in enumerate(row) if v == 1]) for row in dev_oos]
    np.savez_compressed(
        out_npz,
        schema_version=np.array("casebank_v2_route12"),
        pen_mu=exp_pack["pen_mu"],
        pen_w=exp_pack["pen_w"],
        med_mu=exp_pack["med_mu"],
        med_w=exp_pack["med_w"],
        beat_u128=exp_pack["beat_u128"],
        ref_r1_q=exp_pack["ref_r1_q"],
        ref_r1_s=exp_pack["ref_r1_s"],
        ref_r_t=exp_pack["ref_r_t"],
        ref_med128_q=exp_pack["ref_med128_q"],
        ref_med128_s=exp_pack["ref_med128_s"],
        ref_out128_q=exp_pack["ref_out128_q"],
        ref_out128_s=exp_pack["ref_out128_s"],
        y13=dev_y13,
        oos_mat=dev_oos,
        record_ids=dev_df["record_id"].astype(str).to_numpy(),
        cohorts=dev_df["cohort"].astype(str).to_numpy(),
        h5_indices=dev_df["h5_index"].to_numpy(dtype=np.int32),
        ages=dev_df["age_years"].fillna(-1).to_numpy(dtype=np.float32),
        genders=dev_df["gender"].fillna("U").astype(str).to_numpy(),
        labels_str=np.array(labels_str, dtype=object),
        oos_str=np.array(oos_str, dtype=object),
        classes=np.array(CLASSES_13, dtype=object),
        oos_terms=np.array(OOS_TERMS, dtype=object),
    )
    print(f"Saved WebUI CaseBank v2 index: {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--also-save-webui-index", action="store_true", help="Also write runs/casebank_retrieval/casebank_13class_index.npz")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Loading frozen Dev 65,075 & SPH All-Comers QC-pass metadata and probabilities...", flush=True)
    dev_df = pd.read_csv(DEV_SPLITS_CSV, low_memory=False)
    p2_audit = json.loads((SE_DIR / "frozen_protocol2_thresholds_and_audit.json").read_text(encoding="utf-8"))
    thr_f1 = np.array([p2_audit["thresholds_protocol2"][c]["thr_f1"] for c in CLASSES_13], dtype=np.float32)

    sph_all = pd.read_csv(SPH_ALLCOMERS_CSV, low_memory=False)
    sph_qc = sph_all[sph_all["qc_pass"] == 1].reset_index(drop=True)
    sph_union_probs = np.load(SPH_RUN_DIR / "sph_union_se_p2.npy").astype(np.float32)
    with h5py.File(SPH_H5, "r") as hf:
        u_members = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in hf["tar_members"][:]]
    m2u = {m: i for i, m in enumerate(u_members)}
    sph_u_idx = np.array([m2u[str(m)] for m in sph_qc["tar_member"].values], dtype=np.int64)
    sph_probs = sph_union_probs[sph_u_idx]

    print("2. Loading 5-fold SE-ResNet1D and extracting penultimate + 100 Hz beat morphology features...", flush=True)
    models = load_5fold_seresnet(device)
    dev_f5, dev_med, dev_out, dev_dist = extract_dev_all_raw_features(dev_df, models, device, batch_size=256)
    t1 = time.time()
    sph_f5, sph_med, sph_out, sph_dist = extract_h5_penultimate_and_beats(SPH_H5, sph_u_idx, models, device, batch_size=256)
    print(f"   SPH: {len(sph_u_idx)} records extracted in {time.time() - t1:.1f} s", flush=True)

    print("3. Harmonizing 13-class and 11-term auditable OOS matrices...", flush=True)
    dev_y13 = dev_df[[f"label_{c}" for c in CLASSES_13]].to_numpy(dtype=np.uint8)
    sph_y13 = sph_qc[[f"label_{c}" for c in CLASSES_13]].fillna(0).to_numpy(dtype=np.uint8)
    dev_oos = build_dev_oos_matrix(dev_df)
    sph_oos = parse_oos_matrix(sph_qc["oos_codes"])

    dev_has_oos = dev_oos.sum(axis=1) > 0
    ctrl_indices = np.where(~dev_has_oos)[0]
    n_exp = len(dev_df)
    n_ctrl = len(ctrl_indices)
    print(f"   Expanded CaseBank: N = {n_exp} (with auditable OOS: {int(dev_has_oos.sum())})", flush=True)
    print(f"   13-Class-Only Control CaseBank: N = {n_ctrl}", flush=True)

    print("4. Fitting Expanded (n=65,075) & Control (n=49,999) CaseBank v2 indices strictly on derivation pools...", flush=True)
    exp_pack = fit_casebank_index_from_raw(dev_f5, dev_med, dev_out, pca_reg=1e-3, csls_k=CSLS_K)
    ctrl_pack = fit_casebank_index_from_raw(
        dev_f5[:, ctrl_indices, :], dev_med[ctrl_indices], dev_out[ctrl_indices], pca_reg=1e-3, csls_k=CSLS_K
    )

    if args.also_save_webui_index:
        save_webui_index_npz(OUT_DIR / "casebank_13class_index.npz", dev_df, dev_y13, dev_oos, exp_pack)

    print("5. Running exact Route 1+2 Fusion retrieval (CSLS Top-200 + adaptive outlier-beat MaxSim)...", flush=True)
    sph_exp_r1, sph_exp_out128 = transform_queries_batch(sph_f5, sph_med, sph_out, exp_pack)
    exp_idx, exp_sim = search_route12_batch_gpu(
        exp_pack["ref_r1_dq"], exp_pack["ref_r_t"], exp_pack["ref_med128_dq"], exp_pack["ref_out128_dq"],
        sph_exp_r1, sph_exp_out128, sph_dist, top_k=10, coarse_k=COARSE_TOPK,
    )

    sph_ctrl_r1, sph_ctrl_out128 = transform_queries_batch(sph_f5, sph_med, sph_out, ctrl_pack)
    ctrl_local_idx, ctrl_sim = search_route12_batch_gpu(
        ctrl_pack["ref_r1_dq"], ctrl_pack["ref_r_t"], ctrl_pack["ref_med128_dq"], ctrl_pack["ref_out128_dq"],
        sph_ctrl_r1, sph_ctrl_out128, sph_dist, top_k=10, coarse_k=COARSE_TOPK,
    )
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
    # ENDPOINT 1: Target 13-Class False-Negative (Missed-Diagnosis) Recall Audit
    # =========================================================================
    print("6. Evaluating Stage 1 False-Negative (Missed-Diagnosis) Recall...", flush=True)
    is_primary_13 = sph_qc["all_comers_stratum"].isin(["primary_13class_pure", "primary_13class_comorbid"]).values
    fn_rescue_report: Dict[str, Dict] = {}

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
        p_miss_10 = 1.0
        for j in range(10):
            p_miss_10 *= max(n_exp - ref_pos_count - j, 0) / (n_exp - j)
        rand_top10 = 1.0 - p_miss_10
        rand_prec10 = ref_pos_count / n_exp

        if n_fn > 0:
            nbr_has_c = dev_y13[exp_idx[fn_rows], c_i]
            t5 = nbr_has_c[:, :5].sum(axis=1) > 0
            t10 = nbr_has_c[:, :10].sum(axis=1) > 0
            p10 = nbr_has_c[:, :10].mean(axis=1)

            total_fn_instances += n_fn
            total_fn_top5_rescued += int(t5.sum())
            total_fn_top10_rescued += int(t10.sum())
            total_fn_prec10_sum += float(p10.sum())
            total_fn_rand_top10_sum += rand_top10 * n_fn

            fn_rescue_report[cname] = {
                "n_pos_sph": n_pos,
                "n_missed_at_f1_thr": n_fn,
                "n_recalled_top10": int(t10.sum()),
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
                "n_recalled_top10": 0,
                "classifier_sens_at_f1_thr": 1.0,
                "casebank_top5_rescue_rate": None,
                "casebank_top10_rescue_rate": None,
                "casebank_top10_precision": None,
                "random_top10_expectation": round(float(rand_top10), 4),
                "random_precision_expectation": round(float(rand_prec10), 4),
                "rescue_excess_over_random_pp": None,
                "combined_sens_if_top10_reviewed": 1.0,
            }

    fn_rescue_overall = {
        "total_abnormal_fn_instances_at_f1_thr": total_fn_instances,
        "total_recalled_top10": total_fn_top10_rescued,
        "top5_rescue_rate": round(total_fn_top5_rescued / max(total_fn_instances, 1), 4),
        "top10_rescue_rate": round(total_fn_top10_rescued / max(total_fn_instances, 1), 4),
        "mean_precision_at_10": round(total_fn_prec10_sum / max(total_fn_instances, 1), 4),
        "prevalence_weighted_random_top10": round(total_fn_rand_top10_sum / max(total_fn_instances, 1), 4),
        "rescue_excess_over_random_pp": round(
            (total_fn_top10_rescued / max(total_fn_instances, 1) - total_fn_rand_top10_sum / max(total_fn_instances, 1)) * 100.0, 2
        ),
        "per_class": fn_rescue_report,
    }

    # =========================================================================
    # ENDPOINT 2: Out-of-Scope (OOS) Term Retrieval & 50x Equal-Size Subsampling
    # =========================================================================
    print("7. Evaluating Out-of-Scope (OOS) 11-Term Retrieval & 50x Equal-Size Subsampling...", flush=True)
    oos_only_mask = (~is_primary_13) & (sph_oos.sum(axis=1) > 0)
    oos_only_rows = np.where(oos_only_mask)[0]

    exp_oos_only, exp_oos_hit10, _ = eval_overlap_metrics(exp_idx[oos_only_rows], dev_oos, sph_oos[oos_only_rows])
    ctrl_oos_only, ctrl_oos_hit10, _ = eval_overlap_metrics(ctrl_idx[oos_only_rows], dev_oos, sph_oos[oos_only_rows])
    rand_oos_exp = prevalence_aware_random_expectations(dev_oos, sph_oos[oos_only_rows])
    rand_oos_ctrl = prevalence_aware_random_expectations(dev_oos[ctrl_indices], sph_oos[oos_only_rows])
    paired_oos_only = exact_mcnemar_and_bootstrap(exp_oos_hit10, ctrl_oos_hit10)

    # Per-OOS-term breakdown on pure OOS queries
    per_oos_term = {}
    for ti, tname in enumerate(OOS_TERMS):
        t_rows = oos_only_rows[sph_oos[oos_only_rows, ti] == 1]
        if len(t_rows) == 0:
            continue
        nbr_has_t = dev_oos[exp_idx[t_rows], ti]
        per_oos_term[tname] = {
            "n_queries": int(len(t_rows)),
            "top5_hit": round(float((nbr_has_t[:, :5].sum(axis=1) > 0).mean()), 4),
            "top10_hit": round(float((nbr_has_t[:, :10].sum(axis=1) > 0).mean()), 4),
            "precision_at_10": round(float(nbr_has_t[:, :10].mean()), 4),
        }

    dev_comb = np.concatenate([dev_y13, dev_oos], axis=1)
    sph_comb = np.concatenate([sph_y13, sph_oos], axis=1)
    all_aud_rows = np.where(sph_comb.sum(axis=1) > 0)[0]
    exp_all_aud, exp_aud_hit10, _ = eval_overlap_metrics(exp_idx[all_aud_rows], dev_comb, sph_comb[all_aud_rows])
    ctrl_all_aud, ctrl_aud_hit10, _ = eval_overlap_metrics(ctrl_idx[all_aud_rows], dev_comb, sph_comb[all_aud_rows])
    paired_all_aud = exact_mcnemar_and_bootstrap(exp_aud_hit10, ctrl_aud_hit10)

    # =========================================================================
    # ENDPOINT 3: Same-Target-13-Class Retrieval Stability
    # =========================================================================
    print("8. Evaluating Same-Target-13-Class Retrieval & 50x Equal-Size Route 1+2 Subsampling...", flush=True)
    p13_rows = np.where(is_primary_13)[0]
    exp_t13, exp_t13_hit10, _ = eval_overlap_metrics(exp_idx[p13_rows], dev_y13, sph_y13[p13_rows])
    ctrl_t13, ctrl_t13_hit10, _ = eval_overlap_metrics(ctrl_idx[p13_rows], dev_y13, sph_y13[p13_rows])
    rand_t13_exp = prevalence_aware_random_expectations(dev_y13, sph_y13[p13_rows])
    rand_t13_ctrl = prevalence_aware_random_expectations(dev_y13[ctrl_indices], sph_y13[p13_rows])
    paired_t13 = exact_mcnemar_and_bootstrap(exp_t13_hit10, ctrl_t13_hit10)

    # 50x Equal-Size Subsampling (N = n_ctrl drawn without replacement from Expanded 65,075)
    # Runs exact Route 1+2 Fusion (CSLS Top-200 + adaptive outlier-beat MaxSim) on GPU!
    rng = np.random.default_rng(2026)
    ref_r1_t = torch.from_numpy(exp_pack["ref_r1_dq"]).to(device)
    ref_rt_t = torch.from_numpy(exp_pack["ref_r_t"]).to(device)
    ref_med_t = torch.from_numpy(exp_pack["ref_med128_dq"]).to(device)
    ref_out_t = torch.from_numpy(exp_pack["ref_out128_dq"]).to(device)

    qo_r1_t = torch.from_numpy(sph_exp_r1[oos_only_rows]).to(device)
    qo_out_t = torch.from_numpy(sph_exp_out128[oos_only_rows]).to(device)
    qo_w2_t = torch.from_numpy(
        np.minimum(W2_MAX, W2_BASE + W2_SLOPE * sph_dist[oos_only_rows]).astype(np.float32)
    ).to(device)[:, None]  # (Nq, 1)

    eq_oos_hits, eq_oos_precs = [], []
    n_sub = 50
    with torch.no_grad():
        full_csls_oos = 2.0 * (qo_r1_t @ ref_r1_t.T) - ref_rt_t[None, :]  # (3257, 65075)
        for _ in range(n_sub):
            sub_idx_np = rng.choice(n_exp, size=n_ctrl, replace=False)
            sub_idx_t = torch.from_numpy(sub_idx_np).to(device)
            sub_csls = full_csls_oos[:, sub_idx_t]
            s1_vals, cand_local = torch.topk(sub_csls, k=COARSE_TOPK, dim=1, largest=True, sorted=False)
            cand_global = sub_idx_t[cand_local]  # (Nq, 200)

            s1_min = s1_vals.min(dim=1, keepdim=True).values
            s1_max = s1_vals.max(dim=1, keepdim=True).values
            s1_n = (s1_vals - s1_min) / (s1_max - s1_min + 1e-8)

            g_out = ref_out_t[cand_global]  # (Nq, 200, 128)
            g_med = ref_med_t[cand_global]
            sim_oo = torch.einsum("nkd,nd->nk", g_out, qo_out_t)
            sim_om = torch.einsum("nkd,nd->nk", g_med, qo_out_t)
            s2 = torch.maximum(sim_oo, OUTLIER_MED_DISCOUNT * sim_om)
            s2_min = s2.min(dim=1, keepdim=True).values
            s2_max = s2.max(dim=1, keepdim=True).values
            s2_n = (s2 - s2_min) / (s2_max - s2_min + 1e-8)

            sf = (1.0 - qo_w2_t) * s1_n + qo_w2_t * s2_n
            _, top10_pos = torch.topk(sf, k=10, dim=1, largest=True, sorted=False)
            top10_global = torch.gather(cand_global, 1, top10_pos).cpu().numpy()
            m_dict, _, _ = eval_overlap_metrics(top10_global, dev_oos, sph_oos[oos_only_rows])
            eq_oos_hits.append(m_dict["top10_hit"])
            eq_oos_precs.append(m_dict["precision_at_10"])
        del full_csls_oos
        if device.type == "cuda":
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

    # =========================================================================
    # ENDPOINT 4: Single-Query End-to-End CPU Stage 2 Latency (100 SPH ECGs)
    # =========================================================================
    print("9. Benchmarking single-query end-to-end CPU Stage 2 retrieval latency (100 SPH ECGs)...", flush=True)
    lat_ms = []
    with h5py.File(SPH_H5, "r") as hf:
        starts = hf["center10s_starts"][:]
        sigs = hf["signals"]
        bench_pos = np.linspace(0, len(sph_u_idx) - 1, 100, dtype=int)
        # Warmup 3 queries
        for bi in bench_pos[:3]:
            st = int(starts[int(sph_u_idx[bi])])
            seg = sigs[:, st : st + 5000].astype(np.float32)
            q_r1, q_o128, q_d = transform_query_from_index(
                sph_f5[:, bi, :], seg, exp_pack["pen_mu"], exp_pack["pen_w"],
                exp_pack["med_mu"], exp_pack["med_w"], exp_pack["beat_u128"],
            )
            _ = search_route12_single_cpu(
                exp_pack["ref_r1_dq"], exp_pack["ref_r_t"], exp_pack["ref_med128_dq"],
                exp_pack["ref_out128_dq"], q_r1, q_o128, q_d, top_k=10,
            )
        for bi in bench_pos:
            st = int(starts[int(sph_u_idx[bi])])
            seg = sigs[:, st : st + 5000].astype(np.float32)
            f5_i = sph_f5[:, bi, :].astype(np.float32)
            t_q = time.perf_counter()
            q_r1, q_o128, q_d = transform_query_from_index(
                f5_i, seg, exp_pack["pen_mu"], exp_pack["pen_w"],
                exp_pack["med_mu"], exp_pack["med_w"], exp_pack["beat_u128"],
            )
            _ = search_route12_single_cpu(
                exp_pack["ref_r1_dq"], exp_pack["ref_r_t"], exp_pack["ref_med128_dq"],
                exp_pack["ref_out128_dq"], q_r1, q_o128, q_d, top_k=10,
            )
            lat_ms.append((time.perf_counter() - t_q) * 1000.0)

    cpu_latency = {
        "n_queries": len(lat_ms),
        "median_ms": round(float(np.median(lat_ms)), 2),
        "iqr25_ms": round(float(np.percentile(lat_ms, 25)), 2),
        "iqr75_ms": round(float(np.percentile(lat_ms, 75)), 2),
        "mean_ms": round(float(np.mean(lat_ms)), 2),
    }

    report = {
        "analysis_status": (
            "Exploratory Stage 2 CaseBank v2 (Route 1+2 Fusion) retrieval audit: "
            "5-fold SE-ResNet1D penultimate PCA-64 whitened embeddings (320-dim) + "
            "100 Hz 12-lead median-beat PCA-128 whitened morphology (128-dim) + "
            "CSLS (k=10) coarse retrieval (Top-200) + adaptive orthogonal SVD-128 "
            "outlier-beat MaxSim refinement; all projections/statistics strictly fitted "
            "on derivation set (zero SPH records indexed)."
        ),
        "retrieval_method": "CaseBank_v2_Route12_Fusion_int8_SVD128",
        "reference_sets": {
            "expanded_experimental_n": int(n_exp),
            "expanded_with_auditable_oos_n": int(dev_has_oos.sum()),
            "control_pure_13class_n": int(n_ctrl),
            "coarse_vector_dim": 448,
            "penultimate_dim": 320,
            "median_beat_whitened_dim": 128,
            "local_beat_svd_dim": 128,
            "beat_svd_explained_energy_expanded": round(exp_pack["beat_svd_explained_energy"], 4),
            "csls_k": CSLS_K,
            "coarse_candidates": COARSE_TOPK,
        },
        "cpu_stage2_latency_ms": cpu_latency,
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
            "per_oos_term_expanded": per_oos_term,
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
    print(f"\nSaved: {out_json} (elapsed {report['elapsed_s']} s)", flush=True)
    print(f"CPU Stage 2 end-to-end latency: median={cpu_latency['median_ms']} ms (IQR {cpu_latency['iqr25_ms']}-{cpu_latency['iqr75_ms']} ms)", flush=True)
    print(f"Primary13 Top10: Exp={exp_t13['top10_hit']*100:.2f}% (P@10={exp_t13['precision_at_10']*100:.2f}%) vs Ctrl={ctrl_t13['top10_hit']*100:.2f}% (P@10={ctrl_t13['precision_at_10']*100:.2f}%)", flush=True)
    print(f"PureOOS Top10: Exp={exp_oos_only['top10_hit']*100:.2f}% (P@10={exp_oos_only['precision_at_10']*100:.2f}%) vs Ctrl={ctrl_oos_only['top10_hit']*100:.2f}% | 50x EqSize={equal_size_summary['oos_only_top10_hit_mean']*100:.2f}% [{equal_size_summary['oos_only_top10_hit_min']*100:.2f}-{equal_size_summary['oos_only_top10_hit_max']*100:.2f}%]", flush=True)
    print(f"AllAud Top10: Exp={exp_all_aud['top10_hit']*100:.2f}% vs Ctrl={ctrl_all_aud['top10_hit']*100:.2f}%", flush=True)
    print(f"FN Overall Top10 Recall: {fn_rescue_overall['top10_rescue_rate']*100:.2f}% ({total_fn_top10_rescued}/{total_fn_instances}), Top5={fn_rescue_overall['top5_rescue_rate']*100:.2f}%, P@10={fn_rescue_overall['mean_precision_at_10']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
