"""
Build frozen 5-fold multi-label stratified GroupKFold and 5-fold LOSO splits
for the 65,075-record development pool.

Grouping rules (strictly leakage-free & anti-false-collision):
  1. PTB-XL (official folds 1-9, n=17,147): grouped strictly by official patient_id
     (verified 0 patient overlap with PTB-XL Fold 10 internal test set, n=1,888).
  2. ID-less cohorts (Chapman-Ningbo, CPSC 2018 Extra, CPSC 2018, ZZU-ZUA 2026):
     - Intra-cohort full-pool 50 Hz cosine coarse retrieval (GPU accelerated if available)
       + cross-pair retrieval ONLY between geographically/temporally overlapping
       CPSC 2018 and CPSC 2018 Extra.
     - Exact 500 Hz 12-lead same-lag cross-correlation verification on >= 8.0 s full
       overlap window (max lag +/- 2.0 s = +/- 1,000 samples):
       confirmed near-duplicate iff mean12 >= 0.85 AND >= 9/12 leads r >= 0.75
       AND non-conflicting sex AND age difference <= 5.0 years.
     - ZZU normal subset valid excel_patient_id also merged via Union-Find.
  3. Within each cohort (and CPSC cross-linked components), groups are assigned to
     5 folds via rarity-weighted multi-label stratified greedy GroupKFold so that
     cohort proportions, total fold sizes, and all 13 class positive counts (including
     ultra-rare 2AVB, 3AVB, WPW) are balanced across folds 0..4.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch

CLASSES_13 = [
    "NORM", "MI", "STTC", "LVH", "LBBB", "RBBB",
    "1AVB", "2AVB", "3AVB", "WPW", "AFIB_AFL", "PVC", "PAC",
]
LABEL_COLS = [f"label_{c}" for c in CLASSES_13]
MASK_COLS = [f"mask_{c}" for c in CLASSES_13]

AFTERPOLISH_DIR = r"O:\ECG AI project\data\AfterPolish"
AUDIT_CACHE_DIR = os.path.join(AFTERPOLISH_DIR, "_audit_cache")
H5_CACHE_DIR = os.path.join(AFTERPOLISH_DIR, "_cache")

LOSO_MAP = {
    "ptbxl": 0,
    "chapman": 1,
    "cpsc_2018_extra": 2,
    "cpsc_2018": 3,
    "zzu_critical_2026": 4,
}

LOSO_VALID_EVAL_CLASSES = {
    "ptbxl": CLASSES_13,
    "chapman": CLASSES_13,  # excluding 168 mask_LBBB=0 records when evaluating LBBB
    "cpsc_2018_extra": [c for c in CLASSES_13 if c != "NORM"],  # NORM=0 in CPSC Extra
    "cpsc_2018": ["NORM", "LBBB", "RBBB", "1AVB", "AFIB_AFL", "PVC", "PAC"],  # M4: STTC pos-only
    "zzu_critical_2026": ["NORM", "MI", "STTC"],  # evaluated strictly on mask==1 subset
}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _demographics_compatible(age1: float, sex1: str, age2: float, sex2: str) -> bool:
    s1 = str(sex1).strip().lower()
    s2 = str(sex2).strip().lower()
    if s1 in ("male", "female") and s2 in ("male", "female") and s1 != s2:
        return False
    if np.isfinite(age1) and np.isfinite(age2) and abs(age1 - age2) > 5.0:
        return False
    return True


def _exact_12lead_sync_xcorr_8s(w1: np.ndarray, w2: np.ndarray, max_lag: int = 1000) -> Tuple[float, int, int]:
    """
    Find optimal lag in [-max_lag, +max_lag] on Lead II via FFT cross-correlation,
    then evaluate exact Pearson r on all 12 leads over the >= 8.0 s overlap window.
    w1, w2: shape (12, 5000) float64
    Returns: (mean12_r, n_leads_ge_075, best_lag)
    """
    L = w1.shape[1]
    assert L == 5000 and w2.shape == (12, 5000)
    a = w1[1] - w1[1].mean()
    b = w2[1] - w2[1].mean()
    nfft = 1 << (2 * L - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    # lags from -max_lag to +max_lag: positive lag k means w1[k:] aligns with w2[:L-k]
    lags = np.arange(-max_lag, max_lag + 1)
    cc_vals = np.array([cc[k % nfft] for k in lags], dtype=np.float64)
    best_lag = int(lags[int(np.argmax(cc_vals))])

    if best_lag >= 0:
        s1 = w1[:, best_lag:]
        s2 = w2[:, : L - best_lag]
    else:
        k = -best_lag
        s1 = w1[:, : L - k]
        s2 = w2[:, k:]

    # s1, s2 have length >= 4000 (>= 8.0 s)
    s1c = s1 - s1.mean(axis=1, keepdims=True)
    s2c = s2 - s2.mean(axis=1, keepdims=True)
    num = np.sum(s1c * s2c, axis=1)
    den = np.sqrt(np.sum(s1c * s1c, axis=1) * np.sum(s2c * s2c, axis=1)) + 1e-12
    rs = num / den
    return float(np.mean(rs)), int(np.sum(rs >= 0.75)), best_lag


def _coarse_retrieve_pairs(vecs_a: np.ndarray, vecs_b: np.ndarray | None, cos_thr: float = 0.65, topk: int = 15) -> List[Tuple[int, int, float]]:
    """
    GPU-accelerated (or CPU fallback) L2-normalized cosine retrieval.
    If vecs_b is None, performs symmetric intra-cohort retrieval (returns i < j).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xa = torch.from_numpy(vecs_a.astype(np.float32)).to(device)
    xa = torch.nn.functional.normalize(xa, dim=1)
    same = vecs_b is None
    xb = xa if same else torch.nn.functional.normalize(torch.from_numpy(vecs_b.astype(np.float32)).to(device), dim=1)

    n_a = xa.shape[0]
    n_b = xb.shape[0]
    k_eff = min(topk + (1 if same else 0), n_b)
    batch = 2048
    pairs: Dict[Tuple[int, int], float] = {}

    with torch.no_grad():
        for start in range(0, n_a, batch):
            end = min(start + batch, n_a)
            sim = xa[start:end] @ xb.T  # (B, n_b)
            vals, idxs = torch.topk(sim, k=k_eff, dim=1)
            vals_np = vals.cpu().numpy()
            idxs_np = idxs.cpu().numpy()
            for row_i in range(end - start):
                gi = start + row_i
                for col_j in range(k_eff):
                    v = float(vals_np[row_i, col_j])
                    if v < cos_thr:
                        break
                    gj = int(idxs_np[row_i, col_j])
                    if same:
                        if gi == gj:
                            continue
                        key = (gi, gj) if gi < gj else (gj, gi)
                    else:
                        key = (gi, gj)
                    if key not in pairs or v > pairs[key]:
                        pairs[key] = v

    return [(i, j, v) for (i, j), v in pairs.items()]


def _load_center10s(hf: h5py.File, idx: int) -> np.ndarray:
    s = int(hf["center10s_starts"][idx])
    return hf["signals"][:, s : s + 5000].astype(np.float64)


def load_dev_metadata() -> Tuple[pd.DataFrame, set]:
    frames = []

    # 1. PTB-XL (Folds 1-9 only; record Fold 10 patients for anti-leakage assertion)
    ptb = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "ptbxl", "ptbxl_cleaned_13class.csv"))
    ptb["h5_index"] = np.arange(len(ptb), dtype=np.int64)
    ptb_f10_patients = set(ptb.loc[ptb["strat_fold"] == 10, "patient_id"].astype(str).tolist())
    ptb_dev = ptb[ptb["strat_fold"] <= 9].copy()
    ptb_dev["cohort"] = "ptbxl"
    ptb_dev["excel_patient_id"] = np.nan
    frames.append(ptb_dev)

    # 2-5. ID-less cohorts
    specs = [
        ("chapman", r"chapman\chapman_cleaned_13class.csv", "n_samples"),
        ("cpsc_2018_extra", r"cpsc_2018_extra\cpsc_2018_extra_cleaned_13class.csv", "n_samples"),
        ("cpsc_2018", r"cpsc_2018\cpsc_2018_cleaned_13class.csv", "n_samples"),
        ("zzu_critical_2026", r"zzu_critical_2026\zzu_cleaned_13class.csv", "mat_n_samples"),
    ]
    for cohort, rel_csv, len_col in specs:
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, rel_csv))
        df["h5_index"] = np.arange(len(df), dtype=np.int64)
        df["cohort"] = cohort
        if "n_samples" not in df.columns:
            df["n_samples"] = df[len_col]
        if "patient_id" not in df.columns:
            df["patient_id"] = np.nan
        if "excel_patient_id" not in df.columns:
            df["excel_patient_id"] = np.nan
        if "strat_fold" not in df.columns:
            df["strat_fold"] = -1
        frames.append(df)

    keep_cols = (
        ["record_id", "cohort", "h5_index", "patient_id", "excel_patient_id", "strat_fold",
         "n_samples", "duration_s", "age_years", "gender"]
        + LABEL_COLS + MASK_COLS
    )
    dev_df = pd.concat([f[keep_cols] for f in frames], ignore_index=True)
    assert len(dev_df) == 65075, f"Expected 65,075 dev records, got {len(dev_df)}"
    return dev_df, ptb_f10_patients


def build_near_dup_groups(dev_df: pd.DataFrame) -> Tuple[List[str], Dict]:
    """
    Assign group_id for all 65,075 dev records:
      - PTB-XL: official patient_id
      - 4 ID-less cohorts: intra-cohort (+ CPSC 2018 <-> CPSC 2018 Extra) verified
        >= 8s 12-lead same-lag near-duplicate Union-Find clusters + ZZU valid excel_patient_id.
    """
    n_tot = len(dev_df)
    uf = UnionFind(n_tot)

    # Map record_id -> global row index in dev_df
    rid_to_gidx = {r: i for i, r in enumerate(dev_df["record_id"].astype(str).tolist())}

    # 1. PTB-XL official patient_id grouping
    ptb_mask = dev_df["cohort"] == "ptbxl"
    ptb_pat_groups: Dict[str, List[int]] = defaultdict(list)
    for gidx, pid in zip(dev_df.index[ptb_mask], dev_df.loc[ptb_mask, "patient_id"].astype(str)):
        ptb_pat_groups[pid].append(int(gidx))
    for idxs in ptb_pat_groups.values():
        for k in range(1, len(idxs)):
            uf.union(idxs[0], idxs[k])

    # 2. ZZU valid excel_patient_id grouping (if any remain)
    zzu_mask = dev_df["cohort"] == "zzu_critical_2026"
    zzu_pat_groups: Dict[str, List[int]] = defaultdict(list)
    for gidx, pid in zip(dev_df.index[zzu_mask], dev_df.loc[zzu_mask, "excel_patient_id"]):
        if pd.notna(pid):
            s = str(pid).strip()
            if s and s.lower() != "nan" and s != "Patient935":
                zzu_pat_groups[s].append(int(gidx))
    zzu_id_unions = 0
    for idxs in zzu_pat_groups.values():
        for k in range(1, len(idxs)):
            uf.union(idxs[0], idxs[k])
            zzu_id_unions += 1

    # 3. 12-lead near-duplicate clustering (intra-cohort for 4 ID-less + CPSC 2018 <-> Extra)
    audit_stats = {"zzu_excel_pid_unions": zzu_id_unions, "near_dup_checks": {}}

    idless_cohorts = ["chapman", "cpsc_2018_extra", "cpsc_2018", "zzu_critical_2026"]
    # Load 50 Hz physics cache vectors & open H5 handles
    ds_cache = {}
    h5_handles = {}
    for c in idless_cohorts:
        npz = np.load(os.path.join(AUDIT_CACHE_DIR, f"{c}_physics_cache.npz"), allow_pickle=True)
        ds_cache[c] = (npz["record_ids"].astype(str), npz["ds_vecs"])
        h5_handles[c] = h5py.File(os.path.join(H5_CACHE_DIR, f"{c}_0p05_150hz_mv.h5"), "r")

    ages = dev_df["age_years"].to_numpy(dtype=np.float64)
    sexes = dev_df["gender"].astype(str).to_numpy()
    h5_idxs = dev_df["h5_index"].to_numpy(dtype=np.int64)

    check_jobs = [
        ("chapman_intra", "chapman", None),
        ("cpsc_2018_extra_intra", "cpsc_2018_extra", None),
        ("cpsc_2018_intra", "cpsc_2018", None),
        ("zzu_intra", "zzu_critical_2026", None),
        ("cpsc18_vs_extra", "cpsc_2018", "cpsc_2018_extra"),
    ]

    try:
        for job_name, ca, cb in check_jobs:
            t0 = time.time()
            rids_a, vecs_a = ds_cache[ca]
            if cb is None:
                cands = _coarse_retrieve_pairs(vecs_a, None, cos_thr=0.65, topk=15)
                rids_b = rids_a
                cb_eff = ca
            else:
                rids_b, vecs_b = ds_cache[cb]
                cands = _coarse_retrieve_pairs(vecs_a, vecs_b, cos_thr=0.65, topk=15)
                cb_eff = cb

            confirmed = []
            demo_rejected = 0
            for i_loc, j_loc, cos_v in cands:
                gi = rid_to_gidx[rids_a[i_loc]]
                gj = rid_to_gidx[rids_b[j_loc]]
                if not _demographics_compatible(ages[gi], sexes[gi], ages[gj], sexes[gj]):
                    demo_rejected += 1
                    continue
                w1 = _load_center10s(h5_handles[ca], int(h5_idxs[gi]))
                w2 = _load_center10s(h5_handles[cb_eff], int(h5_idxs[gj]))
                mean12, n_ge75, lag = _exact_12lead_sync_xcorr_8s(w1, w2, max_lag=1000)
                if mean12 >= 0.85 and n_ge75 >= 9:
                    uf.union(gi, gj)
                    confirmed.append({
                        "rid_a": rids_a[i_loc],
                        "rid_b": rids_b[j_loc],
                        "cos50": round(cos_v, 4),
                        "mean12_8s": round(mean12, 4),
                        "n_leads_ge075": n_ge75,
                        "lag": lag,
                    })

            audit_stats["near_dup_checks"][job_name] = {
                "coarse_candidates_cos_ge_065": len(cands),
                "demo_rejected": demo_rejected,
                "confirmed_8s_near_dups": len(confirmed),
                "elapsed_s": round(time.time() - t0, 2),
                "sample_confirmed": confirmed[:10],
            }
            print(
                f"[NearDup {job_name}] coarse={len(cands)} | demo_rej={demo_rejected} | "
                f"confirmed_8s={len(confirmed)} ({round(time.time()-t0, 2)}s)",
                flush=True,
            )
    finally:
        for hf in h5_handles.values():
            hf.close()

    # Convert roots to clean string group_ids
    group_ids = []
    cohorts_arr = dev_df["cohort"].astype(str).to_numpy()
    pids_arr = dev_df["patient_id"].astype(str).to_numpy()
    for i in range(n_tot):
        r = uf.find(i)
        if cohorts_arr[i] == "ptbxl":
            group_ids.append(f"ptbxl_pat_{pids_arr[i]}")
        else:
            group_ids.append(f"grp_{cohorts_arr[r]}_{r}")

    return group_ids, audit_stats


def stratified_group_kfold_5(dev_df: pd.DataFrame, group_ids: List[str], n_folds: int = 5, seed: int = 2026) -> np.ndarray:
    """
    Rarity-weighted multi-label stratified greedy GroupKFold, balancing both
    within-cohort counts and all 13 class positive counts across 5 folds.
    """
    rng = np.random.default_rng(seed)
    n_tot = len(dev_df)
    y = dev_df[LABEL_COLS].to_numpy(dtype=np.float64)
    m = dev_df[MASK_COLS].to_numpy(dtype=np.float64)
    y_eff = y * m
    cohorts = dev_df["cohort"].astype(str).to_numpy()
    cohort_list = ["ptbxl", "chapman", "cpsc_2018_extra", "cpsc_2018", "zzu_critical_2026"]
    c_to_idx = {c: i for i, c in enumerate(cohort_list)}

    # Group indices by group_id
    grp_to_rows: Dict[str, List[int]] = defaultdict(list)
    for i, gid in enumerate(group_ids):
        grp_to_rows[gid].append(i)

    # Precompute group statistics
    groups = []
    for gid, rows in grp_to_rows.items():
        rows_arr = np.array(rows, dtype=np.int64)
        g_pos = y_eff[rows_arr].sum(axis=0)  # (13,)
        g_coh = np.zeros(len(cohort_list), dtype=np.float64)
        for r in rows_arr:
            g_coh[c_to_idx[cohorts[r]]] += 1.0
        groups.append((gid, rows_arr, len(rows_arr), g_pos, g_coh))

    # Global targets per fold
    tot_pos = y_eff.sum(axis=0)  # (13,)
    tot_coh = np.array([np.sum(cohorts == c) for c in cohort_list], dtype=np.float64)
    target_pos = tot_pos / n_folds
    target_coh = tot_coh / n_folds
    target_n = n_tot / n_folds

    # Rarity score to order groups: assign groups containing rarest positive classes first,
    # then larger groups first, with deterministic random tie-breaking
    inv_pos = 1.0 / np.maximum(tot_pos, 1.0)
    def group_priority(g):
        _, _, sz, g_pos, _ = g
        rarity = float(np.max(np.where(g_pos > 0, inv_pos, 0.0)))
        return (-rarity, -sz, float(rng.random()))

    groups.sort(key=group_priority)

    fold_pos = np.zeros((n_folds, len(CLASSES_13)), dtype=np.float64)
    fold_coh = np.zeros((n_folds, len(cohort_list)), dtype=np.float64)
    fold_n = np.zeros(n_folds, dtype=np.float64)

    cv_fold = np.full(n_tot, -1, dtype=np.int32)

    # Weights: normalize relative squared error across classes, cohorts, and total size
    pos_denom = np.maximum(target_pos, 1.0)
    coh_denom = np.maximum(target_coh, 1.0)

    for gid, rows_arr, sz, g_pos, g_coh in groups:
        best_f = 0
        best_delta = float("inf")
        for f in range(n_folds):
            # True incremental L2 cost: cost(after) - cost(before)
            # (x + g - T)^2 - (x - T)^2 = g * (2*(x - T) + g)
            d_pos_inc = np.sum((g_pos * (2.0 * (fold_pos[f] - target_pos) + g_pos)) / (pos_denom ** 2))
            d_coh_inc = np.sum((g_coh * (2.0 * (fold_coh[f] - target_coh) + g_coh)) / (coh_denom ** 2))
            d_n_inc = (sz * (2.0 * (fold_n[f] - target_n) + sz)) / (target_n ** 2)
            delta = float(d_pos_inc * 3.0 + d_coh_inc * 2.0 + d_n_inc * 2.0)
            if delta < best_delta:
                best_delta = delta
                best_f = f

        cv_fold[rows_arr] = best_f
        fold_pos[best_f] += g_pos
        fold_coh[best_f] += g_coh
        fold_n[best_f] += sz

    assert np.all((cv_fold >= 0) & (cv_fold < n_folds)), "Unassigned records found!"
    return cv_fold


def main() -> None:
    t0 = time.time()
    print("Loading 65,075 development pool metadata...", flush=True)
    dev_df, ptb_f10_patients = load_dev_metadata()

    print("Building strict leakage-free group_ids (PTB-XL patient_id + >=8s 12-lead near-dup clusters)...", flush=True)
    group_ids, nd_audit = build_near_dup_groups(dev_df)
    dev_df["group_id"] = group_ids

    print("Running 5-fold multi-label stratified GroupKFold...", flush=True)
    dev_df["cv_fold"] = stratified_group_kfold_5(dev_df, group_ids, n_folds=5, seed=2026)
    dev_df["loso_fold"] = dev_df["cohort"].map(LOSO_MAP).astype(np.int32)

    # Hard anti-leakage assertions
    # 1. Zero group_id overlap across folds
    for f1 in range(5):
        g1 = set(dev_df.loc[dev_df["cv_fold"] == f1, "group_id"])
        for f2 in range(f1 + 1, 5):
            g2 = set(dev_df.loc[dev_df["cv_fold"] == f2, "group_id"])
            overlap = g1 & g2
            assert len(overlap) == 0, f"Group leakage between fold {f1} and {f2}: {len(overlap)}"

    # 2. Zero PTB-XL patient overlap across folds AND with Fold 10
    ptb_dev = dev_df[dev_df["cohort"] == "ptbxl"]
    dev_ptb_pats = set(ptb_dev["patient_id"].astype(str))
    assert len(dev_ptb_pats & ptb_f10_patients) == 0, "PTB-XL dev overlaps with Fold 10!"
    for f1 in range(5):
        p1 = set(ptb_dev.loc[ptb_dev["cv_fold"] == f1, "patient_id"].astype(str))
        for f2 in range(f1 + 1, 5):
            p2 = set(ptb_dev.loc[ptb_dev["cv_fold"] == f2, "patient_id"].astype(str))
            assert len(p1 & p2) == 0, f"PTB-XL patient leakage between fold {f1} and {f2}!"

    out_csv = os.path.join(AFTERPOLISH_DIR, "dev_65075_splits_frozen.csv")
    out_cols = (
        ["record_id", "cohort", "h5_index", "group_id", "cv_fold", "loso_fold",
         "n_samples", "duration_s", "age_years", "gender"]
        + LABEL_COLS + MASK_COLS
    )
    dev_df[out_cols].to_csv(out_csv, index=False, encoding="utf-8")

    # Build comprehensive audit summary
    fold_summary = {}
    for f in range(5):
        sub = dev_df[dev_df["cv_fold"] == f]
        pos_counts = {c: int((sub[f"label_{c}"] * sub[f"mask_{c}"]).sum()) for c in CLASSES_13}
        mask_counts = {c: int(sub[f"mask_{c}"].sum()) for c in CLASSES_13}
        coh_counts = sub["cohort"].value_counts().to_dict()
        fold_summary[f"fold_{f}"] = {
            "n_records": int(len(sub)),
            "n_groups": int(sub["group_id"].nunique()),
            "cohorts": coh_counts,
            "pos_counts": pos_counts,
            "mask1_counts": mask_counts,
        }

    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_dev_records": int(len(dev_df)),
        "total_unique_groups": int(dev_df["group_id"].nunique()),
        "ptbxl_dev_unique_patients": int(len(dev_ptb_pats)),
        "ptbxl_fold10_overlap_patients": 0,
        "cross_fold_group_overlap": 0,
        "cross_fold_ptbxl_patient_overlap": 0,
        "sph_touched": False,
        "near_dup_clustering_audit": nd_audit,
        "loso_fold_mapping": LOSO_MAP,
        "loso_valid_eval_classes": LOSO_VALID_EVAL_CLASSES,
        "cv_folds": fold_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }

    out_json = os.path.join(AFTERPOLISH_DIR, "dev_65075_splits_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(f"\nSaved frozen splits: {out_csv} (N={len(dev_df)}, groups={dev_df['group_id'].nunique()})")
    print(f"Saved audit JSON:    {out_json}")
    print("\n=== Fold Balance Summary (Positives) ===")
    hdr = f"{'Fold':<7}{'N':>7} " + " ".join(f"{c:>8}" for c in CLASSES_13)
    print(hdr)
    for f in range(5):
        fs = fold_summary[f"fold_{f}"]
        row_s = f"Fold {f:<2}{fs['n_records']:>7} " + " ".join(f"{fs['pos_counts'][c]:>8}" for c in CLASSES_13)
        print(row_s)


if __name__ == "__main__":
    main()
