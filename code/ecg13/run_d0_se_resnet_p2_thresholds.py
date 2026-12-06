"""
D0 Fix: Persist SE-ResNet1D 5-fold OOF Protocol 2 (multi-window mechanism-specific)
calibrated probabilities, re-calibrate & freeze Protocol 2 operating thresholds on full
65,075 OOF, and audit duration-stratified (=10s vs >10s) actual specificity/sensitivity.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.dataset import CLASSES_13, H5_CACHE_DIR, LABEL_COLS, MASK_COLS
from ecg13.eval_oof_and_internal_test import (
    PAROXYSMAL_CLASSES,
    SUSTAINED_CLASSES,
    compute_ece,
    find_thresholds,
    window_passes_qc,
)
from ecg13.models import SEResNet1D

SPLITS_CSV = r"O:\ECG AI project\data\AfterPolish\dev_65075_splits_frozen.csv"
RUN_DIR = r"O:\ECG AI project\runs\se_resnet1d_5fold"


def eval_at_threshold(yt: np.ndarray, yp: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (yp >= thr).astype(np.int32)
    tp = int(np.sum((yt == 1) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "sens": round(float(sens), 4),
        "spec": round(float(spec), 4),
        "f1": round(float(f1), 4),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(SPLITS_CSV)
    oof_logits = np.load(os.path.join(RUN_DIR, "oof_logits_65075x13.npy"))
    with open(os.path.join(RUN_DIR, "frozen_platt_calibration_and_thresholds.json"), "r", encoding="utf-8") as f:
        p1_cal = json.load(f)

    platt_params = p1_cal["platt_params"]
    p1_thresholds = p1_cal["thresholds"]
    a_vec = np.array([platt_params[c]["a"] for c in CLASSES_13], dtype=np.float64)
    b_vec = np.array([platt_params[c]["b"] for c in CLASSES_13], dtype=np.float64)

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

    print(f"Running D0 Protocol 2 OOF persistence on {len(ext_indices):,} extended records...", flush=True)
    try:
        for fold in range(5):
            fold_ext = ext_indices[df["cv_fold"].to_numpy()[ext_indices] == fold]
            if len(fold_ext) == 0:
                continue
            ckpt = torch.load(os.path.join(RUN_DIR, f"fold_{fold}_best.pt"), map_location=device, weights_only=False)
            model = SEResNet1D(in_channels=12, num_classes=len(CLASSES_13)).to(device)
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
            print(f"  Fold {fold} done ({len(fold_ext):,} ext recs, {time.time()-t0:.1f}s)", flush=True)
    finally:
        for hf in h5s.values():
            hf.close()

    np.save(os.path.join(RUN_DIR, "oof_probs_p1_65075x13.npy"), p_single_all.astype(np.float32))
    np.save(os.path.join(RUN_DIR, "oof_probs_p2_65075x13.npy"), p_multi_all.astype(np.float32))

    y_all = df[LABEL_COLS].to_numpy(dtype=np.int32)
    m_all = df[MASK_COLS].to_numpy(dtype=np.float64)
    eq10_mask = ~ext_mask

    p2_thresholds: Dict[str, Dict[str, float]] = {}
    audit_per_class: Dict[str, Dict] = {}

    print("\n=== Protocol 2 Frozen Thresholds & Duration-Stratified Specificity Audit ===", flush=True)
    for ci, cname in enumerate(CLASSES_13):
        valid_all = m_all[:, ci] > 0.5
        yt_all = y_all[valid_all, ci]
        yp_all = p_multi_all[valid_all, ci]

        thrs = find_thresholds(yt_all, yp_all)
        p2_thresholds[cname] = thrs

        # Audit on =10s and >10s strata
        valid_10 = eq10_mask & valid_all
        valid_gt = ext_mask & valid_all
        p1_t95 = p1_thresholds[cname]["thr_spec95"]
        p2_t95 = thrs["thr_spec95"]
        p2_t90 = thrs["thr_spec90"]
        p2_tf1 = thrs["thr_f1"]

        s10_p2_95 = eval_at_threshold(y_all[valid_10, ci], p_multi_all[valid_10, ci], p2_t95)
        sgt_p2_95 = eval_at_threshold(y_all[valid_gt, ci], p_multi_all[valid_gt, ci], p2_t95)
        sgt_p1_95 = eval_at_threshold(y_all[valid_gt, ci], p_multi_all[valid_gt, ci], p1_t95)
        s10_p2_90 = eval_at_threshold(y_all[valid_10, ci], p_multi_all[valid_10, ci], p2_t90)
        sgt_p2_90 = eval_at_threshold(y_all[valid_gt, ci], p_multi_all[valid_gt, ci], p2_t90)
        sall_p2_f1 = eval_at_threshold(yt_all, yp_all, p2_tf1)

        audit_per_class[cname] = {
            "n_valid_all": int(valid_all.sum()),
            "n_valid_eq10s": int(valid_10.sum()),
            "n_valid_gt10s": int(valid_gt.sum()),
            "p2_auroc": round(float(roc_auc_score(yt_all, yp_all)), 5),
            "p2_auprc": round(float(average_precision_score(yt_all, yp_all)), 5),
            "p2_ece": round(compute_ece(yt_all, yp_all), 5),
            "p1_thr_f1": p1_thresholds[cname]["thr_f1"],
            "p2_thr_f1": p2_tf1,
            "p1_thr_spec90": p1_thresholds[cname]["thr_spec90"],
            "p2_thr_spec90": p2_t90,
            "p1_thr_spec95": p1_t95,
            "p2_thr_spec95": p2_t95,
            "all_at_p2_f1": sall_p2_f1,
            "eq10s_at_p2_spec95": s10_p2_95,
            "gt10s_at_p2_spec95": sgt_p2_95,
            "gt10s_at_old_p1_spec95": sgt_p1_95,
            "eq10s_at_p2_spec90": s10_p2_90,
            "gt10s_at_p2_spec90": sgt_p2_90,
        }
        print(
            f"  {cname:8s} | thr95: P1={p1_t95:.5f} -> P2={p2_t95:.5f} | "
            f"Spec@P2_95: =10s={s10_p2_95['spec']:.4f}, >10s={sgt_p2_95['spec']:.4f} "
            f"(old P1 thr on >10s: {sgt_p1_95['spec']:.4f}) | F1={sall_p2_f1['f1']:.4f}",
            flush=True,
        )

    out_payload = {
        "model": "SEResNet1D_34_DualPool",
        "protocol": "Protocol_2_MultiWindow_MechanismSpecific",
        "threshold_policy": "Unified full-pool 65,075 OOF thresholds on Protocol 2 aggregated probabilities (non-stratified by duration)",
        "total_windows_evaluated": int(total_win),
        "total_windows_qc_rejected": int(total_rej),
        "p2_macro_auroc": round(float(np.mean([v["p2_auroc"] for v in audit_per_class.values()])), 5),
        "p2_macro_auprc": round(float(np.mean([v["p2_auprc"] for v in audit_per_class.values()])), 5),
        "p2_mean_ece": round(float(np.mean([v["p2_ece"] for v in audit_per_class.values()])), 5),
        "thresholds_protocol2": p2_thresholds,
        "duration_stratified_audit": audit_per_class,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = os.path.join(RUN_DIR, "frozen_protocol2_thresholds_and_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved D0 Protocol 2 thresholds & audit to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
