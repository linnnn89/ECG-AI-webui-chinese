"""
Build compact local WebUI assets (100% open-access, zero private hospital data):
  1. runs/casebank_retrieval/casebank_13class_index.npz
     - 65,075 Dev reference normalized 91-dim vectors (float16) + mu/sd (float32)
     - record_id, cohort, age, gender, labels_13class, oos_terms
  2. runs/casebank_retrieval/demo_samples_ptbxl_f10.npz
     - 6 representative PTB-XL Fold 10 open-access adult 12-lead ECGs (0.05-150 Hz mV)
       for instant one-click demo in the WebUI.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(os.environ.get("ECG_AI_ROOT", str(Path(__file__).resolve().parents[2])))
if str(_PROJECT_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "code"))
from ecg13.run_casebank_retrieval_audit import (
    BASE,
    CLASSES_13,
    DEV_SPLITS_CSV,
    OOS_TERMS,
    SE_DIR,
    build_dev_oos_matrix,
    extract_dev_waveform_features,
)

OUT_DIR = BASE / "runs/casebank_retrieval"
INDEX_NPZ = OUT_DIR / "casebank_13class_index.npz"
DEMO_NPZ = OUT_DIR / "demo_samples_ptbxl_f10.npz"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading Dev 65,075 metadata and frozen P2 probabilities...")
    dev_df = pd.read_csv(DEV_SPLITS_CSV, low_memory=False)
    dev_probs = np.load(SE_DIR / "oof_probs_p2_65075x13.npy").astype(np.float32)
    p2_audit = json.loads((SE_DIR / "frozen_protocol2_thresholds_and_audit.json").read_text(encoding="utf-8"))
    thr_f1 = np.array([p2_audit["thresholds_protocol2"][c]["thr_f1"] for c in CLASSES_13], dtype=np.float32)

    print("2. Extracting 65-dim waveform features for 65,075 Dev records...")
    dev_w = extract_dev_waveform_features(dev_df)
    dev_vec = np.concatenate([dev_probs, dev_probs - thr_f1[None, :], dev_w], axis=1).astype(np.float32)

    mu = dev_vec.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(dev_vec.std(axis=0, keepdims=True) < 1e-8, 1.0, dev_vec.std(axis=0, keepdims=True)).astype(np.float32)
    z = (dev_vec - mu) / sd
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    vec_unit = (z / norms).astype(np.float16)

    dev_y13 = dev_df[[f"label_{c}" for c in CLASSES_13]].to_numpy(dtype=np.uint8)
    dev_oos = build_dev_oos_matrix(dev_df)

    labels_str = []
    for row in dev_y13:
        ls = [CLASSES_13[i] for i, v in enumerate(row) if v == 1]
        labels_str.append("|".join(ls))

    oos_str = []
    for row in dev_oos:
        os_list = [OOS_TERMS[i] for i, v in enumerate(row) if v == 1]
        oos_str.append("|".join(os_list))

    np.savez_compressed(
        INDEX_NPZ,
        vec_unit=vec_unit,
        mu=mu.squeeze(0),
        sd=sd.squeeze(0),
        thr_f1=thr_f1,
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
    print(f"Saved {INDEX_NPZ} ({INDEX_NPZ.stat().st_size / 1e6:.2f} MB)")

    # 3. Extract 6 representative PTB-XL Fold 10 demo ECGs (strictly open-access)
    print("3. Selecting 6 representative PTB-XL Fold 10 open-access demo ECGs...")
    ptb_csv = BASE / "data/AfterPolish/ptbxl/ptbxl_cleaned_13class.csv"
    ptb_h5 = BASE / "data/AfterPolish/_cache/ptbxl_0p05_150hz_mv.h5"
    df_ptb = pd.read_csv(ptb_csv, low_memory=False)
    f10 = df_ptb[df_ptb["strat_fold"] == 10].copy()

    with h5py.File(ptb_h5, "r") as f:
        h5_rids = [r.decode("utf-8") if isinstance(r, bytes) else str(r) for r in f["record_ids"][:]]
        rid_to_hi = {r: i for i, r in enumerate(h5_rids)}
        c_starts = f["center10s_starts"][:]
        signals = f["signals"]

        picks = [
            ("demo_norm", "Normal Sinus ECG (PTB-XL Fold 10)", "正常窦性心电图（PTB-XL Fold 10）",
             f10[(f10["label_NORM"] == 1) & (f10["oos_codes"].isna())]),
            ("demo_mi_sttc", "Myocardial Infarction + ST-T Change", "心肌梗死伴 ST-T 异常",
             f10[(f10["label_MI"] == 1) & (f10["label_STTC"] == 1)]),
            ("demo_afib_rbbb", "Atrial Fibrillation + RBBB", "心房颤动伴右束支阻滞",
             f10[(f10["label_AFIB_AFL"] == 1) & (f10["label_RBBB"] == 1)]),
            ("demo_lbbb", "Left Bundle Branch Block", "左束支传导阻滞（LBBB）",
             f10[(f10["label_LBBB"] == 1)]),
            ("demo_pvc", "Premature Ventricular Contraction (PVC)", "室性早搏（PVC）",
             f10[(f10["label_PVC"] == 1) & (f10["label_AFIB_AFL"] == 0)]),
            ("demo_wpw", "Ventricular Pre-Excitation (WPW)", "心室预激（WPW）",
             f10[(f10["label_WPW"] == 1)]),
        ]

        demo_ids, demo_rids, titles_en, titles_zh, gt_labels, ages, genders, sigs = [], [], [], [], [], [], [], []
        for did, ten, tzh, sub in picks:
            if len(sub) == 0:
                continue
            row = sub.iloc[0]
            rid = str(row["record_id"])
            hi = rid_to_hi[rid]
            st = int(c_starts[hi])
            seg = signals[:, st : st + 5000].astype(np.float32)
            demo_ids.append(did)
            demo_rids.append(rid)
            titles_en.append(ten)
            titles_zh.append(tzh)
            gt_labels.append(str(row["labels_13class"]))
            ages.append(float(row["age_years"]) if pd.notna(row["age_years"]) else -1.0)
            genders.append(str(row["gender"]) if pd.notna(row["gender"]) else "U")
            sigs.append(seg)

    np.savez_compressed(
        DEMO_NPZ,
        demo_ids=np.array(demo_ids, dtype=object),
        record_ids=np.array(demo_rids, dtype=object),
        titles_en=np.array(titles_en, dtype=object),
        titles_zh=np.array(titles_zh, dtype=object),
        gt_labels=np.array(gt_labels, dtype=object),
        ages=np.array(ages, dtype=np.float32),
        genders=np.array(genders, dtype=object),
        signals=np.stack(sigs, axis=0),
    )
    print(f"Saved {DEMO_NPZ} ({len(demo_ids)} demo ECGs, elapsed {time.time() - t0:.2f} s)")


if __name__ == "__main__":
    main()
