"""
Build compact local WebUI assets (100% open-access, zero private hospital data):
  1. runs/casebank_retrieval/casebank_13class_index.npz
     - CaseBank v2 (Route 1+2 Fusion): 65,075 derivation-only ECG reference index
       (5-fold SE-ResNet1D penultimate PCA-64 whitened 320-dim + 100 Hz 12-lead median-beat
       PCA-128 whitened 128-dim -> 448-dim CSLS coarse index + orthogonal SVD-128 median/outlier
       beat descriptors in compact symmetric per-row int8 format; zero SPH records indexed)
     - record_id, cohort, h5_index, age, gender, labels_13class, oos_terms
  2. runs/casebank_retrieval/demo_samples_ptbxl_f10.npz
     - 6 representative PTB-XL Fold 10 open-access adult 12-lead ECGs (0.05-150 Hz mV)
       for instant one-click demo in the WebUI.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(os.environ.get("ECG_AI_ROOT", str(Path(__file__).resolve().parents[2])))
if str(_PROJECT_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "code"))

from ecg13.casebank_v2 import CSLS_K, fit_casebank_index_from_raw
from ecg13.run_casebank_retrieval_audit import (
    BASE,
    CLASSES_13,
    DEV_SPLITS_CSV,
    build_dev_oos_matrix,
    extract_dev_all_raw_features,
    load_5fold_seresnet,
    save_webui_index_npz,
)

OUT_DIR = BASE / "runs/casebank_retrieval"
INDEX_NPZ = OUT_DIR / "casebank_13class_index.npz"
DEMO_NPZ = OUT_DIR / "demo_samples_ptbxl_f10.npz"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"1. Loading Dev 65,075 metadata & 5-fold SE-ResNet1D on {device}...", flush=True)
    dev_df = pd.read_csv(DEV_SPLITS_CSV, low_memory=False)
    models = load_5fold_seresnet(device)

    print("2. Extracting 5-fold penultimate + 100 Hz median/outlier beat features for 65,075 Dev records...", flush=True)
    dev_f5, dev_med, dev_out, _ = extract_dev_all_raw_features(dev_df, models, device, batch_size=256)

    print("3. Fitting CaseBank v2 (Route 1+2 Fusion) projections, CSLS r_T & compact int8 tables strictly on Dev...", flush=True)
    exp_pack = fit_casebank_index_from_raw(dev_f5, dev_med, dev_out, pca_reg=1e-3, csls_k=CSLS_K)

    dev_y13 = dev_df[[f"label_{c}" for c in CLASSES_13]].to_numpy(dtype=np.uint8)
    dev_oos = build_dev_oos_matrix(dev_df)
    save_webui_index_npz(INDEX_NPZ, dev_df, dev_y13, dev_oos, exp_pack)

    # 4. Extract 6 representative PTB-XL Fold 10 demo ECGs (strictly open-access)
    print("4. Selecting 6 representative PTB-XL Fold 10 open-access demo ECGs...", flush=True)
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
    print(f"Saved {DEMO_NPZ} ({len(demo_ids)} demo ECGs, elapsed {time.time() - t0:.2f} s)", flush=True)


if __name__ == "__main__":
    main()
