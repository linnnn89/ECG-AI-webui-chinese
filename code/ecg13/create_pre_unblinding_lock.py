"""
Pre-Unblinding Lock Manifest Generator (M7, local SHA-256 lock replacing public OSF).
Hashes all frozen model weights, Platt recalibration parameters, Protocol 1 & Protocol 2
thresholds, deterministic HR/RR rule specification, frozen dev split table, and core code
STRICTLY PRIOR to first unblinding of SPH external validation waveforms.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from typing import Dict, List

ROOT = r"O:\ECG AI project"
OUT_PATH = os.path.join(ROOT, "runs", "pre_unblinding_lock_manifest.json")

LOCKED_FILES: List[str] = [
    # Frozen splits & dev cache manifest
    r"data\AfterPolish\dev_65075_splits_frozen.csv",
    r"data\AfterPolish\dev_65075_splits_audit.json",
    r"data\AfterPolish\_cache\cache_manifest_v1.json",
    # Primary model: SE-ResNet1D (5 folds + calibration + P1/P2 thresholds)
    r"runs\se_resnet1d_5fold\fold_0_best.pt",
    r"runs\se_resnet1d_5fold\fold_1_best.pt",
    r"runs\se_resnet1d_5fold\fold_2_best.pt",
    r"runs\se_resnet1d_5fold\fold_3_best.pt",
    r"runs\se_resnet1d_5fold\fold_4_best.pt",
    r"runs\se_resnet1d_5fold\frozen_platt_calibration_and_thresholds.json",
    r"runs\se_resnet1d_5fold\frozen_protocol2_thresholds_and_audit.json",
    r"runs\se_resnet1d_5fold\m2_s3_oof_window_comparison.json",
    r"runs\se_resnet1d_5fold\ptbxl_fold10_internal_test_report.json",
    # Comparator model: Inception1D (5 folds + calibration + P1/P2 thresholds)
    r"runs\inception1d_5fold\fold_0_best.pt",
    r"runs\inception1d_5fold\fold_1_best.pt",
    r"runs\inception1d_5fold\fold_2_best.pt",
    r"runs\inception1d_5fold\fold_3_best.pt",
    r"runs\inception1d_5fold\fold_4_best.pt",
    r"runs\inception1d_5fold\frozen_platt_calibration_and_thresholds.json",
    r"runs\inception1d_5fold\frozen_protocol2_thresholds_and_audit.json",
    r"runs\inception1d_5fold\ptbxl_fold10_internal_test_report.json",
    r"runs\inception1d_5fold\ptbxl_fold10_paired_comparison_vs_se_resnet1d.json",
    # D2 Deterministic HR/RR rule module
    r"runs\hr_rr_rule_module\frozen_hr_rr_rule_validation.json",
    # Core code
    r"code\ecg13\models.py",
    r"code\ecg13\dataset.py",
    r"code\ecg13\train_5fold.py",
    r"code\ecg13\build_waveform_cache.py",
    r"code\ecg13\eval_oof_and_internal_test.py",
    r"code\ecg13\run_d0_se_resnet_p2_thresholds.py",
    r"code\ecg13\eval_inception1d_and_compare_f10.py",
    r"code\ecg13\hr_rr_rule_module.py",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries: Dict[str, Dict] = {}
    for rel in LOCKED_FILES:
        abs_p = os.path.join(ROOT, rel)
        if not os.path.exists(abs_p):
            raise FileNotFoundError(f"Missing locked artifact before unblinding: {abs_p}")
        entries[rel.replace("\\", "/")] = {
            "bytes": os.path.getsize(abs_p),
            "sha256": sha256_file(abs_p),
        }

    # Verify SPH waveform cache does NOT exist yet at lock time
    sph_cache_exists = os.path.exists(os.path.join(ROOT, "data", "AfterPolish", "_cache_sph", "sph_0p05_150hz_mv.h5"))

    manifest = {
        "manifest_version": "pre_unblinding_lock_v1",
        "locked_at_local": datetime.datetime.now().isoformat(timespec="seconds"),
        "sph_unblinded_at_lock_time": bool(sph_cache_exists),
        "locked_primary_inference_protocol": "Protocol_2_MultiWindow_MechanismSpecific",
        "locked_primary_model": "SEResNet1D_34_DualPool (5-fold ensemble, 16,781,133 params)",
        "locked_comparator_model": "Inception1D_100Hz_Strodthoff2021 (5-fold ensemble, 477,197 params)",
        "locked_hr_rr_primary_rule": "HR < 60 bpm or HR > 100 bpm overrides candidate NORM -> 0; RR range > 160 ms is advisory only (comparator HR+RR reported transparently)",
        "locked_statistical_analysis_plan": {
            "primary_endpoint": "13-class Macro-AUROC on SPH primary 13-class cohort (N=21,275, 1 patient=1 earliest index ECG)",
            "between_model_tests": "Paired bootstrap (2,000 resamples) for Macro-AUROC/AUPRC/ECE/F1; nonparametric paired DeLong + Holm adjustment for 13 per-class AUROC comparisons",
            "windowing_comparison": "Protocol 2 (locked primary) vs Protocol 1 (centered 10s sensitivity) on SPH primary cohort, focusing on PVC/PAC/2AVB",
            "operating_points": "Explicit separation of OOF-frozen Spec=0.90/0.95 actual SPH Sens/Spec vs retrospective SPH ROC Sens at Spec=0.90/0.95",
            "safety_endpoint": "SPH All-Comers (N=24,666; QC pass 24,515): NORM FP reduction among 2,699 pure sinus rate/rhythm variants alongside true-NORM override rate among 13,345 true NORM",
        },
        "n_locked_files": len(entries),
        "files": entries,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Pre-unblinding lock manifest written: {OUT_PATH} ({len(entries)} files, sph_unblinded={sph_cache_exists})")


if __name__ == "__main__":
    main()
