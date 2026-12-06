# Stage D Execution Work Log (13-Class 12-Lead ECG Hierarchical Hybrid Study)

- **Workspace**: `O:\ECG AI project`
- **Python Environment**: `O:\ECG AI project\.venv\Scripts\python.exe`
- **Hardware**: RTX 5070 Ti (16 GB VRAM), i5-13600KF, 64 GB RAM
- **Blinding Status**: `SPH` strictly blinded until D1 + D2 + M7 SHA-256 lock manifest are complete.

---

## Timeline & Audit Trail

### 1. Pre-D Document Alignment (2026-12-06 16:34–16:45)
- Removed all OSF public pre-registration wording and Gallitto 2025 references from:
  - `AGENTS.md`
  - `data/AfterPolish/训练+验证的注意事项.md`
- Renamed `study paper/OSF_Preregistration_Protocol_13Class_ECG.md` → `study paper/Study_Protocol_13Class_ECG.md`, removed OSF/pre-registration claims, deleted old `.docx`, and regenerated verified-clean `study paper/Study_Protocol_13Class_ECG.docx` (`18,591 bytes`, `forbidden_hits = 0`).

### 2. Stage D0 — SE-ResNet1D Protocol 2 OOF Persistence & Threshold Recalibration (2026-12-06 16:40–16:42)
- **Script**: `code/ecg13/run_d0_se_resnet_p2_thresholds.py` (elapsed `94.7 s`)
- **Outputs**:
  - `runs/se_resnet1d_5fold/oof_probs_p1_65075x13.npy`
  - `runs/se_resnet1d_5fold/oof_probs_p2_65075x13.npy`
  - `runs/se_resnet1d_5fold/frozen_protocol2_thresholds_and_audit.json`
- **Key Findings**:
  - Re-calibrated unified full-pool (`N = 65,075`) Protocol 2 operating thresholds on aggregated probabilities (`71,088` extended windows evaluated, `892` QC-rejected).
  - `PVC` `thr_spec95`: `0.03796 → 0.04425` (`>10s` Spec `0.8762 → 0.8917`, global OOF F1 `0.8235 → 0.8388`).
  - `PAC` `thr_spec95`: `0.05006 → 0.06032` (`>10s` Spec `0.9016 → 0.9173`, global OOF F1 `0.7178 → 0.7334`).
  - `NORM` `thr_spec95`: `0.37298 → 0.33349` (compensating `min-pooling` shift).

### 3. Stage D1 — Inception1D (Strodthoff 2021 100 Hz Benchmark) 5-Fold CV (Started 2026-12-06 16:42)
- **Architecture**: `Inception1D_100Hz_Strodthoff2021` (`code/ecg13/models.py`), `477,197` params (internal 5× `AvgPool1d` 500 Hz → 100 Hz, `depth=6`, `kss=(39,19,9)`, `nb_filters=32`, `bottleneck=32`, residual shortcuts every 3 blocks, RF = 2.29 s, `AdaptiveConcatPool1d` head).
- **Smoke Test**: Passed (`13.52 s`, peak VRAM `1,580 MB`).
- **5-Fold Training**: Running (`code/ecg13/train_5fold.py --arch inception1d --out_dir runs/inception1d_5fold --epochs 30 --batch_size 128 --lr 1e-3 --weight_decay 1e-4 --patience 7 --seed 2026`).
- **Post-Training Script Ready**: `code/ecg13/eval_inception1d_and_compare_f10.py`.

---

*(Subsequent D1 completion, D2, M7 Lock, D3 SPH Unblinding, and D4 Tables/Figures will be appended automatically upon completion of each stage.)*

### 4. Stage D1 Completed — Inception1D 5-Fold CV, Platt Calibration & Fold 10 Paired Comparison (2026-12-06 17:10–17:12)
- **Training**: `27.28 min` across 5 folds (`runs/inception1d_5fold/fold_0_best.pt` .. `fold_4_best.pt`, `477,197` params).
- **OOF Calibration (`65,075` dev records)**:
  - Global OOF Raw Macro-AUROC = `0.97049` (Raw Masked BCE = `0.089330`).
  - Mean ECE: Raw `0.00645` → Temp1P `0.00426` → Platt2P `0.00342`.
  - Protocol 2 OOF persisted (`oof_probs_p1/p2_65075x13.npy`) and unified Protocol 2 thresholds frozen (`frozen_protocol2_thresholds_and_audit.json`).
- **PTB-XL Fold 10 Internal Test (`1,888` ECGs / `1,652` patients, patient-clustered paired bootstrap `1,000` resamples)**:
  - `Inception1D`: Macro-AUROC = `0.9665 [0.9515, 0.9742]`, Macro-AUPRC = `0.8008`, Sample-F1 = `0.7757`.
  - Paired vs `SE-ResNet1D` (`0.9623` / `0.8315` / `0.8036`): `ΔMacro-AUROC = -0.0043 [-0.0206, 0.0066]` (`p = 0.6260`), confirming `Inception1D` is a competitive strong baseline while `SE-ResNet1D` leads on `Macro-AUPRC` (`+0.0307`) and `Sample-F1` (`+0.0279`).
  - Saved: `runs/inception1d_5fold/ptbxl_fold10_internal_test_report.json` & `ptbxl_fold10_paired_comparison_vs_se_resnet1d.json`.

### 5. Stage D2 Completed — Deterministic Ventricular Rate / RR-Interval Post-Processing Rule Module (2026-12-06 17:13–17:14)
- **Script**: `code/ecg13/hr_rr_rule_module.py` (elapsed `67.6 s`)
- **Detector**: `wfdb.processing.xqrs_detect` (`fs=500 Hz`), primary Lead II with deterministic multi-lead fallback `[V5, V4, I, aVF, V6]`.
- **Development-Pool Validation (`Chapman`, `N = 25,662`)**:
  - Detection success: `99.96%` (Lead II: `96.69%`, fallback: `3.27%`).
  - `SB (<60 bpm)` vs SNOMED `426177001`: Sens `0.9835`, Spec `0.9807`, Acc `0.9817`.
  - `ST (>100 bpm)` vs SNOMED `427084000`: Sens `0.9680`, Spec `0.9787`, Acc `0.9767`.
  - `SA (RR range >160 ms)` vs SNOMED `427393009`: Sens `0.9418`, Spec `0.8771`, Acc `0.8792`.
  - Pure `NORM` empirical rates: `Chapman` `<60 bpm = 1.42%`, `>100 bpm = 0.15%`, `RR >160 ms = 1.89%`; `PTB-XL Folds 1–9` (`n = 6,464`): `<60 bpm = 18.98%`, `>100 bpm = 0.31%`, `RR >160 ms = 10.12%`.
- **Frozen Spec**: `runs/hr_rr_rule_module/frozen_hr_rr_rule_validation.json`.

### 6. Pre-Unblinding Lock Manifest Executed (M7, 2026-12-06 17:14)
- **Manifest**: `runs/pre_unblinding_lock_manifest.json` (`30` locked files SHA-256 hashed, `sph_unblinded_at_lock_time = False`).
- All model weights (`SE-ResNet1D` 5 folds + `Inception1D` 5 folds), Platt parameters, Protocol 1 & Protocol 2 thresholds, deterministic HR/RR rule specification, and evaluation code frozen strictly before first SPH waveform access.

### 7. Stage D3 Completed — SPH External Validation One-Shot Unblinding (2026-12-06 17:15–17:32)
- **SPH Physical mV Cache (`code/ecg13/build_sph_cache.py`, `148.0 s`)**:
  - Built `data/AfterPolish/_cache_sph/sph_0p05_150hz_mv.h5` (`24,594` unique union records, `5.995 GB`), reusing exact `0.05–150 Hz` 2nd-order Butterworth `sosfiltfilt`.
  - **S2 Physical Consistency PASS**: Einthoven `II` median residual `0.407 μV` (P99 `0.559 μV`), Goldberger `aVR` median residual `0.218 μV` (P99 `0.353 μV`), pure `NORM` (`n = 13,345`) Lead-II R-wave median `666.5 μV` (IQR `[493.0, 867.8] μV`).
- **One-Shot 3-Tier Evaluation (`code/ecg13/eval_sph_external_unblinding.py`, `749.3 s`)**:
  - **Tier 1 (`SPH` Primary 13-Class, `N = 21,275`, 1 patient = 1 earliest index ECG, `2,000` paired bootstrap resamples + paired DeLong with Holm correction)**:
    - `SE-ResNet1D (Locked P2 Primary)`: Macro-AUROC = `0.9787 [0.9770, 0.9804]`, Macro-AUPRC = `0.7420`, Sample-F1 = `0.8256`, Macro-ECE = `0.0262`.
    - `SE-ResNet1D (P1 Centered 10s Sensitivity)`: Macro-AUROC = `0.9759 [0.9738, 0.9778]`, Macro-AUPRC = `0.7364`, Sample-F1 = `0.8239`, Macro-ECE = `0.0258`.
    - `Inception1D (Strodthoff 2021 100 Hz, P2)`: Macro-AUROC = `0.9685 [0.9615, 0.9738]`, Macro-AUPRC = `0.7096`, Sample-F1 = `0.8168`, Macro-ECE = `0.0235`.
    - **Primary Model Comparison (`SE-ResNet1D` vs `Inception1D`)**: `ΔMacro-AUROC = +0.0102 [+0.0052, +0.0176]` (`p = 0.0005`).
  - **Tier 2 Subgroups (`SE-ResNet1D P2`)**:
    - Pure 13-class (`19,401`): Macro-AUROC `0.9783`; Comorbid OOS (`1,874`): Macro-AUROC `0.9675`.
    - Clinical subtypes: `CRBBB` Sens `98.13%` (`n = 641`) vs `IRBBB` `36.44%` (`n = 1,213`); `AFIB` Sens `99.36%` (`n = 629`) vs `AFLT` `84.62%` (`n = 39`).
  - **Tier 3 (`SPH All-Comers`, `N = 24,666`; QC pass `24,515`, QC rejection `0.61%`, HR detection success `100.00%`)**:
    - Pure Sinus Rate/Rhythm Variants (`n = 2,699`): `NORM` FP rate `40.90%` → `22.08%` (`HR_ONLY` locked primary) / `9.15%` (`HR+RR` comparator).
    - True `NORM` cost (`n = 13,290`): Sensitivity `83.81%` → `82.22%` (`1.59%` overridden by `HR_ONLY`) vs `79.73%` (`4.08%` overridden by `HR+RR`).
  - **Saved Report**: `runs/sph_external_validation/sph_external_validation_full_report.json`.

### 8. Stage D4 Completed — Publication Tables, Figures & Office Metadata Sanitization (2026-12-06 17:34–17:35)
- **Script**: `code/ecg13/generate_d4_tables_and_figures.py`
- **Deliverables (`O:\ECG AI project\study paper\`)**:
  - `Tables_2_3_and_Supplementary_Results.xlsx` (4 sheets: `Table2_Primary_Performance`, `Table3_SPH_AllComers_Safety`, `TableS2_Windowing_P2_vs_P1`, `TableS3_Subgroups_and_D2`; sanitized via `sanitize_office_metadata.py`, `forbidden_hits = 0`).
  - `Tables_2_3_Manuscript_Ready.md` & `Tables_2_3_Manuscript_Ready.docx` (`4,804 bytes`, sanitized, `forbidden_hits = 0`).
  - `figures/Fig1_SPH_13Class_ROC_Curves.png/.pdf` (300 DPI + vector PDF; visually verified zero overlap).
  - `figures/Fig2_SPH_Calibration_Reliability.png/.pdf` (300 DPI + vector PDF; 9 adequately powered primary classes).
  - `figures/Fig3_Windowing_Gain_and_AllComers_Safety.png/.pdf` (300 DPI + vector PDF; visually verified zero overlap).

---

## Stage D Final Status: ALL STAGES (D0–D4) COMPLETE & VERIFIED
