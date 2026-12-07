# CardioHybrid 13

**A 13-Class Multi-Label 12-Lead Electrocardiogram Interpretation Framework & Clinical Decision-Support WebUI (v2.0)**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.20619230-1682D4.svg)](https://doi.org/10.5281/zenodo.20619230)

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## English

> **Clinical & Research Notice**: This repository and its local WebUI are intended solely for **academic research and clinical decision-support exploration**. They do not constitute a cleared medical device and must never replace independent interpretation by a qualified clinician. All development, internal test, external validation, and demo data are derived exclusively from publicly accessible, de-identified open-access 12-lead ECG databases.

### Overview

**CardioHybrid 13 (v2.0)** is an open-source framework and local WebUI for multi-center resting 12-lead ECG interpretation. It combines a 5-fold 1D convolutional neural network (`SE-ResNet1D` at 500 Hz) with deterministic heart-rate rules and addresses three practical issues common in multi-center ECG modeling:

1. **Combining Full- and Partial-Label Cohorts Without False-Negative Bias**: Exhaustively coded cohorts (`PTB-XL`, `Chapman-Shaoxing & Ningbo`, `CPSC 2018 Extra`) are trained alongside partial-label registries (`CPSC 2018`, `ZZU-ZUA 2026`) using sample-level 13-channel **Masked Binary Cross-Entropy (`pos_weight = 1`)** and per-class two-parameter Platt calibration, so unrecorded conditions are masked out rather than treated as negative labels.
2. **Separating Sinus Rate/Rhythm Variants from Deep Learning**: Because resting heart-rate cutoffs and sinus-rhythm coding practices differ substantially across hospitals, isolated sinus bradycardia, sinus tachycardia, and sinus arrhythmia are handled by a transparent, center-configurable **ventricular-rate and RR-interval rule module (`wfdb` XQRS)** rather than forced into neural supervision.
3. **Preserving True Voltage Scale & Freezing Before External Validation**: Raw recordings pass a four-step signal quality check (**`QC-1` to `QC-4`** based on IEC 60601-2-25 and PhysioNet/CinC 2011: lead/length completeness, `>= 2.0 s` flatline or dead lead, `>= 20 mV` hardware saturation, and extreme post-high-pass artifact) before `0.05–150 Hz` zero-phase Butterworth bandpass filtering—with per-record Z-score normalization disabled to preserve diagnostic voltage criteria. All 30 model weights, calibration parameters, operating thresholds, and heart-rate rules were frozen under a timestamped local SHA-256 manifest prior to unblinding the external validation set.

### Target 13-Class Taxonomy

Independent non-mutually-exclusive binary outputs (multi-label probabilities; never softmax):

`NORM` · `MI` · `STTC` · `LVH` · `LBBB` · `RBBB` · `1AVB` · `2AVB` · `3AVB` · `WPW` · `AFIB_AFL` · `PVC` · `PAC`

*(Paced rhythms, recordings from patients `<18` years, U-wave abnormalities, and unspecified/ambiguous AV block codes are excluded from the 13-class supervised scope.)*

### Open-Access Multi-Center Cohorts & External Validation Summary

Six unrestricted open-access adult 12-lead ECG databases were harmonized (`123,177` raw recordings → `88,238` retained after adult eligibility screening, paced-rhythm exclusion `n = 1,482`, `QC-1` to `QC-4`, and cross-cohort deduplication with `0` SHA-256 collisions and `0` confirmed near-duplicates across `1.64B` waveform pairs):

| Role | Database | Retained (`n`) | Official Public Repository |
|---|---|---:|---|
| Development (5-Fold Grouped CV) | **PTB-XL** (Folds 1–9) | 17,147 | https://physionet.org/content/ptb-xl/1.0.3/ |
| Development (5-Fold Grouped CV) | **Chapman-Shaoxing & Ningbo** | 25,662 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ |
| Development (5-Fold Grouped CV) | **CPSC 2018 Extra** | 3,274 | https://physionet.org/content/challenge-2020/1.0.2/ |
| Development (Partial-Label Masked BCE) | **CPSC 2018** | 6,034 | https://physionet.org/content/challenge-2020/1.0.2/ |
| Development (Partial-Label Masked BCE) | **ZZU-ZUA 2026** | 12,958 | https://doi.org/10.6084/m9.figshare.31229326 |
| Patient-Disjoint Internal Test | **PTB-XL** (Official Fold 10) | 1,888 | https://physionet.org/content/ptb-xl/1.0.3/ |
| **Blinded External Validation** | **SPH (Shandong Provincial Hospital)** | 21,275 (Primary)<br>24,666 (All-Comers) | https://doi.org/10.6084/m9.figshare.17912444 |

**Blinded SPH External Validation Results (`SE-ResNet1D` 5-fold ensemble, 500 Hz, physical `mV`):**
- **Primary External Validation (SPH Primary Cohort, `N = 21,275`)**: Macro-AUROC **0.9787** (95% CI, 0.9770–0.9804), Macro-AUPRC **0.7420**, sample-averaged F1 **0.8256**, outperforming a 100 Hz `Inception1D` comparator trained on identical splits (Macro-AUROC 0.9685, `Δ = +0.0102`, `p = 0.0005`).
- **Pre-Specified High-Specificity Thresholds**: Thresholds frozen on development out-of-fold (OOF) predictions at `Specificity = 0.95` maintained empirical specificities of **0.950–0.989** across all 12 abnormal classes on SPH without site recalibration.
- **Long-Strip Multi-Window Aggregation (`>10 s`, `n = 5,857`)**: Using 50%-overlapping 10 s windows (taking the maximum probability for intermittent `2AVB`/`PVC`/`PAC`, mean for sustained findings, and minimum for `NORM`) improved discrimination of intermittent premature beats over centered 10 s inference (`PVC` ΔAUROC `+0.0322`, `p < 10⁻⁶`; `PAC` ΔAUROC `+0.0340`, `p = 6 × 10⁻⁶`).
- **SPH All-Comers Evaluation (`N = 24,666`)**: Signal QC rejection rate was **0.61%** (`151 / 24,666`) and `wfdb` XQRS ventricular-rate measurement succeeded in **100.00%** of QC-passed recordings. Applying the locked `<60 / >100 bpm` sinus-rate rule lowered `NORM` false positives among pure sinus rate/rhythm variants (`n = 2,699`) from **40.90% to 22.08%** (sinus bradycardia `30.71% → 1.81%`; sinus tachycardia `14.71% → 2.18%`), while appending a sinus-rate flag to **1.59%** (`211 / 13,290`) of true-`NORM` recordings.

### WebUI Features

- **Standard 12-Lead ECG Paper (`3×4 + 10 s Lead II Rhythm Strip`)**: Square `1 mm × 1 mm` millimeter grid locked to **`25 mm/s`** (`1 major square = 0.20 s`) and **`10 mm/mV`** (`2 major squares = 1.0 mV`), with `1 mV / 0.2 s` calibration pulses, 2.5 s lead-switch markers, and **250 Hz peak-preserving rendering**.
- **Per-Window Quality Filtering, Protocol 2 Aggregation & Auto Anomaly Capture**: Automatically skips artifact-contaminated (`>= 20 mV` or spike/flatline) 10 s sub-windows, applies Protocol 2 mechanism-specific pooling (`max` for `2AVB`/`PVC`/`PAC`, `mean` for 9 sustained classes, `min` for `NORM`), auto-captures transient sustained-class single-window threshold crossings that would otherwise be diluted by `mean` (`transient_window_alerts` + one-click timeline jump), and supports horizontal drag-panning across full strips. Also ships a standalone batch CLI (`python -m code.service.capture_window_anomalies`) to export every captured 10 s abnormal sub-window.
- **Side-by-Side Reference Case Comparison (CaseBank v2)**: Retrieves the Top-10 closest ECGs from an index of the `65,075` development recordings (containing zero SPH external validation cases) using a multi-granularity hubness-corrected representation: 5-fold `SE-ResNet1D` penultimate PCA-64 whitened embeddings (`320`-dim) + 100 Hz 12-lead median-beat PCA-128 whitened morphology (`128`-dim) ranked via Cross-Domain Similarity Local Scaling (`CSLS`, `k = 10`) to Top-200 candidates, refined by adaptive orthogonal SVD-128 outlier-beat MaxSim. Clicking any row opens a matched-scale (`25 mm/s · 10 mm/mV`) comparison modal showing the **current ECG vs. the reference ECG** in `3×4 + 1` or synchronized single-lead view.
- **Multi-Format Upload & Auto-Standardization**: Accepts `.npy`, `.npz`, `.csv`/`.tsv`/`.txt`, `.mat`, and WFDB (`.hea` + `.dat`) files; automatically handles differing sampling rates (`Hz`), voltage units (`mV` / `uV` / `V`, using spike-robust quantiles so localized `>= 20 mV` clipping still fails `QC-3` rather than being mistaken for `uV`), transposed arrays, time columns, and non-standard lead orders.

### Quick Start

```bash
# 1. Create and activate a Python 3.11 environment
python -m venv .venv
# Windows (PowerShell 7):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install dependencies (for NVIDIA GPU, install the matching CUDA PyTorch build first)
pip install -r requirements.txt

# 3. Launch the FastAPI backend & bilingual (ZH/EN) WebUI
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

Open `http://127.0.0.1:18013/ui/` in your browser.

### Reproducing from Scratch: Data Preparation → Training → Reference Index

#### Step 1: Download & Organize the Open-Access Databases

Download the six open-access 12-lead ECG databases from their official repositories and place them under `data/`:

| Database | Official Download URL / DOI | Target Local Directory |
|---|---|---|
| **PTB-XL** (v1.0.3) | https://physionet.org/content/ptb-xl/1.0.3/ | `data/ptbxl/` (`wfdb/` + `ptbxl_database.csv` + `scp_statements.csv`) |
| **Chapman-Shaoxing & Ningbo** (v1.0.0) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/chapman/WFDBRecords/` |
| **CPSC 2018 & CPSC 2018 Extra** (v1.0.2) | https://physionet.org/content/challenge-2020/1.0.2/ | `data/challenge_2020/cpsc_2018/` and `data/challenge_2020/cpsc_2018_extra/` |
| **ZZU-ZUA 2026** | https://doi.org/10.6084/m9.figshare.31229326 | `data/zzu_critical_2026/` |
| **SPH** (External Validation Only) | https://doi.org/10.6084/m9.figshare.17912444 | `data/sph/records.tar.gz` and metadata CSV *(keep strictly excluded during training)* |

#### Step 2: Build Waveform Caches & Train the 5-Fold Models

With the harmonized 13-class cohort tables ready under `data/AfterPolish/`, generate the `0.05–150 Hz` physical-`mV` HDF5 waveform caches, construct the grouped 5-fold development splits (`n = 65,075`), train the models, and fit Platt calibration and multi-window operating thresholds:

```bash
# 1. Build unified 500 Hz, 0.05-150 Hz physical mV HDF5 caches (development cohorts)
python code/ecg13/build_waveform_cache.py

# 2. Build grouped 5-fold CV splits (patient_id for PTB-XL; 12-lead near-duplicate clusters for ID-less cohorts)
python code/ecg13/build_dev_splits.py

# 3. Train 5-fold SE-ResNet1D (primary 500 Hz model, Masked BCE pos_weight=1)
python code/ecg13/train_5fold.py \
  --arch se_resnet1d \
  --out_dir runs/se_resnet1d_5fold \
  --folds 0,1,2,3,4 \
  --epochs 30 --batch_size 128 --lr 1e-3 --weight_decay 1e-4 --patience 7 --seed 2026

# (Optional) Train 5-fold 100 Hz Inception1D benchmark comparator
python code/ecg13/train_5fold.py \
  --arch inception1d \
  --out_dir runs/inception1d_5fold \
  --folds 0,1,2,3,4 \
  --epochs 30 --batch_size 128 --lr 1e-3 --weight_decay 1e-4 --patience 7 --seed 2026

# 4. Fit OOF 2-parameter Platt calibration, evaluate PTB-XL Fold 10, and freeze multi-window thresholds
python code/ecg13/eval_oof_and_internal_test.py
python code/ecg13/run_d0_se_resnet_p2_thresholds.py

# 5. Validate the deterministic wfdb XQRS ventricular-rate / RR-interval module on development cohorts
python code/ecg13/hr_rr_rule_module.py
```

#### Step 3: Build the CaseBank Reference Index & Launch WebUI

Once the 5-fold out-of-fold multi-window probabilities (`runs/se_resnet1d_5fold/oof_probs_p2_65075x13.npy`), frozen thresholds, and development HDF5 caches are ready, generate the CaseBank reference index (`65,075` open-access development ECGs; zero external validation records included) and bundled PTB-XL Fold 10 demo cases:

```bash
# Generate CaseBank index (runs/casebank_retrieval/casebank_13class_index.npz)
# and open-access demo samples (runs/casebank_retrieval/demo_samples_ptbxl_f10.npz)
python code/ecg13/build_webui_assets.py

# Start the WebUI service (loads the 5-fold weights, frozen thresholds, and 65,075-case index)
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

At startup, the service loads `casebank_13class_index.npz`; whenever a user selects a similar reference ECG on the right-hand panel, the backend reads the corresponding 250 Hz waveform on demand from `data/AfterPolish/_cache/*.h5` for side-by-side comparison.

### Core API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health`, `/api/system_info` | Service status, active device, frozen thresholds, and CaseBank pool info |
| `GET` | `/api/demo_samples` | List 6 bundled open-access PTB-XL Fold 10 demo ECGs |
| `POST` | `/api/infer_demo` | Run 13-class hybrid inference + HR rules + CaseBank retrieval on a demo ECG |
| `POST` | `/api/infer_upload` | Auto-standardized upload & analysis for `.npy`/`.npz`/`.csv`/`.tsv`/`.mat` or WFDB `.hea`+`.dat` |
| `GET` | `/api/casebank_waveform/{pool_idx}` | On-demand 250 Hz 12-lead waveform retrieval for visual CaseBank comparison |

### Repository Structure

```text
.
├── code/
│   ├── ecg13/                          # Training, calibration, HR rules, CaseBank audit & index builders
│   │   ├── models.py                   # SE-ResNet1D (500 Hz) & Inception1D (100 Hz)
│   │   ├── hr_rr_rule_module.py        # Deterministic wfdb XQRS ventricular-rate & RR-interval module
│   │   ├── casebank_v2.py              # CaseBank v2 (Route 1+2 Fusion: penultimate PCA + median/outlier beat + CSLS)
│   │   ├── run_casebank_retrieval_audit.py
│   │   └── build_webui_assets.py
│   ├── service/                        # FastAPI service & bilingual clinical WebUI
│   │   ├── config.py
│   │   ├── adaptive_io.py              # Auto-detection of sampling rate, voltage unit, lead order & file format
│   │   ├── engine13.py                 # QC-1..4 -> 0.05–150 Hz filter -> 5-fold SE-ResNet1D (Protocol 2 + auto window capture) -> HR -> CaseBank
│   │   ├── capture_window_anomalies.py # Batch CLI to scan long ECGs & auto-capture abnormal / mean-diluted 10 s windows
│   │   ├── app.py
│   │   └── ui/                         # index.html, styles.css, app.js
│   └── tools/
│       └── sanitize_office_metadata.py
├── runs/                               # Frozen checkpoints, Platt params, thresholds & SHA-256 lock manifest
├── requirements.txt
└── README.md
```

### License & Archival

- **License**: GNU General Public License v3.0 (`GPL-3.0`)
- **Repository**: https://github.com/linnnn89/ECG-AI-webui-chinese
- **Zenodo Archive**: https://doi.org/10.5281/zenodo.20619230

---

<a id="简体中文"></a>

## 简体中文

> **临床安全与科研声明**：本仓库及本地 WebUI 仅供**医学科研与临床决策辅助探索**，不构成经批准的医疗器械，**不能替代临床医师独立判读**。本项目所有开发、内部测试、外部验证与示范数据均严格来自公开可获取的去标识化开源 12 导联心电图数据库，不包含任何医院私有病历或个人可识别信息。

### 项目简介

**CardioHybrid 13（v2.0）** 是一套面向多中心 12 导联静息心电图判读的开源分层混合框架与本地 WebUI，由 5 折 `SE-ResNet1D`（500 Hz）深度学习模型与确定性心率规则共同组成，主要针对跨院心电图建模中的三个常见难点设计：

1. **兼容全标注与部分标注队列，避免漏标被误作阴性**：将全标注数据库（`PTB-XL`、`Chapman-Shaoxing & Ningbo`、`CPSC 2018 Extra`）与部分标注数据库（`CPSC 2018`、`ZZU-ZUA 2026`）合并训练时，采用样本级 13 通道 **掩码二元交叉熵损失（Masked BCE，`pos_weight = 1`）** 配合每类双参数 Platt 概率校准，只对队列实际覆盖的诊断类别计算损失，防止未记录的心电诊断类别被强行当作阴性样本监督。
2. **将窦性心率/节律变异独立为确定性规则**：各医院对静息心率临界值及单纯窦性心动过缓、过速、心律不齐的标注习惯差异很大，因此不在神经网络中监督这三类标签，而是在模型推理后交由公开透明、支持各临床中心自行设定阈值的 **心室率与 RR 间期规则模块（基于 `wfdb` XQRS）** 处理。
3. **保留真实电压幅值与解盲前参数固化**：原始波形先按 IEC 60601-2-25 与 PhysioNet/CinC 2011 标准执行四项物理信号质控（**`QC-1` 至 `QC-4`**：依次检查导联完整与时长 `>= 10 s`、死导联或连续 `>= 2.0 s` 直线脱落、`>= 20 mV` 硬件饱和截幅、0.5 Hz 去基线后的极端伪差），通过后再做 `0.05–150 Hz` 零相位 Butterworth 诊断带通滤波；全程保留真实毫伏（`mV`）幅值，不做单条记录 Z-score 标准化，以免破坏 LVH 电压或 ST 段偏移等幅值判读依据。全部 30 项模型权重、校准参数、判定阈值与规则脚本均在外部验证集首次解盲前通过本地 SHA-256 校验清单固化留存。

### 13 分类多标签诊断体系

13 个独立二分类输出（多标签共存，禁止使用互斥 Softmax）：

`NORM`（正常心电图）· `MI`（心肌梗死）· `STTC`（ST-T 异常）· `LVH`（左心室肥厚）· `LBBB`（左束支传导阻滞）· `RBBB`（右束支传导阻滞）· `1AVB`（一度房室传导阻滞）· `2AVB`（二度房室传导阻滞）· `3AVB`（三度房室传导阻滞）· `WPW`（心室预激）· `AFIB_AFL`（心房颤动/扑动）· `PVC`（室性早搏）· `PAC`（房性早搏）

*（起搏心律、未成年 `<18 岁`、U 波异常及不明确房室传导阻滞编码均在 13 分类监督体系中明确排除。）*

### 六个开源多中心队列与盲法外部验证摘要

整合 6 个无地区限制的开源成人静息 12 导联心电图数据库（原始 `123,177` 条 → 经统一成人入排、起搏心律排除 `n = 1,482`、四项信号质控及跨队列去重核验后保留 `88,238` 条；`0` 处 SHA-256 碰撞，16.4 亿对跨队列波形核验 `0` 处高度相似重复）：

| 队列角色 | 数据库名称 | 保留例数 | 官方公开仓库 |
|---|---|---:|---|
| 开发集（5 折分组交叉验证） | **PTB-XL** (Folds 1–9) | 17,147 | https://physionet.org/content/ptb-xl/1.0.3/ |
| 开发集（5 折分组交叉验证） | **Chapman-Shaoxing & Ningbo** | 25,662 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ |
| 开发集（5 折分组交叉验证） | **CPSC 2018 Extra** | 3,274 | https://physionet.org/content/challenge-2020/1.0.2/ |
| 开发集（部分标注 Masked BCE） | **CPSC 2018** | 6,034 | https://physionet.org/content/challenge-2020/1.0.2/ |
| 开发集（部分标注 Masked BCE） | **ZZU-ZUA 2026** | 12,958 | https://doi.org/10.6084/m9.figshare.31229326 |
| 独立内部测试集（患者互斥） | **PTB-XL** (Official Fold 10) | 1,888 | https://physionet.org/content/ptb-xl/1.0.3/ |
| **盲法主外部验证集** | **SPH（山东省立医院）** | 21,275（主队列）<br>24,666（连续全人群队列） | https://doi.org/10.6084/m9.figshare.17912444 |

**SPH 盲法一次性解盲关键指标（`SE-ResNet1D` 5 折集成，500 Hz，真实 `mV` 幅值）：**
- **主要外部验证结果（SPH 主队列 `N = 21,275`）**：Macro-AUROC **0.9787**（95% CI, 0.9770–0.9804），Macro-AUPRC **0.7420**，逐例平均 F1 **0.8256**，显著优于同划分训练的 100 Hz `Inception1D` 对照模型（Macro-AUROC 0.9685，`Δ = +0.0102`，`p = 0.0005`）。
- **预设高特异度阈值外部适用性**：根据开发集折外预测（out-of-fold, OOF）在 `Specificity = 0.95` 处锁定的阈值直接用于 SPH，无需重新调参，12 类异常的实测特异度保持在 **0.950–0.989**。
- **长程记录多窗聚合增益（`>10 s`，`n = 5,857`）**：采用 50% 重叠的 10 秒滑窗聚合策略（间歇性异常 `2AVB`/`PVC`/`PAC` 取各窗最大概率、持续性表现取均值、`NORM` 取最小值，脚本中称 Protocol 2），相比仅取中心 10 秒窗，显著提升了间歇性早搏的判别效能（`PVC` ΔAUROC `+0.0322`，`p < 10⁻⁶`；`PAC` ΔAUROC `+0.0340`，`p = 6 × 10⁻⁶`）。
- **SPH 全人群安全性评估（`N = 24,666`）**：信号质控剔除率 **0.61%**（`151 / 24,666`），XQRS 心率检出成功率 **100.00%**；附加 `<60 / >100 bpm` 心率规则后，单纯窦性心律变异（`n = 2,699`）被误判为 `NORM` 的比例由 **40.90%** 降至 **22.08%**（窦性心动过缓 `30.71% → 1.81%`，窦性心动过速 `14.71% → 2.18%`），真 `NORM` 因心率规则被附加窦性心率提示（不再归为纯 `NORM`）的比例仅 **1.59%**（`211 / 13,290`）。

### WebUI 主要功能

- **医院标准 12 导联心电图纸（`3×4 + 10 秒 II 导联长节律条`）**：按 **`1 mm × 1 mm` 正方形毫米格** 绘制，横轴锁定 **`25 mm/s`**（1 大格 = `0.20 s`），纵轴锁定 **`10 mm/mV`**（2 大格 = `1.0 mV`），附带左侧 `1 mV / 0.2 s` 定标方波、2.5 s 导联切换短标线与 **250 Hz 峰值保留绘制**。
- **逐窗质控过滤、Protocol 2 分层聚合与逐窗异常自动抓取**：自动跳过存在严重伪差或饱和（`>= 20 mV`）的 10 秒子窗；严格按论文 Protocol 2 执行机理分层聚合（阵发性 `2AVB`/`PVC`/`PAC` 取各窗最大概率 `max`、9 类持续性异常取均值 `mean`、`NORM` 取 `min`），同时内置**单窗一过性异常自动抓取**——当某 10 秒子窗越过持续性类别阈值但被全长均值拉低未总触发时，界面自动弹窗并支持一键跳转定位该 10 秒异常窗；另附批量自动抓取脚本 `python -m code.service.capture_window_anomalies --input <文件或目录>`，可导出全部异常时间窗明细与 10 秒波形片段。
- **CaseBank v2 相似参考病例同比例对比**：索引仅包含 `65,075` 例开源开发集心电图（不含任何 SPH 外部验证样本），采用多粒度去枢纽化检索算法——融合 5 折 `SE-ResNet1D` 倒数第二层白化表征（320 维）与 100 Hz 12 导联中位心搏白化形态（128 维），先经局部缩放相似度（CSLS，`k = 10`）初筛 Top-200 候选，再按查询心电图最异常心搏的偏离度自适应加权异常心搏最大相似度（SVD-128）复排输出 Top-10；点击右侧表格任意行即可打开同比例（`25 mm/s · 10 mm/mV`）对比视图，支持 **当前心电图 vs. 参考病例** 的 `3×4 + 1` 总览及单导联同步放大核对。
- **多格式上传与自动标准化**：支持 `.npy`、`.npz`、`.csv`/`.tsv`/`.txt`、`.mat` 及 WFDB（`.hea` + `.dat`）；自动识别不同采样率（`Hz`）、幅值单位（`mV` / `uV` / `V`，通过抗尖峰分位数判断，避免将局部 `>= 20 mV` 硬件饱和误判为 `uV` 而漏过 `QC-3` 检查）、矩阵转置、单调时间列及乱序导联重排。

### 快速启动

```powershell
# 1. 创建并激活 Python 3.11 虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖（NVIDIA GPU 环境请先按 PyTorch 官网安装对应 CUDA 版本）
pip install -r requirements.txt

# 3. 启动 FastAPI 后端与中英文双语临床 WebUI
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

浏览器访问 `http://127.0.0.1:18013/ui/` 即可使用。

### 从零复现指南：开源数据库收集 → 模型训练 → 写入参考索引

#### 第一步：收集并摆放 6 个开源数据库

从以下官方公开仓库下载 6 个无地区限制的开源 12 导联心电图数据库，并按目录结构放置于 `data/` 下：

| 数据库 | 官方下载网址 / DOI | 本地目标目录 |
|---|---|---|
| **PTB-XL** (v1.0.3) | https://physionet.org/content/ptb-xl/1.0.3/ | `data/ptbxl/`（含 `wfdb/`、`ptbxl_database.csv`、`scp_statements.csv`） |
| **Chapman-Shaoxing & Ningbo** (v1.0.0) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/chapman/WFDBRecords/` |
| **CPSC 2018 与 CPSC 2018 Extra** (v1.0.2) | https://physionet.org/content/challenge-2020/1.0.2/ | `data/challenge_2020/cpsc_2018/` 与 `data/challenge_2020/cpsc_2018_extra/` |
| **ZZU-ZUA 2026** | https://doi.org/10.6084/m9.figshare.31229326 | `data/zzu_critical_2026/` |
| **SPH（仅用于盲法外部验证）** | https://doi.org/10.6084/m9.figshare.17912444 | `data/sph/records.tar.gz` 及元数据 CSV *（训练与调参阶段严禁触碰）* |

#### 第二步：构建预处理波形缓存与训练 5 折模型

在 `data/AfterPolish/` 下准备好清洗后的 13 分类队列标注表后，依次执行 `0.05–150 Hz` 真实毫伏波形缓存构建、5 折分组划分、模型训练、折外（OOF）Platt 概率校准及多窗阈值冻结：

```powershell
# 1. 构建统一 500 Hz、0.05–150 Hz 真实 mV 幅值 HDF5 波形缓存（开发集队列）
python code/ecg13/build_waveform_cache.py

# 2. 生成 5 折分组交叉验证划分（PTB-XL 按 patient_id；无 ID 队列按 12 导联高度相似波形聚类分组）
python code/ecg13/build_dev_splits.py

# 3. 训练主模型 5 折 SE-ResNet1D（500 Hz，样本级 Masked BCE，pos_weight=1）
python code/ecg13/train_5fold.py `
  --arch se_resnet1d `
  --out_dir runs/se_resnet1d_5fold `
  --folds 0,1,2,3,4 `
  --epochs 30 --batch_size 128 --lr 1e-3 --weight_decay 1e-4 --patience 7 --seed 2026

# （可选）训练 100 Hz Inception1D 对照模型
python code/ecg13/train_5fold.py `
  --arch inception1d `
  --out_dir runs/inception1d_5fold `
  --folds 0,1,2,3,4 `
  --epochs 30 --batch_size 128 --lr 1e-3 --weight_decay 1e-4 --patience 7 --seed 2026

# 4. 拟合开发集折外（OOF）双参数 Platt 校准、评估 PTB-XL Fold 10 内部测试集并锁定多窗阈值
python code/ecg13/eval_oof_and_internal_test.py
python code/ecg13/run_d0_se_resnet_p2_thresholds.py

# 5. 在开发集上验证确定性 wfdb XQRS 心室率 / RR 间期规则模块
python code/ecg13/hr_rr_rule_module.py
```

#### 第三步：生成 CaseBank 参考索引并启动 WebUI

完成第二步获得开发集 5 折折外多窗概率（`runs/se_resnet1d_5fold/oof_probs_p2_65075x13.npy`）、锁定阈值与开发集 HDF5 缓存后，运行索引构建脚本，将 `65,075` 例开源开发集心电图（不包含任何外部验证样本）写入 CaseBank 检索索引，同时导出 6 例 PTB-XL Fold 10 示范病例：

```powershell
# 生成 CaseBank 索引（runs/casebank_retrieval/casebank_13class_index.npz）
# 与开源示范样本（runs/casebank_retrieval/demo_samples_ptbxl_f10.npz）
python code/ecg13/build_webui_assets.py

# 启动 WebUI 服务（自动加载 5 折权重、锁定阈值与 65,075 例参考索引）
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

服务启动后会自动载入 `casebank_13class_index.npz`；用户在界面右侧点击任意相似参考病例时，后端按 `h5_indices` 从 `data/AfterPolish/_cache/*.h5` 实时读取对应 250 Hz 波形，在前端弹出同比例 12 导联对比图。

### 开源协议与归档

- **开源协议**：GNU General Public License v3.0（`GPL-3.0`）
- **GitHub 仓库**：https://github.com/linnnn89/ECG-AI-webui-chinese
- **Zenodo 归档**：https://doi.org/10.5281/zenodo.20619230
