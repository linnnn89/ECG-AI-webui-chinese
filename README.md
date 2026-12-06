# CardioHybrid 13

**A Hierarchical Hybrid 13-Class Multi-Label 12-Lead Electrocardiogram Interpretation Framework & Clinical Decision-Support WebUI (v2.0)**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.20619230-1682D4.svg)](https://doi.org/10.5281/zenodo.20619230)

[English](#english) | [简体中文](#简体中文)

---

<a id="english"></a>

## English

> **Clinical & Research Notice**: This repository and its local WebUI are intended strictly for **academic research and clinical decision-support exploration**. They are not a cleared medical device and must never replace independent interpretation by a qualified clinician. All development, internal test, external validation, and demo data are derived exclusively from publicly accessible, de-identified open-access 12-lead ECG databases.

### Overview

**CardioHybrid 13 (v2.0)** is an open-source, multi-center 12-lead resting electrocardiogram (ECG) interpretation framework designed to address three recurring methodological challenges in clinical ECG deep learning:

1. **Partial-Label False-Negative Supervision Bias**: Pools exhaustively coded cohorts with partial-label registries via sample-level 13-channel **Masked Binary Cross-Entropy (`pos_weight = 1`)** and per-class two-parameter Platt recalibration, preventing unobserved diagnoses from being coerced into negative labels.
2. **Cross-Center Sinus Rate/Rhythm Discordance**: Decouples isolated sinus bradycardia, sinus tachycardia, and sinus arrhythmia from neural supervision into a transparent, site-configurable deterministic **ventricular-rate and RR-interval post-processing module (`wfdb` XQRS)**.
3. **Diagnostic-Bandwidth Signal Fidelity & Pre-Unblinding Governance**: Enforces raw physical-voltage **IEC 60601-2-25 / PhysioNet CinC 2011 quality control (`QC-1` to `QC-4`)** prior to `0.05–150 Hz` zero-phase Butterworth diagnostic bandpass filtering (disabling per-record Z-score normalization). All 30 model, calibration, threshold, and rule artifacts were locked locally via a timestamped SHA-256 manifest prior to one-shot external unblinding.

### Target 13-Class Taxonomy

Independent non-mutually-exclusive binary outputs (never softmax):

`NORM` · `MI` · `STTC` · `LVH` · `LBBB` · `RBBB` · `1AVB` · `2AVB` · `3AVB` · `WPW` · `AFIB_AFL` · `PVC` · `PAC`

*(Paced rhythms, pediatric `<18 y` recordings, U-wave abnormalities, and ambiguous AV conduction codes are explicitly excluded from the 13-class supervised taxonomy.)*

### Open-Access Multi-Center Cohorts & Blinded External Validation

Six unrestricted open-access adult 12-lead ECG databases (`123,177` raw recordings → `88,238` retained after harmonized eligibility, mandatory paced-rhythm exclusion `n = 1,482`, `QC-1..4`, and cross-cohort anti-leakage verification with `0` exact SHA-256 collisions and `0` confirmed near-duplicates across `1.64B` pairs):

| Role | Database | Retained (`n`) | Official Public Repository |
|---|---|---:|---|
| Development (5-Fold Grouped CV) | **PTB-XL** (Folds 1–9) | 17,147 | https://physionet.org/content/ptb-xl/1.0.3/ |
| Development (5-Fold Grouped CV) | **Chapman-Shaoxing & Ningbo** | 25,662 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ |
| Development (5-Fold Grouped CV) | **CPSC 2018 Extra** | 3,274 | https://physionet.org/content/challenge-2020/1.0.2/ |
| Development (Partial-Label Masked BCE) | **CPSC 2018** | 6,034 | https://physionet.org/content/challenge-2020/1.0.2/ |
| Development (Partial-Label Masked BCE) | **ZZU-ZUA 2026** | 12,958 | https://doi.org/10.6084/m9.figshare.31229326 |
| Patient-Disjoint Internal Test | **PTB-XL** (Official Fold 10) | 1,888 | https://physionet.org/content/ptb-xl/1.0.3/ |
| **Blinded External Validation** | **SPH (Shandong Provincial Hospital)** | 21,275 (Primary)<br>24,666 (All-Comers) | https://doi.org/10.6084/m9.figshare.17912444 |

**Headline Blinded SPH External Validation Results (`SE-ResNet1D` 5-fold ensemble, 500 Hz, physical `mV`):**
- **Primary Endpoint (SPH Primary, `N = 21,275`)**: Macro-AUROC **0.9787** (95% CI, 0.9770–0.9804), Macro-AUPRC **0.7420**, sample-averaged F1 **0.8256**, outperforming a 100 Hz `Inception1D` benchmark trained on identical splits (Macro-AUROC 0.9685, `Δ = +0.0102`, `p = 0.0005`).
- **Frozen High-Specificity Transfer**: OOF-frozen `Specificity = 0.95` thresholds maintained empirical specificities of **0.950–0.989** across all 12 abnormal classes on SPH without site retuning.
- **Extended-Strip Multi-Window Gain (`>10 s`, `n = 5,857`)**: Pre-specified Protocol 2 improved paroxysmal premature beat detection over centered 10 s inference (`PVC` ΔAUROC `+0.0322`, `p < 10⁻⁶`; `PAC` ΔAUROC `+0.0340`, `p = 6 × 10⁻⁶`).
- **SPH All-Comers Clinical Safety (`N = 24,666`)**: Physical QC rejection rate **0.61%** (`151 / 24,666`); `wfdb` XQRS ventricular-rate detection **100.00%**; appending the locked `<60 / >100 bpm` rule reduced `NORM` false positives among pure sinus rate/rhythm variants (`n = 2,699`) from **40.90% to 22.08%** (sinus bradycardia `30.71% → 1.81%`; sinus tachycardia `14.71% → 2.18%`) at a **1.59%** true-`NORM` override cost (`211 / 13,290`).

### Clinical WebUI Highlights

- **Hospital-Standard 12-Lead ECG Paper (`3×4 + 10 s Lead II Rhythm Strip`)**: True square `1 mm × 1 mm` millimeter grid locked to **`25 mm/s` horizontal** (`1 major square = 0.20 s`) and **`10 mm/mV` vertical** (`2 major squares = 1.0 mV`), with standard `1 mV / 0.2 s` calibration pulses, 2.5 s lead-switch tick marks, and **250 Hz peak-preserving rendering**.
- **Time-MAX + Per-Window `QC-1..4` Peak Filtering & Full-Length Drag-Pan**: Automatically rejects artifact/saturated sub-windows, focuses long recordings (`>10 s`) on the peak abnormal window, and supports smooth horizontal mouse/touch drag-panning and timeline scrubbing across the full recording.
- **CaseBank Side-by-Side Visual ECG Comparison**: Retrieves Top-10 nearest open-access reference ECGs (`65,075` development pool; zero SPH records indexed) via a 91-dimensional pure-vector index. Clicking any reference case opens a matched-scale (`25 mm/s · 10 mm/mV`) visual comparison modal showing the **current ECG vs. selected CaseBank reference ECG** in both `3×4 + 1` grid and synchronized single-lead zoom modes.
- **Adaptive Multi-Format Ingestion**: Automatically adapts `.npy`, `.npz`, `.csv`/`.tsv`/`.txt`, `.mat`, and WFDB (`.hea` + `.dat`) uploads across heterogeneous sampling rates (`Hz`), amplitude units (`mV` / `uV` / `V`, spike-robust so localized `≥20 mV` saturation still triggers `QC-3`), transposed shapes, monotonic time columns, and non-standard lead orderings.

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

### Reproducing from Scratch: Data Collection → Training → Populating CaseBank

#### Step 1: Download & Organize the Open-Access Databases

Download the six unrestricted open-access 12-lead ECG databases from their official repositories and place them under `data/`:

| Database | Official Download URL / DOI | Target Local Directory |
|---|---|---|
| **PTB-XL** (v1.0.3) | https://physionet.org/content/ptb-xl/1.0.3/ | `data/ptbxl/` (`wfdb/` + `ptbxl_database.csv` + `scp_statements.csv`) |
| **Chapman-Shaoxing & Ningbo** (v1.0.0) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/chapman/WFDBRecords/` |
| **CPSC 2018 & CPSC 2018 Extra** (v1.0.2) | https://physionet.org/content/challenge-2020/1.0.2/ | `data/challenge_2020/cpsc_2018/` and `data/challenge_2020/cpsc_2018_extra/` |
| **ZZU-ZUA 2026** | https://doi.org/10.6084/m9.figshare.31229326 | `data/zzu_critical_2026/` |
| **SPH** (External Validation Only) | https://doi.org/10.6084/m9.figshare.17912444 | `data/sph/records.tar.gz` and metadata CSV *(keep strictly blinded during training)* |

#### Step 2: Build Harmonized Waveform Caches & Train the 5-Fold Models

After preparing the cleaned 13-class cohort tables under `data/AfterPolish/`, build the `0.05–150 Hz` physical-`mV` HDF5 waveform caches, construct the grouped 5-fold development splits (`n = 65,075`), train the 5-fold ensembles, and freeze Platt calibration + Protocol 2 operating thresholds:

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

# 4. Fit OOF 2-parameter Platt recalibration, evaluate PTB-XL Fold 10, and freeze Protocol 2 thresholds
python code/ecg13/eval_oof_and_internal_test.py
python code/ecg13/run_d0_se_resnet_p2_thresholds.py

# 5. Validate deterministic wfdb XQRS ventricular-rate / RR-interval module on development cohorts
python code/ecg13/hr_rr_rule_module.py
```

#### Step 3: Populate the 13-Class CaseBank Reference Index & Launch WebUI

Once the 5-fold OOF Protocol 2 probabilities (`runs/se_resnet1d_5fold/oof_probs_p2_65075x13.npy`), frozen thresholds, and development HDF5 caches are ready, build the compact 91-dimensional CaseBank vector index (`65,075` open-access development ECGs; **zero external validation records indexed**) and bundled PTB-XL Fold 10 demo samples:

```bash
# Build CaseBank index (runs/casebank_retrieval/casebank_13class_index.npz)
# and open-access demo samples (runs/casebank_retrieval/demo_samples_ptbxl_f10.npz)
python code/ecg13/build_webui_assets.py

# Start the WebUI service (automatically loads the 5-fold ensemble + 65,075 CaseBank index)
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

The WebUI automatically loads `casebank_13class_index.npz` at startup and reads 250 Hz reference waveforms on demand from `data/AfterPolish/_cache/*.h5` whenever a user clicks a CaseBank neighbor row for side-by-side ECG comparison.

### Core API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health`, `/api/system_info` | Service status, active device, frozen thresholds, and CaseBank pool info |
| `GET` | `/api/demo_samples` | List 6 bundled open-access PTB-XL Fold 10 demo ECGs |
| `POST` | `/api/infer_demo` | Run 13-class hybrid inference + HR rules + CaseBank retrieval on a demo ECG |
| `POST` | `/api/infer_upload` | Adaptive upload & analysis for `.npy`/`.npz`/`.csv`/`.tsv`/`.mat` or WFDB `.hea`+`.dat` |
| `GET` | `/api/casebank_waveform/{pool_idx}` | On-demand 250 Hz 12-lead waveform retrieval for visual CaseBank comparison |

### Repository Structure

```text
.
├── code/
│   ├── ecg13/                          # Training, calibration, HR rules, CaseBank audit & asset builders
│   │   ├── models.py                   # SE-ResNet1D (500 Hz) & Inception1D (100 Hz)
│   │   ├── hr_rr_rule_module.py        # Deterministic wfdb XQRS ventricular-rate & RR-interval module
│   │   ├── run_casebank_retrieval_audit.py
│   │   └── build_webui_assets.py
│   ├── service/                        # FastAPI service & bilingual clinical WebUI
│   │   ├── config.py
│   │   ├── adaptive_io.py              # Adaptive Hz / unit / lead-order / multi-format ingestion
│   │   ├── engine13.py                 # QC-1..4 -> 0.05–150 Hz filter -> 5-fold SE-ResNet1D -> HR -> CaseBank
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

**CardioHybrid 13（v2.0）** 是一套面向多中心 12 导联静息心电图判读的开源分层混合（Hierarchical Hybrid）框架，系统性解决跨院深度学习部署中的三类关键难题：

1. **部分标注队列的静默假阴性偏倚**：通过样本级 13 通道 **掩码二元交叉熵损失（Masked BCE，`pos_weight = 1`）** 与每类双参数 Platt 概率校准，安全融合全标注队列与部分标注队列，避免将未观察类别强行当作阴性监督。
2. **窦性心率/节律变异的跨中心编码不一致**：将单纯窦性心动过缓、窦性心动过速与窦性心律不齐从神经网络监督中解耦，交由透明、支持站点配置的确定性 **心室率 / RR 间期后处理规则模块（`wfdb` XQRS）** 独立处理。
3. **诊断级物理信号保真与解盲前锁定治理**：在原始物理毫伏（`mV`）波形上先执行 **IEC 60601-2-25 / PhysioNet CinC 2011 四级质控（`QC-1` 至 `QC-4`）**，再执行 `0.05–150 Hz` 零相位 Butterworth 诊断级带通滤波（禁用逐记录 Z-score 归一化）。全部 30 项模型权重、校准参数、工作点阈值与规则脚本均在外部验证集一次性解盲前通过本地时间戳 SHA-256 清单永久锁定。

### 13 分类多标签诊断体系

13 个独立二分类输出（非互斥，禁止 Softmax）：

`NORM`（正常心电图）· `MI`（心肌梗死）· `STTC`（ST-T 异常）· `LVH`（左心室肥厚）· `LBBB`（左束支传导阻滞）· `RBBB`（右束支传导阻滞）· `1AVB`（一度房室传导阻滞）· `2AVB`（二度房室传导阻滞）· `3AVB`（三度房室传导阻滞）· `WPW`（心室预激）· `AFIB_AFL`（心房颤动/扑动）· `PVC`（室性早搏）· `PAC`（房性早搏）

*（起搏心律、未成年 `<18 岁`、U 波异常及不明确房室传导阻滞编码均在 13 分类监督体系中明确排除。）*

### 六个开源多中心队列与盲法外部验证摘要

整合 6 个无地区限制的开源成人静息 12 导联心电图数据库（原始 `123,177` 条 → 经统一成人入排、强制起搏心律排除 `n = 1,482`、四级信号质控及跨队列防泄漏核验后保留 `88,238` 条；`0` 处 SHA-256 碰撞，16.4 亿对跨队列波形核验 `0` 处确认近重复）：

| 队列角色 | 数据库名称 | 保留例数 | 官方公开仓库 |
|---|---|---:|---|
| 开发集（5 折分组交叉验证） | **PTB-XL** (Folds 1–9) | 17,147 | https://physionet.org/content/ptb-xl/1.0.3/ |
| 开发集（5 折分组交叉验证） | **Chapman-Shaoxing & Ningbo** | 25,662 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ |
| 开发集（5 折分组交叉验证） | **CPSC 2018 Extra** | 3,274 | https://physionet.org/content/challenge-2020/1.0.2/ |
| 开发集（部分标注 Masked BCE） | **CPSC 2018** | 6,034 | https://physionet.org/content/challenge-2020/1.0.2/ |
| 开发集（部分标注 Masked BCE） | **ZZU-ZUA 2026** | 12,958 | https://doi.org/10.6084/m9.figshare.31229326 |
| 独立内部测试集（患者互斥） | **PTB-XL** (Official Fold 10) | 1,888 | https://physionet.org/content/ptb-xl/1.0.3/ |
| **盲法主外部验证集** | **SPH（山东省立医院）** | 21,275（主队列）<br>24,666（全人群安全性） | https://doi.org/10.6084/m9.figshare.17912444 |

**SPH 盲法一次性解盲关键指标（`SE-ResNet1D` 5 折集成，500 Hz，物理 `mV`）：**
- **主终点（SPH 主队列 `N = 21,275`）**：Macro-AUROC **0.9787**（95% CI, 0.9770–0.9804），Macro-AUPRC **0.7420**，样本平均 F1 **0.8256**，显著优于同划分训练的 100 Hz `Inception1D` 对照模型（Macro-AUROC 0.9685，`Δ = +0.0102`，`p = 0.0005`）。
- **高特异度阈值跨院迁移**：开发集 OOF 冻结的 `Specificity = 0.95` 阈值直接迁移至 SPH，全部 12 类异常实测特异度保持在 **0.950–0.989**。
- **长程记录多窗增益（`>10 s`，`n = 5,857`）**：预锁定 Protocol 2 显著提升阵发性早搏检出（`PVC` ΔAUROC `+0.0322`，`p < 10⁻⁶`；`PAC` ΔAUROC `+0.0340`，`p = 6 × 10⁻⁶`）。
- **SPH 全人群安全性（`N = 24,666`）**：物理质控拒诊率 **0.61%**（`151 / 24,666`），XQRS 心率检出成功率 **100.00%**；附加 `<60 / >100 bpm` 确定性心率规则后，单纯窦性心律变异（`n = 2,699`）被误判为 `NORM` 的比例由 **40.90%** 降至 **22.08%**（窦性心动过缓 `30.71% → 1.81%`，窦性心动过速 `14.71% → 2.18%`），真 `NORM` 覆写代价仅 **1.59%**（`211 / 13,290`）。

### 临床级 WebUI 核心特性

- **医院标准 12 导联心电图纸（`3×4 + 10 秒 II 导联长节律条`）**：严格按 **`1 mm × 1 mm` 正方形毫米格** 绘制，横轴精确锁定 **`25 mm/s`**（1 大格 = `0.20 s`），纵轴精确锁定 **`10 mm/mV`**（2 大格 = `1.0 mV`），配备左侧 `1 mV / 0.2 s` 定标方波、2.5 s 导联切换短标线与 **250 Hz 保峰渲染**。
- **时间 MAX + 逐窗 `QC-1..4` 异常峰值过滤与全长自由拖拉**：自动剔除伪差/饱和子窗，长程心电图（`>10 s`）自动聚焦至异常时间 MAX 峰值窗，并支持鼠标/触屏**自由左右拖拉漫游全长**与时间轴滑块定位。
- **CaseBank 相似病例双图直观对比**：基于 65,075 例开源开发集（零外部验证样本入库）的 91 维纯向量检索；点击右侧 Top-10 表格任意病例行，即可弹出同比例（`25 mm/s · 10 mm/mV`）的 **「当前心电图 vs. 参考病例心电图」直观对比弹窗**，支持 `3×4 + 1` 总览与单导联同步精查。
- **多格式自适应上传**：支持 `.npy`、`.npz`、`.csv`/`.tsv`/`.txt`、`.mat` 及 WFDB（`.hea` + `.dat`）；自动适配不同采样率（`Hz`）、幅值单位（`mV` / `uV` / `V`，采用抗尖峰稳健分位数判断，不会将 ≥20 mV 硬件饱和误判为 `uV` 而绕过 `QC-3`）、矩阵转置、单调时间列及乱序导联自动重排。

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

### 从零复现指南：开源数据库收集 → 模型训练 → 填入 CaseBank

#### 第一步：收集并摆放 6 个开源数据库

从以下官方公开仓库下载 6 个无地区限制的开源 12 导联心电图数据库，并按目录结构放置于 `data/` 下：

| 数据库 | 官方下载网址 / DOI | 本地目标目录 |
|---|---|---|
| **PTB-XL** (v1.0.3) | https://physionet.org/content/ptb-xl/1.0.3/ | `data/ptbxl/`（含 `wfdb/`、`ptbxl_database.csv`、`scp_statements.csv`） |
| **Chapman-Shaoxing & Ningbo** (v1.0.0) | https://physionet.org/content/ecg-arrhythmia/1.0.0/ | `data/chapman/WFDBRecords/` |
| **CPSC 2018 与 CPSC 2018 Extra** (v1.0.2) | https://physionet.org/content/challenge-2020/1.0.2/ | `data/challenge_2020/cpsc_2018/` 与 `data/challenge_2020/cpsc_2018_extra/` |
| **ZZU-ZUA 2026** | https://doi.org/10.6084/m9.figshare.31229326 | `data/zzu_critical_2026/` |
| **SPH（仅用于盲法外部验证）** | https://doi.org/10.6084/m9.figshare.17912444 | `data/sph/records.tar.gz` 及元数据 CSV *（训练与调参阶段严禁触碰）* |

#### 第二步：构建物理波形缓存与训练 5 折模型

在 `data/AfterPolish/` 下准备好清洗后的 13 分类队列标注表后，依次执行物理毫伏波形缓存构建、5 折分组划分、模型训练及 OOF Platt 校准与 Protocol 2 阈值冻结：

```powershell
# 1. 构建统一 500 Hz、0.05–150 Hz 物理 mV HDF5 波形缓存（开发集队列）
python code/ecg13/build_waveform_cache.py

# 2. 生成 5 折分组交叉验证划分（PTB-XL 按 patient_id；无 ID 队列按 12 导联近重复聚类分组）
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

# 4. 拟合开发集 OOF 双参数 Platt 校准、评估 PTB-XL Fold 10 内部测试集并冻结 Protocol 2 阈值
python code/ecg13/eval_oof_and_internal_test.py
python code/ecg13/run_d0_se_resnet_p2_thresholds.py

# 5. 在开发集上验证确定性 wfdb XQRS 心室率 / RR 间期规则模块
python code/ecg13/hr_rr_rule_module.py
```

#### 第三步：构建并填入 CaseBank 参考库 + 启动 WebUI

完成第二步获得开发集 5 折 OOF 概率（`runs/se_resnet1d_5fold/oof_probs_p2_65075x13.npy`）、冻结阈值与开发集 HDF5 缓存后，运行资产构建脚本，将 **65,075 例开源开发集心电图**（**严格零外部验证样本入库**）编码为 91 维纯向量并写入 CaseBank 紧凑索引，同时导出 6 例 PTB-XL Fold 10 示范病例：

```powershell
# 生成 CaseBank 索引（runs/casebank_retrieval/casebank_13class_index.npz）
# 与开源示范样本（runs/casebank_retrieval/demo_samples_ptbxl_f10.npz）
python code/ecg13/build_webui_assets.py

# 启动 WebUI 服务（自动加载 5 折权重、冻结阈值与 65,075 例 CaseBank 参考库）
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013
```

服务启动后会自动载入 `casebank_13class_index.npz`；用户在界面右侧点击任意 CaseBank 相似病例时，后端会按 `h5_indices` 毫秒级从 `data/AfterPolish/_cache/*.h5` 按需读取 250 Hz 物理波形，在前端弹出同比例 12 导联直观对比图。

### 开源协议与归档

- **开源协议**：GNU General Public License v3.0（`GPL-3.0`）
- **GitHub 仓库**：https://github.com/linnnn89/ECG-AI-webui-chinese
- **Zenodo 归档**：https://doi.org/10.5281/zenodo.20619230
