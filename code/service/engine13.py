# -*- coding: utf-8 -*-
"""
engine13.py
Frozen 13-Class Hierarchical Hybrid ECG Inference Engine:
  1. Standardized 0.05-150 Hz zero-phase Butterworth diagnostic filtering (physical mV; no Z-score)
  2. IEC 60601-2-25 / PhysioNet CinC 2011 physical waveform QC (QC-1 to QC-4)
  3. 5-fold SE-ResNet1D ensemble + per-class 2-parameter Platt recalibration + Protocol 2
     mechanism-specific multi-window aggregation (max: 2AVB/PVC/PAC, mean: 9 sustained, min: NORM)
  4. Standalone deterministic ventricular-rate / RR-interval post-processing (wfdb XQRS)
  5. Stage 2 CaseBank v2 multi-granularity hubness-corrected retrieval (5-fold penultimate
     PCA-64 + 100 Hz median-beat PCA-128 + CSLS Top-200 + adaptive outlier-beat SVD-128 MaxSim)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.special import expit

from .adaptive_io import infer_unit_spike_robust
from .config import (
    CASEBANK_COHORT_H5_MAP,
    CASEBANK_INDEX_NPZ,
    DEMO_SAMPLES_NPZ,
    PLATT_CALIBRATION_JSON,
    PROTOCOL2_THRESHOLDS_JSON,
    ROOT,
    SE_RESNET1D_DIR,
    TARGET_FS,
    TARGET_LEN,
)

if os.path.join(ROOT, "code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "code"))

from ecg13.casebank_v2 import (
    dequantize_int8,
    search_route12_single_cpu,
    transform_query_from_index,
)
from ecg13.hr_rr_rule_module import measure_hr_rr_12lead
from ecg13.models import SEResNet1D

CLASSES_13: List[str] = [
    "NORM", "MI", "STTC", "LVH", "LBBB", "RBBB",
    "1AVB", "2AVB", "3AVB", "WPW", "AFIB_AFL", "PVC", "PAC",
]
LEADS_12: List[str] = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PAROXYSMAL_CLASSES = {"2AVB", "PVC", "PAC"}
SUSTAINED_CLASSES = {"MI", "STTC", "LVH", "LBBB", "RBBB", "1AVB", "3AVB", "WPW", "AFIB_AFL"}

CLASS_NAMES = {
    "NORM": {"en": "Normal ECG", "zh": "正常心电图", "group": "normal"},
    "MI": {"en": "Myocardial infarction", "zh": "心肌梗死", "group": "ischemia"},
    "STTC": {"en": "ST–T wave abnormality", "zh": "ST-T 异常", "group": "ischemia"},
    "LVH": {"en": "Left ventricular hypertrophy", "zh": "左心室肥厚", "group": "structural"},
    "LBBB": {"en": "Left bundle branch block", "zh": "左束支传导阻滞", "group": "conduction"},
    "RBBB": {"en": "Right bundle branch block", "zh": "右束支传导阻滞", "group": "conduction"},
    "1AVB": {"en": "First-degree AV block", "zh": "一度房室传导阻滞", "group": "conduction"},
    "2AVB": {"en": "Second-degree AV block", "zh": "二度房室传导阻滞", "group": "conduction"},
    "3AVB": {"en": "Third-degree AV block", "zh": "三度房室传导阻滞", "group": "conduction"},
    "WPW": {"en": "Ventricular pre-excitation (WPW)", "zh": "心室预激（WPW）", "group": "conduction"},
    "AFIB_AFL": {"en": "Atrial fibrillation / flutter", "zh": "心房颤动 / 扑动", "group": "arrhythmia"},
    "PVC": {"en": "Premature ventricular contraction", "zh": "室性早搏（PVC）", "group": "arrhythmia"},
    "PAC": {"en": "Premature atrial contraction", "zh": "房性早搏（PAC）", "group": "arrhythmia"},
    "UNKNOWN": {"en": "Indeterminate / manual review", "zh": "结果不确定，建议人工复核", "group": "indeterminate"},
    "QC_REJECTED": {"en": "Signal QC rejected — manual review required", "zh": "波形质控拒诊，禁止自动判读", "group": "indeterminate"},
}

OOS_NAMES = {
    "SINUS_BRADY": {"en": "Sinus bradycardia", "zh": "窦性心动过缓"},
    "SINUS_TACHY": {"en": "Sinus tachycardia", "zh": "窦性心动过速"},
    "SINUS_ARRHYTHMIA": {"en": "Sinus arrhythmia", "zh": "窦性心律不齐"},
    "FASCICULAR_BLOCK": {"en": "Fascicular block (LAFB/LPFB)", "zh": "分支阻滞"},
    "AXIS_DEVIATION": {"en": "Axis deviation", "zh": "电轴偏移"},
    "LOW_VOLTAGE": {"en": "Low QRS voltage", "zh": "QRS 低电压"},
    "QT_PROLONGATION": {"en": "QT prolongation", "zh": "QT 间期延长"},
    "EARLY_REPOL": {"en": "Early repolarization", "zh": "早期复极"},
    "JUNCTIONAL_RHYTHM": {"en": "Junctional rhythm", "zh": "交界性心律"},
    "ATRIAL_ENLARGEMENT": {"en": "Atrial enlargement", "zh": "心房扩大"},
    "IVCD": {"en": "Nonspecific IVCD", "zh": "非特异性室内传导延迟"},
}

_SOS_DIAG = butter(2, [0.05, 150.0], btype="bandpass", fs=TARGET_FS, output="sos")
_SOS_HP05 = butter(2, 0.5, btype="highpass", fs=TARGET_FS, output="sos")


def check_signal_qc_mv(sig_12x5000: np.ndarray) -> Dict:
    """Strict IEC 60601-2-25 / CinC 2011 QC-1 to QC-4 on a 10 s [12, 5000] physical mV window."""
    if sig_12x5000.ndim != 2 or sig_12x5000.shape[0] != 12 or sig_12x5000.shape[1] < TARGET_LEN:
        return {"passed": False, "code": "QC-1", "reason_en": "Invalid lead count or length < 10 s", "reason_zh": "导联数异常或时长不足 10 秒"}
    if not np.all(np.isfinite(sig_12x5000)):
        return {"passed": False, "code": "QC-1", "reason_en": "Non-finite NaN/Inf samples detected", "reason_zh": "检测到 NaN/Inf 无效采样点"}

    x = sig_12x5000[:, :TARGET_LEN].astype(np.float64, copy=False)
    # QC-2: dead lead or >=2.0 s flatline (<1e-6 mV)
    if np.any(x.std(axis=1) < 1e-6):
        return {"passed": False, "code": "QC-2", "reason_en": "Dead lead detected (near-zero dispersion)", "reason_zh": "检测到死导联（全段无波动）"}
    diffs = np.abs(np.diff(x, axis=1)) < 1e-6
    for ch in range(12):
        if diffs[ch].sum() >= 1000:
            # Check contiguous run >= 1000 samples (2.0 s at 500 Hz)
            padded = np.concatenate(([False], diffs[ch], [False]))
            starts = np.where(padded[1:] & ~padded[:-1])[0]
            ends = np.where(~padded[1:] & padded[:-1])[0]
            if len(starts) > 0 and int((ends - starts).max()) >= 1000:
                return {"passed": False, "code": "QC-2", "reason_en": "Contiguous >=2.0 s flatline disconnection", "reason_zh": "检测到连续 ≥2.0 秒导联脱落直线"}

    # QC-3: hardware ADC saturation >= 20 mV
    max_abs = float(np.max(np.abs(x)))
    if max_abs >= 20.0:
        return {"passed": False, "code": "QC-3", "reason_en": f"Raw amplitude saturation ({max_abs:.1f} mV >= 20 mV)", "reason_zh": f"硬件幅值饱和（{max_abs:.1f} mV ≥ 20 mV）"}

    # QC-4: post-0.5 Hz detrending extreme artifact
    x_hp = sosfiltfilt(_SOS_HP05, x - x.mean(axis=1, keepdims=True), axis=1, padtype="odd", padlen=min(1500, x.shape[1] - 2))
    hp_max = float(np.max(np.abs(x_hp)))
    hp_mean_std = float(np.mean(x_hp.std(axis=1)))
    if hp_max > 10.0 or hp_mean_std > 1.0:
        return {
            "passed": False,
            "code": "QC-4",
            "reason_en": f"Extreme artifact after 0.5 Hz detrending (max {hp_max:.2f} mV, mean std {hp_mean_std:.2f} mV)",
            "reason_zh": f"去基线后存在极端伪差（峰值 {hp_max:.2f} mV，均标准差 {hp_mean_std:.2f} mV）",
        }

    return {
        "passed": True,
        "code": "PASS",
        "max_abs_mv": round(max_abs, 3),
        "hp_mean_std_mv": round(hp_mean_std, 4),
        "reason_en": "Passed IEC 60601-2-25 / CinC 2011 QC-1..4",
        "reason_zh": "通过 IEC 60601-2-25 / CinC 2011 全部四级波形质控",
    }


def harmonize_raw_to_500hz_mv(
    raw: np.ndarray,
    fs_hz: float = 500.0,
    unit: str = "auto",
    allow_sparse_nan_fill: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """
    Stage A (pre-QC): harmonize orientation to [12, L], physical mV unit, and 500 Hz sampling
    WITHOUT diagnostic bandpass filtering or silent short-signal padding so QC-1..4 evaluate
    raw physical integrity faithfully (IEC 60601-2-25 / CinC 2011).
    """
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D ECG array, got shape {x.shape}")
    if x.shape[0] != 12 and x.shape[1] == 12:
        x = x.T
    if x.shape[0] != 12:
        raise ValueError(f"Expected 12 leads, got shape {x.shape}")

    has_nonfinite = not np.all(np.isfinite(x))
    if has_nonfinite:
        if allow_sparse_nan_fill and np.isfinite(x).mean() >= 0.95:
            for c in range(12):
                fin = np.isfinite(x[c])
                if fin.any():
                    x[c, ~fin] = float(np.median(x[c, fin]))
                else:
                    x[c, :] = 0.0
            has_nonfinite = False
        else:
            return x.astype(np.float32), {
                "unit_detected": unit,
                "resampled": False,
                "duration_s": round(x.shape[1] / max(fs_hz, 1.0), 2),
                "n_samples": int(x.shape[1]),
            }

    # Unit harmonization (spike-robust in auto mode so localized >=20 mV saturation still hits QC-3)
    unit_used = unit
    if unit == "uV":
        x = x / 1000.0
    elif unit == "V":
        x = x * 1000.0
    elif unit == "auto":
        u_name, scale, u_reason = infer_unit_spike_robust(x)
        x = x * scale
        unit_used = u_reason

    # Resample to 500 Hz if needed
    resampled = False
    if abs(fs_hz - TARGET_FS) > 1e-3:
        up = int(round(TARGET_FS))
        down = int(round(fs_hz))
        x = resample_poly(x, up, down, axis=1)
        resampled = True

    return x.astype(np.float32), {
        "unit_detected": unit_used,
        "resampled": resampled,
        "duration_s": round(x.shape[1] / TARGET_FS, 2),
        "n_samples": int(x.shape[1]),
    }


def apply_diagnostic_bandpass_mv(raw_mv_500hz: np.ndarray, already_filtered: bool = False) -> np.ndarray:
    """Stage C (post-QC): full-record per-lead demean + 0.05-150 Hz zero-phase Butterworth sosfiltfilt."""
    x = np.asarray(raw_mv_500hz, dtype=np.float64)
    if already_filtered or not np.all(np.isfinite(x)) or x.shape[1] < 16:
        return x.astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    padlen = min(1500, x.shape[1] - 2)
    x = sosfiltfilt(_SOS_DIAG, x, axis=1, padtype="odd", padlen=padlen)
    return x.astype(np.float32)


def compute_65_waveform_features(sig_12x5000: np.ndarray) -> np.ndarray:
    x = sig_12x5000[:, :TARGET_LEN].astype(np.float64, copy=False)
    m = x.mean(axis=1)
    s = x.std(axis=1)
    mn = x.min(axis=1)
    mx = x.max(axis=1)
    msq = (x * x).mean(axis=1)
    g = np.array([x.mean(), x.std(), x.min(), x.max(), (x * x).mean()], dtype=np.float64)
    return np.concatenate([m, s, mn, mx, msq, g], axis=0).astype(np.float32)


class HybridECG13Engine:
    def __init__(self) -> None:
        forced_dev = os.environ.get("ECG_DEVICE", "").strip().lower()
        if forced_dev in ("cpu", "cuda"):
            self.device = torch.device(forced_dev if (forced_dev == "cpu" or torch.cuda.is_available()) else "cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: List[SEResNet1D] = []
        self.platt_a = np.ones(13, dtype=np.float64)
        self.platt_b = np.zeros(13, dtype=np.float64)
        self.thresholds: Dict[str, Dict[str, float]] = {"f1": {}, "spec90": {}, "spec95": {}}
        self.cb_loaded = False
        self.cb_data: Dict = {}
        self.demos: List[Dict] = []
        self.demo_signals: Dict[str, np.ndarray] = {}

        self._load_models_and_calibration()
        self._load_casebank()
        self._load_demos()

    def _load_models_and_calibration(self) -> None:
        with open(PLATT_CALIBRATION_JSON, "r", encoding="utf-8") as fp:
            platt = json.load(fp)
        with open(PROTOCOL2_THRESHOLDS_JSON, "r", encoding="utf-8") as fp:
            p2 = json.load(fp)

        for i, c in enumerate(CLASSES_13):
            self.platt_a[i] = float(platt["platt_params"][c]["a"])
            self.platt_b[i] = float(platt["platt_params"][c]["b"])
            t_dict = p2["thresholds_protocol2"][c]
            self.thresholds["f1"][c] = float(t_dict["thr_f1"])
            self.thresholds["spec90"][c] = float(t_dict["thr_spec90"])
            self.thresholds["spec95"][c] = float(t_dict["thr_spec95"])

        for fold in range(5):
            ckpt_path = os.path.join(SE_RESNET1D_DIR, f"fold_{fold}_best.pt")
            model = SEResNet1D(in_channels=12, num_classes=13)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.models.append(model)

    def _load_casebank(self) -> None:
        if not os.path.exists(CASEBANK_INDEX_NPZ):
            return
        d = np.load(CASEBANK_INDEX_NPZ, allow_pickle=True)
        schema = str(d["schema_version"].item()) if "schema_version" in d else "legacy_v1_91d"
        common = {
            "schema_version": schema,
            "y13": d["y13"],
            "record_ids": d["record_ids"],
            "cohorts": d["cohorts"],
            "h5_indices": d["h5_indices"].astype(np.int32) if "h5_indices" in d else None,
            "ages": d["ages"],
            "genders": d["genders"],
            "labels_str": d["labels_str"],
            "oos_str": d["oos_str"],
        }
        if schema == "casebank_v2_route12":
            self.cb_data = {
                **common,
                "pen_mu": d["pen_mu"].astype(np.float32),
                "pen_w": d["pen_w"].astype(np.float32),
                "med_mu": d["med_mu"].astype(np.float32),
                "med_w": d["med_w"].astype(np.float32),
                "beat_u128": d["beat_u128"].astype(np.float32),
                "ref_r1": dequantize_int8(d["ref_r1_q"], d["ref_r1_s"], l2_norm=True),
                "ref_r_t": d["ref_r_t"].astype(np.float32),
                "ref_med128": dequantize_int8(d["ref_med128_q"], d["ref_med128_s"], l2_norm=False),
                "ref_out128": dequantize_int8(d["ref_out128_q"], d["ref_out128_s"], l2_norm=False),
            }
        else:
            self.cb_data = {
                **common,
                "vec_unit": d["vec_unit"].astype(np.float32),
                "mu": d["mu"].astype(np.float32),
                "sd": d["sd"].astype(np.float32),
                "thr_f1": d["thr_f1"].astype(np.float32),
            }
        self.cb_loaded = True

    def get_casebank_waveform(self, pool_idx: int) -> Dict:
        """On-demand read of a 10 s 12-lead physical mV waveform for visual CaseBank comparison."""
        if not self.cb_loaded:
            raise ValueError("CaseBank index is not loaded.")
        n_pool = int(len(self.cb_data["record_ids"]))
        if pool_idx < 0 or pool_idx >= n_pool:
            raise IndexError(f"CaseBank pool_idx out of range: {pool_idx}")

        cohort = str(self.cb_data["cohorts"][pool_idx])
        record_id = str(self.cb_data["record_ids"][pool_idx])
        h5_path = CASEBANK_COHORT_H5_MAP.get(cohort)
        if not h5_path or not os.path.exists(h5_path):
            raise FileNotFoundError(f"Open-access HDF5 cache not available for cohort: {cohort}")

        h5_indices = self.cb_data.get("h5_indices")
        with h5py.File(h5_path, "r") as hf:
            if h5_indices is not None:
                hi = int(h5_indices[pool_idx])
            else:
                rids = [r.decode("utf-8") if isinstance(r, bytes) else str(r) for r in hf["record_ids"][:]]
                hi = rids.index(record_id)
            st = int(hf["center10s_starts"][hi])
            seg = hf["signals"][:, st : st + TARGET_LEN].astype(np.float32)

        step = 2  # 250 Hz (4 ms/sample) preserves sharp R peaks, WPW delta waves, and V1 r' notches
        wf_preview = np.round(seg[:, ::step], 4).tolist()
        lbls = [s for s in str(self.cb_data["labels_str"][pool_idx]).split("|") if s]
        oos = [s for s in str(self.cb_data["oos_str"][pool_idx]).split("|") if s]
        age_val = float(self.cb_data["ages"][pool_idx])

        return {
            "pool_idx": int(pool_idx),
            "record_id": record_id,
            "cohort": cohort,
            "age": None if age_val < 0 else int(round(age_val)),
            "gender": str(self.cb_data["genders"][pool_idx]),
            "labels": lbls,
            "labels_en": [CLASS_NAMES[c]["en"] for c in lbls if c in CLASS_NAMES],
            "labels_zh": [CLASS_NAMES[c]["zh"] for c in lbls if c in CLASS_NAMES],
            "oos_terms": oos,
            "oos_en": [OOS_NAMES[o]["en"] for o in oos if o in OOS_NAMES],
            "oos_zh": [OOS_NAMES[o]["zh"] for o in oos if o in OOS_NAMES],
            "waveform": {
                "leads": LEADS_12,
                "fs_preview_hz": TARGET_FS // step,
                "duration_s": 10.0,
                "signals_mv": wf_preview,
            },
        }

    def _load_demos(self) -> None:
        if not os.path.exists(DEMO_SAMPLES_NPZ):
            return
        d = np.load(DEMO_SAMPLES_NPZ, allow_pickle=True)
        sigs = d["signals"]
        for i in range(len(d["demo_ids"])):
            did = str(d["demo_ids"][i])
            self.demo_signals[did] = sigs[i].astype(np.float32)
            self.demos.append({
                "demo_id": did,
                "record_id": str(d["record_ids"][i]),
                "title_en": str(d["titles_en"][i]),
                "title_zh": str(d["titles_zh"][i]),
                "gt_labels": str(d["gt_labels"][i]).split("|") if str(d["gt_labels"][i]) else [],
                "age": float(d["ages"][i]),
                "gender": str(d["genders"][i]),
            })

    def _infer_windows(self, windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run 5-fold ensemble on (W, 12, 5000) in a single forward pass.
        Returns:
          probs:    (W, 13) float32 Platt-calibrated probabilities
          feats_5f: (W, 5, 1024) float32 penultimate dual-pooling representations
        """
        x_t = torch.from_numpy(windows).to(self.device)
        n_w = int(windows.shape[0])
        logits_sum = np.zeros((n_w, 13), dtype=np.float64)
        feats_5f = np.zeros((n_w, len(self.models), 1024), dtype=np.float32)
        with torch.no_grad():
            for fi, model in enumerate(self.models):
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        feat = model.forward_features(x_t)
                        out = model.fc(feat)
                else:
                    feat = model.forward_features(x_t)
                    out = model.fc(feat)
                feats_5f[:, fi, :] = feat.float().cpu().numpy()
                logits_sum += out.float().cpu().numpy()
        mean_logits = logits_sum / len(self.models)
        cal_logits = mean_logits * self.platt_a[None, :] + self.platt_b[None, :]
        return expit(cal_logits).astype(np.float32), feats_5f

    def _search_casebank(
        self,
        probs: np.ndarray,
        center_sig: np.ndarray,
        triggered_map: Dict[str, bool],
        feats_5f: Optional[np.ndarray] = None,
        top_k: int = 10,
    ) -> Dict:
        if not self.cb_loaded:
            return {"enabled": False, "neighbors": [], "rescue_alerts": []}

        schema = self.cb_data.get("schema_version", "legacy_v1_91d")
        n_pool = int(len(self.cb_data["record_ids"]))
        k = max(1, min(int(top_k), 20, n_pool))

        if schema == "casebank_v2_route12" and feats_5f is not None:
            q_r1, q_out128, q_dist = transform_query_from_index(
                feats_5f,
                center_sig,
                self.cb_data["pen_mu"],
                self.cb_data["pen_w"],
                self.cb_data["med_mu"],
                self.cb_data["med_w"],
                self.cb_data["beat_u128"],
            )
            top_idx, top_sim01 = search_route12_single_cpu(
                self.cb_data["ref_r1"],
                self.cb_data["ref_r_t"],
                self.cb_data["ref_med128"],
                self.cb_data["ref_out128"],
                q_r1,
                q_out128,
                q_dist,
                top_k=k,
            )
            sim_scores = {int(idx): float(s) for idx, s in zip(top_idx, top_sim01)}
        else:
            w65 = compute_65_waveform_features(center_sig)
            q_raw = np.concatenate([probs, probs - self.cb_data["thr_f1"], w65], axis=0).astype(np.float32)
            q_z = (q_raw - self.cb_data["mu"]) / self.cb_data["sd"]
            q_norm = float(np.linalg.norm(q_z))
            q_unit = np.zeros_like(q_z) if q_norm < 1e-8 else (q_z / q_norm)
            sims = self.cb_data["vec_unit"] @ q_unit
            if k < n_pool:
                top_idx = np.argpartition(-sims, k - 1)[:k]
                top_idx = top_idx[np.argsort(-sims[top_idx])]
            else:
                top_idx = np.argsort(-sims)
            sim_scores = {int(idx): float(np.clip((sims[idx] + 1.0) * 0.5, 0.0, 1.0)) for idx in top_idx}

        neighbors = []
        abn_counts = np.zeros(13, dtype=np.int32)
        oos_counts: Dict[str, int] = {}

        for rank, idx in enumerate(top_idx, start=1):
            sim_01 = sim_scores[int(idx)]
            lbls = [s for s in str(self.cb_data["labels_str"][idx]).split("|") if s]
            oos = [s for s in str(self.cb_data["oos_str"][idx]).split("|") if s]
            abn_counts += self.cb_data["y13"][idx].astype(np.int32)
            for o in oos:
                oos_counts[o] = oos_counts.get(o, 0) + 1
            age_val = float(self.cb_data["ages"][idx])
            neighbors.append({
                "rank": rank,
                "pool_idx": int(idx),
                "record_id": str(self.cb_data["record_ids"][idx]),
                "cohort": str(self.cb_data["cohorts"][idx]),
                "similarity": round(sim_01, 4),
                "age": None if age_val < 0 else int(round(age_val)),
                "gender": str(self.cb_data["genders"][idx]),
                "labels": lbls,
                "labels_en": [CLASS_NAMES[c]["en"] for c in lbls if c in CLASS_NAMES],
                "labels_zh": [CLASS_NAMES[c]["zh"] for c in lbls if c in CLASS_NAMES],
                "oos_terms": oos,
                "oos_en": [OOS_NAMES[o]["en"] for o in oos if o in OOS_NAMES],
                "oos_zh": [OOS_NAMES[o]["zh"] for o in oos if o in OOS_NAMES],
            })

        # Sub-threshold rescue alerts: abnormal class present in >=30% of Top-K neighbors while not triggered
        rescue_alerts = []
        min_hits = max(3, int(np.ceil(k * 0.30)))
        for i, c in enumerate(CLASSES_13):
            if c == "NORM":
                continue
            if (not triggered_map.get(c, False)) and int(abn_counts[i]) >= min_hits:
                rescue_alerts.append({
                    "class": c,
                    "name_en": CLASS_NAMES[c]["en"],
                    "name_zh": CLASS_NAMES[c]["zh"],
                    "neighbor_hits": int(abn_counts[i]),
                    "top_k": k,
                    "model_prob": round(float(probs[i]), 4),
                })

        top_oos_summary = [
            {
                "term": o,
                "name_en": OOS_NAMES[o]["en"],
                "name_zh": OOS_NAMES[o]["zh"],
                "hits": cnt,
            }
            for o, cnt in sorted(oos_counts.items(), key=lambda kv: -kv[1])[:4]
            if cnt >= 2
        ]

        return {
            "enabled": True,
            "schema_version": schema,
            "reference_pool_size": int(len(self.cb_data["record_ids"])),
            "top_k": k,
            "mean_top_similarity": round(float(np.mean([n["similarity"] for n in neighbors])), 4),
            "neighbors": neighbors,
            "rescue_alerts": rescue_alerts,
            "oos_summary": top_oos_summary,
        }

    def _summarize_windows_and_anomalies(
        self,
        win_probs: np.ndarray,
        valid_starts: List[int],
        thr_map: Dict[str, float],
        agg_probs: np.ndarray,
        triggered: Dict[str, bool],
        pathology: List[str],
    ) -> Tuple[List[Dict], List[Dict], List[Dict], Dict]:
        """Summarize every QC-passing 10 s window and auto-capture transient anomalies diluted by mean."""
        abn_probs_per_win = win_probs[:, 1:]  # (W, 12)
        win_max_abn = abn_probs_per_win.max(axis=1)
        win_max_cls_idx = abn_probs_per_win.argmax(axis=1) + 1

        window_summaries: List[Dict] = []
        abnormal_windows: List[Dict] = []

        for w_i, st in enumerate(valid_starts):
            start_s = round(st / float(TARGET_FS), 2)
            end_s = round((st + TARGET_LEN) / float(TARGET_FS), 2)
            top_c = CLASSES_13[int(win_max_cls_idx[w_i])]

            win_trig: List[str] = []
            win_trig_probs: Dict[str, float] = {}
            for idx, cname in enumerate(CLASSES_13[1:], start=1):
                p_val = float(win_probs[w_i, idx])
                if p_val >= thr_map[cname]:
                    win_trig.append(cname)
                    win_trig_probs[cname] = round(p_val, 4)

            summary = {
                "window_index": int(w_i),
                "start_sample": int(st),
                "start_s": start_s,
                "end_s": end_s,
                "top_abnormal_class": top_c,
                "top_abnormal_prob": round(float(win_max_abn[w_i]), 4),
                "norm_prob": round(float(win_probs[w_i, 0]), 4),
                "triggered_classes": win_trig,
                "triggered_probs": win_trig_probs,
            }
            window_summaries.append(summary)
            if win_trig:
                diluted = [c for c in win_trig if c in SUSTAINED_CLASSES and not triggered.get(c, False)]
                abnormal_windows.append({
                    **summary,
                    "diluted_by_mean_classes": diluted,
                })

        transient_window_alerts: List[Dict] = []
        for idx, cname in enumerate(CLASSES_13):
            if cname not in SUSTAINED_CLASSES or triggered.get(cname, False):
                continue
            thr = float(thr_map[cname])
            hit_indices = np.where(win_probs[:, idx] >= thr)[0]
            if len(hit_indices) == 0:
                continue
            best_hit = int(hit_indices[int(np.argmax(win_probs[hit_indices, idx]))])
            transient_window_alerts.append({
                "class": cname,
                "name_en": CLASS_NAMES[cname]["en"],
                "name_zh": CLASS_NAMES[cname]["zh"],
                "peak_prob": round(float(win_probs[best_hit, idx]), 4),
                "mean_prob": round(float(agg_probs[idx]), 4),
                "threshold": round(thr, 4),
                "hit_windows": int(len(hit_indices)),
                "total_windows": int(win_probs.shape[0]),
                "best_window_index": best_hit,
                "best_window_start_s": round(valid_starts[best_hit] / float(TARGET_FS), 2),
                "best_window_end_s": round((valid_starts[best_hit] + TARGET_LEN) / float(TARGET_FS), 2),
                "windows": [
                    {
                        "window_index": int(hi),
                        "start_s": round(valid_starts[int(hi)] / float(TARGET_FS), 2),
                        "end_s": round((valid_starts[int(hi)] + TARGET_LEN) / float(TARGET_FS), 2),
                        "prob": round(float(win_probs[int(hi), idx]), 4),
                    }
                    for hi in hit_indices
                ],
            })

        # Sort transient alerts by excess above threshold descending
        transient_window_alerts.sort(
            key=lambda a: -(a["peak_prob"] - a["threshold"])
        )

        # Select peak window: prioritize triggered pathology, then transient alerts, then raw max abnormal prob
        focus_classes = pathology or [a["class"] for a in transient_window_alerts]
        if focus_classes:
            focus_idxs = [CLASSES_13.index(c) for c in focus_classes]
            sub = win_probs[:, focus_idxs]
            best_w = int(np.argmax(sub.max(axis=1)))
            best_c_local = int(np.argmax(sub[best_w]))
            best_c = focus_classes[best_c_local]
            best_prob = float(sub[best_w, best_c_local])
        else:
            best_w = int(np.argmax(win_max_abn))
            best_c = CLASSES_13[int(win_max_cls_idx[best_w])]
            best_prob = float(win_max_abn[best_w])

        peak_window_meta = {
            "window_index": best_w,
            "start_s": round(valid_starts[best_w] / float(TARGET_FS), 2),
            "end_s": round((valid_starts[best_w] + TARGET_LEN) / float(TARGET_FS), 2),
            "top_abnormal_class": best_c,
            "top_abnormal_prob": round(best_prob, 4),
        }
        return window_summaries, abnormal_windows, transient_window_alerts, peak_window_meta

    def analyze(
        self,
        raw_sig: np.ndarray,
        record_id: str,
        source: str = "upload",
        fs_hz: float = 500.0,
        unit: str = "auto",
        already_filtered: bool = False,
        operating_point: str = "f1",
        hr_low: float = 60.0,
        hr_high: float = 100.0,
        rr_thresh_ms: float = 160.0,
        rr_hard_override: bool = False,
        top_k: int = 10,
        gt_labels: Optional[List[str]] = None,
        adaptation_report: Optional[Dict] = None,
    ) -> Dict:
        t0 = time.perf_counter()
        allow_sparse_nan_fill = source.startswith("image/")
        raw_mv, sig_meta = harmonize_raw_to_500hz_mv(
            raw_sig,
            fs_hz=fs_hz,
            unit=unit,
            allow_sparse_nan_fill=allow_sparse_nan_fill,
        )
        L = raw_mv.shape[1]
        c_start = max(0, (L - TARGET_LEN) // 2)
        raw_center = raw_mv[:, c_start : c_start + TARGET_LEN]

        # Stage 4 QC strictly on raw physical mV (pre-bandpass)
        qc_center = check_signal_qc_mv(raw_center)

        # Stage C: full-record demean + 0.05-150 Hz zero-phase diagnostic bandpass filter
        sig = apply_diagnostic_bandpass_mv(raw_mv, already_filtered=already_filtered)
        center_sig = sig[:, c_start : c_start + TARGET_LEN]

        # Protocol 2 mechanism-specific multi-window extraction (stride = 5 s = 2500 samples)
        # Every 10 s window is gated by QC-1..4 (rejecting >=20 mV rail saturation & >10 mV spike artifacts)
        stride = 2500
        valid_windows = []
        valid_starts: List[int] = []
        rejected_windows_meta: List[Dict] = []
        qc_rejected_windows = 0
        if L >= TARGET_LEN:
            starts = list(range(0, max(1, L - TARGET_LEN + 1), stride))
            if (L - TARGET_LEN) not in starts:
                starts.append(L - TARGET_LEN)
            for st in starts:
                w_raw = raw_mv[:, st : st + TARGET_LEN]
                w_filt = sig[:, st : st + TARGET_LEN]
                if w_raw.shape[1] == TARGET_LEN:
                    w_qc = check_signal_qc_mv(w_raw)
                    if w_qc["passed"]:
                        valid_windows.append(w_filt)
                        valid_starts.append(st)
                    else:
                        qc_rejected_windows += 1
                        rejected_windows_meta.append({
                            "start_s": round(st / float(TARGET_FS), 2),
                            "end_s": round((st + TARGET_LEN) / float(TARGET_FS), 2),
                            "qc_code": w_qc["code"],
                        })
        else:
            qc_rejected_windows = 1

        qc_all_failed = len(valid_windows) == 0

        op_key = operating_point if operating_point in self.thresholds else "f1"
        thr_map = self.thresholds[op_key]
        peak_window_meta: Optional[Dict] = None
        window_summaries: List[Dict] = []
        abnormal_windows: List[Dict] = []
        transient_window_alerts: List[Dict] = []

        if qc_all_failed:
            agg_probs = np.zeros(13, dtype=np.float32)
            triggered = {c: False for c in CLASSES_13}
            hr_valid = False
            hr_bpm = None
            rr_range_ms = None
            used_lead_name = None
            n_peaks = 0
            sinus_flags: List[str] = []
            norm_overridden_by_hr = False
            sa_advisory_only = False
            uncertain = True
            final_labels = ["QC_REJECTED"]
            casebank = {
                "enabled": self.cb_loaded,
                "reference_pool_size": int(len(self.cb_data["record_ids"])) if self.cb_loaded else 0,
                "top_k": 0,
                "mean_top_similarity": 0.0,
                "neighbors": [],
                "rescue_alerts": [],
                "oos_summary": [],
            }
        else:
            win_probs, win_feats_5f = self._infer_windows(np.stack(valid_windows, axis=0))  # (W, 13), (W, 5, 1024)
            # Protocol 2 mechanism-specific multi-window aggregation:
            #   min for NORM, max for paroxysmal (2AVB, PVC, PAC), mean for 9 sustained classes
            agg_probs = np.zeros(13, dtype=np.float32)
            for i, c in enumerate(CLASSES_13):
                if c == "NORM":
                    agg_probs[i] = float(win_probs[:, i].min())
                elif c in PAROXYSMAL_CLASSES:
                    agg_probs[i] = float(win_probs[:, i].max())
                else:
                    agg_probs[i] = float(win_probs[:, i].mean())

            triggered = {c: bool(agg_probs[i] >= thr_map[c]) for i, c in enumerate(CLASSES_13)}
            pathology = [c for c in CLASSES_13 if c != "NORM" and triggered[c]]

            window_summaries, abnormal_windows, transient_window_alerts, peak_window_meta = (
                self._summarize_windows_and_anomalies(
                    win_probs=win_probs,
                    valid_starts=valid_starts,
                    thr_map=thr_map,
                    agg_probs=agg_probs,
                    triggered=triggered,
                    pathology=pathology,
                )
            )
            best_w = int(peak_window_meta["window_index"])

            # Deterministic ventricular-rate / RR-interval post-processing module
            hr_sig = center_sig if center_sig.shape[1] >= TARGET_LEN else valid_windows[0]
            hr_bpm_raw, rr_range_raw, lead_idx, n_peaks = measure_hr_rr_12lead(hr_sig, fs=TARGET_FS)
            hr_valid = bool(lead_idx >= 0 and np.isfinite(hr_bpm_raw))
            hr_bpm = float(hr_bpm_raw) if hr_valid else None
            rr_range_ms = float(rr_range_raw) if (hr_valid and np.isfinite(rr_range_raw)) else None
            used_lead_name = LEADS_12[lead_idx] if (0 <= lead_idx < 12) else None

            sinus_flags = []
            if hr_valid:
                if hr_bpm < hr_low:
                    sinus_flags.append("SINUS_BRADY")
                elif hr_bpm > hr_high:
                    sinus_flags.append("SINUS_TACHY")
                if rr_range_ms is not None and rr_range_ms > rr_thresh_ms:
                    sinus_flags.append("SINUS_ARRHYTHMIA")

            norm_overridden_by_hr = False
            sa_advisory_only = False
            uncertain = False

            if pathology:
                final_labels = pathology
            elif triggered["NORM"]:
                if hr_valid and (hr_bpm < hr_low or hr_bpm > hr_high):
                    norm_overridden_by_hr = True
                    final_labels = [f for f in sinus_flags if f in ("SINUS_BRADY", "SINUS_TACHY")]
                elif hr_valid and rr_hard_override and rr_range_ms is not None and rr_range_ms > rr_thresh_ms:
                    norm_overridden_by_hr = True
                    final_labels = ["SINUS_ARRHYTHMIA"]
                else:
                    final_labels = ["NORM"]
                    if hr_valid and rr_range_ms is not None and rr_range_ms > rr_thresh_ms:
                        sa_advisory_only = True
            else:
                uncertain = True
                final_labels = ["UNKNOWN"]

            # CaseBank v2 Top-K retrieval & sub-threshold rescue alerts
            # Use the peak abnormal window when any abnormality or transient alert is captured;
            # otherwise use the centered QC-passing window so waveform & 5-fold features match exactly.
            if pathology or transient_window_alerts:
                cb_w_idx = best_w
            else:
                cb_w_idx = len(valid_windows) // 2
            cb_sig = valid_windows[cb_w_idx]
            cb_feats_5f = win_feats_5f[cb_w_idx]
            casebank = self._search_casebank(agg_probs, cb_sig, triggered, feats_5f=cb_feats_5f, top_k=top_k)

        # Downsample full-length 12-lead preview waveform to 250 Hz (4 ms/sample) for peak-preserving review
        # Cap preview at 60 s (30,000 samples @ 500 Hz -> 15,000 pts @ 250 Hz) to keep payload responsive
        max_preview_samples = TARGET_FS * 60
        full_src = sig[:, :max_preview_samples]
        preview_src = np.nan_to_num(full_src, nan=0.0, posinf=0.0, neginf=0.0)
        step = 2  # 250 Hz
        wf_preview = np.round(preview_src[:, ::step], 4).tolist()
        preview_dur = round(preview_src.shape[1] / float(TARGET_FS), 2)
        default_view_start_s = 0.0
        has_captured_anomaly = bool(
            (final_labels and final_labels[0] not in ("NORM", "QC_REJECTED"))
            or transient_window_alerts
        )
        if peak_window_meta is not None and preview_dur > 10.0 and has_captured_anomaly:
            default_view_start_s = float(peak_window_meta["start_s"])
        elif preview_dur > 10.0:
            default_view_start_s = round(max(0.0, (preview_dur - 10.0) / 2.0), 2)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        def _label_en(code: str) -> str:
            if code in CLASS_NAMES:
                return CLASS_NAMES[code]["en"]
            return OOS_NAMES.get(code, {}).get("en", code)

        def _label_zh(code: str) -> str:
            if code in CLASS_NAMES:
                return CLASS_NAMES[code]["zh"]
            return OOS_NAMES.get(code, {}).get("zh", code)

        return {
            "record_id": record_id,
            "source": source,
            "operating_point": op_key,
            "elapsed_ms": elapsed_ms,
            "signal_meta": {
                **sig_meta,
                "windows_evaluated": len(valid_windows),
                "windows_qc_rejected": qc_rejected_windows,
                "protocol": (
                    "Protocol 2 (Max: 2AVB/PVC/PAC · Mean: 9 Sustained · Min: NORM) + Auto Window Capture"
                    if len(valid_windows) > 1
                    else "10 s Single-Window + QC-1..4"
                ),
                "peak_window": peak_window_meta,
                "windows": window_summaries,
                "abnormal_windows": abnormal_windows,
                "transient_window_alerts": transient_window_alerts,
                "rejected_windows": rejected_windows_meta,
                "adaptation": adaptation_report,
            },
            "qc": qc_center,
            "classes": CLASSES_13,
            "probabilities": {c: round(float(agg_probs[i]), 5) for i, c in enumerate(CLASSES_13)},
            "thresholds": {c: round(float(thr_map[c]), 5) for c in CLASSES_13},
            "triggered": triggered,
            "final_labels": final_labels,
            "final_labels_en": [_label_en(c) for c in final_labels],
            "final_labels_zh": [_label_zh(c) for c in final_labels],
            "uncertain": uncertain,
            "gt_labels": gt_labels,
            "hr_module": {
                "valid": hr_valid,
                "hr_bpm": None if hr_bpm is None else round(float(hr_bpm), 1),
                "rr_range_ms": None if rr_range_ms is None else round(float(rr_range_ms), 1),
                "n_beats": int(n_peaks),
                "used_lead": used_lead_name,
                "hr_low": hr_low,
                "hr_high": hr_high,
                "rr_thresh_ms": rr_thresh_ms,
                "rr_hard_override": rr_hard_override,
                "sinus_flags": sinus_flags,
                "sinus_flags_en": [OOS_NAMES[f]["en"] for f in sinus_flags if f in OOS_NAMES],
                "sinus_flags_zh": [OOS_NAMES[f]["zh"] for f in sinus_flags if f in OOS_NAMES],
                "norm_overridden_by_hr": norm_overridden_by_hr,
                "sa_advisory_only": sa_advisory_only,
            },
            "casebank": casebank,
            "waveform": {
                "leads": LEADS_12,
                "fs_preview_hz": TARGET_FS // step,
                "duration_s": preview_dur,
                "window_s": 10.0,
                "default_start_s": default_view_start_s,
                "signals_mv": wf_preview,
            },
        }


_ENGINE: Optional[HybridECG13Engine] = None


def get_engine() -> HybridECG13Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = HybridECG13Engine()
    return _ENGINE
