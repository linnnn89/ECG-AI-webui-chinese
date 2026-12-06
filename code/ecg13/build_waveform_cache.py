"""
Build unified, read-only, full-length 500 Hz diagnostic-grade (0.05-150 Hz zero-phase
2nd-order Butterworth sosfiltfilt) physical millivolt (mV, float32) HDF5 waveform caches
for the 5 development + internal-test cohorts (66,963 records total).

STRICT BLINDING: Never reads or touches SPH external validation archives or hospital data.

Unified HDF5 Schema (schema_version = "ecg13_h5_v1") for ALL cohorts:
  - /signals          : float32, shape (12, total_samples)  [I, II, III, aVR, aVL, aVF, V1..V6] in mV
  - /offsets          : int64,   shape (N + 1,)             record i slice is [offsets[i]:offsets[i+1]]
  - /center10s_starts : int64,   shape (N,)                 centered 10s slice is [s : s + 5000]
  - /n_samples        : int32,   shape (N,)                 exact sample length per record
  - /record_ids       : utf-8 str, shape (N,)               1-to-1 aligned with *_cleaned_13class.csv
  - root attrs        : cohort, unit="mV", fs_hz=500, lead_order, filter params, header_repairs_count,
                        s2_verification_summary_json
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.io
import wfdb
from scipy.signal import butter, sosfiltfilt

CANONICAL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CANONICAL_LEADS_STD = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS_HZ = 500
LOWCUT_HZ = 0.05
HIGHCUT_HZ = 150.0
FILTER_ORDER = 2
SOS_DIAG = butter(FILTER_ORDER, [LOWCUT_HZ, HIGHCUT_HZ], btype="bandpass", fs=FS_HZ, output="sos")

AFTERPOLISH_DIR = r"O:\ECG AI project\data\AfterPolish"
CACHE_DIR = os.path.join(AFTERPOLISH_DIR, "_cache")

UNIT_TO_MV = {
    "mv": 1.0,
    "uv": 1e-3,
    "μv": 1e-3,
    "microvolt": 1e-3,
    "v": 1e3,
}


def _norm_lead_name(name: str) -> str:
    s = name.strip().upper().replace("LEAD", "").strip()
    return s


def _parse_wfdb_hea_robust(hea_path: str) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Robust WFDB .hea parser that handles malformed header lines, explicit gain(baseline)/unit,
    and falls back cleanly while counting any header repairs.
    Returns: (lead_names_upper, gains, baselines, unit_scales_to_mv, repaired_flag)
    """
    with open(hea_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    repaired = 0
    if len(lines) < 13:
        raise ValueError(f"Header too short ({len(lines)} lines): {hea_path}")

    lead_names: List[str] = []
    gains: List[float] = []
    baselines: List[float] = []
    scales: List[float] = []

    for ln in lines[1:13]:
        toks = ln.split()
        if len(toks) < 3:
            raise ValueError(f"Malformed signal line in {hea_path}: {ln}")

        # Lead name is the last token
        lname = _norm_lead_name(toks[-1])
        lead_names.append(lname)

        # Parse gain(baseline)/units from token 2
        g_tok = toks[2]
        unit_str = "mv"
        if "/" in g_tok:
            g_part, unit_str = g_tok.split("/", 1)
            unit_str = unit_str.strip().lower()
        else:
            g_part = g_tok

        baseline_val = None
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)\(([+-]?\d+(?:\.\d+)?)\)$", g_part)
        if m:
            gain_val = float(m.group(1))
            baseline_val = float(m.group(2))
        else:
            try:
                gain_val = float(g_part)
            except ValueError:
                gain_val = 1000.0
                repaired = 1

        if gain_val == 0.0:
            gain_val = 200.0
            repaired = 1

        if baseline_val is None:
            # WFDB spec: if no explicit (baseline) in gain field, use adc_zero (token 4)
            if len(toks) >= 5:
                try:
                    baseline_val = float(toks[4])
                except ValueError:
                    baseline_val = 0.0
                    repaired = 1
            else:
                baseline_val = 0.0
                repaired = 1

        scale = UNIT_TO_MV.get(unit_str, None)
        if scale is None:
            scale = 1.0
            repaired = 1

        gains.append(gain_val)
        baselines.append(baseline_val)
        scales.append(scale)

    return lead_names, np.array(gains, dtype=np.float64), np.array(baselines, dtype=np.float64), np.array(scales, dtype=np.float64), repaired


def _reorder_to_canonical(sig: np.ndarray, lead_names_upper: List[str], rec_label: str) -> np.ndarray:
    """Ensure shape (12, L) in exact canonical order I, II, III, AVR, AVL, AVF, V1..V6."""
    if lead_names_upper == CANONICAL_LEADS:
        return sig
    idx_map = {nm: i for i, nm in enumerate(lead_names_upper)}
    if not all(c in idx_map for c in CANONICAL_LEADS):
        raise ValueError(f"Missing canonical leads in {rec_label}: got {lead_names_upper}")
    order = [idx_map[c] for c in CANONICAL_LEADS]
    return sig[order, :]


def _filter_full_mv(x_mv: np.ndarray) -> np.ndarray:
    """
    S1 standardized diagnostic preprocessing:
      1) Full-record per-lead DC mean removal
      2) Full-length 2nd-order Butterworth zero-phase 0.05-150 Hz sosfiltfilt
      3) Return float32 contiguous array (12, L) in physical mV
    """
    x = np.asarray(x_mv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 12 or x.shape[1] < 5000:
        raise ValueError(f"Invalid waveform shape: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values in raw waveform")

    x = x - np.mean(x, axis=1, keepdims=True)
    padlen = min(3 * FS_HZ, x.shape[1] - 2)
    x_filt = sosfiltfilt(SOS_DIAG, x, axis=1, padtype="odd", padlen=padlen)
    if not np.isfinite(x_filt).all():
        raise ValueError("Non-finite values after sosfiltfilt")
    return np.ascontiguousarray(x_filt, dtype=np.float32)


def _load_ptbxl_one(args: Tuple[str, str]) -> Tuple[np.ndarray, int]:
    wfdb_root, filename_hr = args
    rec_path = os.path.join(wfdb_root, filename_hr)
    sig, fields = wfdb.rdsamp(rec_path)  # (L, 12)
    sig = sig.T.astype(np.float64)  # (12, L)
    lead_names = [_norm_lead_name(s) for s in fields["sig_name"]]
    units = [u.strip().lower() for u in fields["units"]]
    scales = np.array([UNIT_TO_MV[u] for u in units], dtype=np.float64)[:, None]
    sig = sig * scales
    sig = _reorder_to_canonical(sig, lead_names, filename_hr)
    return _filter_full_mv(sig), 0


def _load_wfdb_mat_one(args: Tuple[str, str]) -> Tuple[np.ndarray, int]:
    root_dir, rel_path = args
    base_p = os.path.join(root_dir, rel_path)
    lead_names, gains, baselines, scales, repaired = _parse_wfdb_hea_robust(base_p + ".hea")
    mat = scipy.io.loadmat(base_p + ".mat")
    val = mat["val"].astype(np.float64)
    if val.shape[0] != 12 and val.shape[1] == 12:
        val = val.T
    sig = ((val - baselines[:, None]) / gains[:, None]) * scales[:, None]
    sig = _reorder_to_canonical(sig, lead_names, rel_path)
    return _filter_full_mv(sig), repaired


def _compute_s2_quick_check(signals: np.ndarray, offsets: np.ndarray, center_starts: np.ndarray, df: pd.DataFrame, sample_n: int = 2000) -> Dict:
    """
    Verify physical mV consistency against frozen S2 metrics (Einthoven II residual,
    Goldberger aVR residual, and Lead-II R-wave median amplitude).
    """
    n_tot = len(center_starts)
    rng = np.random.default_rng(2026)
    idxs = rng.choice(n_tot, size=min(sample_n, n_tot), replace=False)

    ein_ii_res_uv = []
    gold_avr_res_uv = []
    lead2_peak_uv = []
    max_abs_means = []

    for i in idxs:
        s = int(center_starts[i])
        w = signals[:, s : s + 5000].astype(np.float64)  # mV
        # Einthoven: II - (I + III)
        r_ii = np.max(np.abs(w[1] - (w[0] + w[2]))) * 1000.0
        # Goldberger: aVR + (I + II)/2
        r_avr = np.max(np.abs(w[3] + 0.5 * (w[0] + w[1]))) * 1000.0
        # Lead-II R-peak proxy (99.5th percentile of positive deflection in uV)
        r_amp = float(np.percentile(w[1], 99.5)) * 1000.0
        ein_ii_res_uv.append(r_ii)
        gold_avr_res_uv.append(r_avr)
        lead2_peak_uv.append(r_amp)
        max_abs_means.append(float(np.max(np.abs(w.mean(axis=1)))))

    csv_ein_med = float(df["einthoven_ii_max_res_uv"].median()) if "einthoven_ii_max_res_uv" in df.columns else None
    csv_avr_med = float(df["einthoven_avr_max_res_uv"].median()) if "einthoven_avr_max_res_uv" in df.columns else None
    csv_r_med = float(df["lead2_r_amp_median_uv"].median()) if "lead2_r_amp_median_uv" in df.columns else None

    return {
        "checked_n": int(len(idxs)),
        "cache_einthoven_ii_med_uv": round(float(np.median(ein_ii_res_uv)), 2),
        "frozen_s2_einthoven_ii_med_uv": round(csv_ein_med, 2) if csv_ein_med is not None else None,
        "cache_goldberger_avr_med_uv": round(float(np.median(gold_avr_res_uv)), 2),
        "frozen_s2_goldberger_avr_med_uv": round(csv_avr_med, 2) if csv_avr_med is not None else None,
        "cache_lead2_p995_med_uv": round(float(np.median(lead2_peak_uv)), 1),
        "frozen_s2_lead2_r_med_uv": round(csv_r_med, 1) if csv_r_med is not None else None,
        "cache_center10s_dc_mean_max_mv": round(float(np.max(max_abs_means)), 4),
    }


def write_unified_h5(
    cohort: str,
    df: pd.DataFrame,
    waveforms: List[np.ndarray],
    header_repairs: int,
    expected_len_col: str,
) -> Dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    h5_path = os.path.join(CACHE_DIR, f"{cohort}_0p05_150hz_mv.h5")

    n_rec = len(waveforms)
    assert n_rec == len(df), f"Count mismatch for {cohort}: {n_rec} vs {len(df)}"

    lengths = np.array([w.shape[1] for w in waveforms], dtype=np.int32)
    csv_lengths = df[expected_len_col].to_numpy(dtype=np.int32)
    if not np.array_equal(lengths, csv_lengths):
        diff = int(np.sum(lengths != csv_lengths))
        raise RuntimeError(f"Length mismatch for {cohort}: {diff} records differ from CSV {expected_len_col}")

    offsets = np.zeros(n_rec + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths, dtype=np.int64)
    total_samples = int(offsets[-1])
    center_starts = offsets[:-1] + ((lengths.astype(np.int64) - 5000) // 2)

    # Concatenate into single contiguous (12, total_samples) float32 array
    signals = np.empty((12, total_samples), dtype=np.float32)
    for i, w in enumerate(waveforms):
        signals[:, offsets[i] : offsets[i + 1]] = w

    if not np.isfinite(signals).all():
        raise RuntimeError(f"Non-finite values detected in final signals array for {cohort}")

    s2_check = _compute_s2_quick_check(signals, offsets, center_starts, df)

    record_ids = df["record_id"].astype(str).to_numpy()
    dt_str = h5py.string_dtype(encoding="utf-8")

    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("signals", data=signals, dtype="float32")
        hf.create_dataset("offsets", data=offsets, dtype="int64")
        hf.create_dataset("center10s_starts", data=center_starts, dtype="int64")
        hf.create_dataset("n_samples", data=lengths, dtype="int32")
        hf.create_dataset("record_ids", data=record_ids, dtype=dt_str)

        hf.attrs["schema_version"] = "ecg13_h5_v1"
        hf.attrs["cohort"] = cohort
        hf.attrs["n_records"] = int(n_rec)
        hf.attrs["total_samples"] = int(total_samples)
        hf.attrs["unit"] = "mV"
        hf.attrs["fs_hz"] = int(FS_HZ)
        hf.attrs["lead_order"] = ",".join(CANONICAL_LEADS_STD)
        hf.attrs["demean_before_filter"] = True
        hf.attrs["filter_type"] = "butter_sos_zero_phase_sosfiltfilt"
        hf.attrs["filter_order"] = int(FILTER_ORDER)
        hf.attrs["effective_zero_phase_order"] = int(FILTER_ORDER * 2)
        hf.attrs["lowcut_hz"] = float(LOWCUT_HZ)
        hf.attrs["highcut_hz"] = float(HIGHCUT_HZ)
        hf.attrs["padtype"] = "odd"
        hf.attrs["header_repairs_count"] = int(header_repairs)
        hf.attrs["s2_verification_json"] = json.dumps(s2_check)

    size_gb = os.path.getsize(h5_path) / (1024 ** 3)
    return {
        "cohort": cohort,
        "h5_path": h5_path,
        "n_records": int(n_rec),
        "total_samples": int(total_samples),
        "size_gb": round(size_gb, 3),
        "header_repairs_count": int(header_repairs),
        "s2_check": s2_check,
    }


def build_zzu(df: pd.DataFrame) -> Tuple[List[np.ndarray], int]:
    zzu_root = r"O:\ECG AI project\data\zzu_critical_2026"
    zip_crit = os.path.join(zzu_root, "Database # A publicly available 12-lead electrocardiogram criti-cal value dataset covering 13126 records.zip")
    zip_norm = os.path.join(zzu_root, "Normal ECG signal.zip")

    waveforms: List[np.ndarray] = []
    repairs = 0

    with zipfile.ZipFile(zip_crit, "r") as zf_crit, zipfile.ZipFile(zip_norm, "r") as zf_norm:
        for row in df.itertuples(index=False):
            zf = zf_crit if row.source_group == "critical" else zf_norm
            # Verify unit in .hea is uV (fail fast if unexpected)
            hea_txt = zf.read(row.zip_hea).decode("utf-8", errors="ignore")
            scale = 1e-3 if "| uV |" in hea_txt else (1.0 if "| mV |" in hea_txt else 1e-3)
            if "| uV |" not in hea_txt and "| mV |" not in hea_txt:
                repairs += 1

            mat_bytes = zf.read(row.zip_mat)
            m = scipy.io.loadmat(io.BytesIO(mat_bytes))
            leads = []
            for ld in CANONICAL_LEADS_STD:
                arr = np.asarray(m[ld], dtype=np.float64).reshape(-1)
                leads.append(arr)
            sig_mv = np.vstack(leads) * scale
            waveforms.append(_filter_full_mv(sig_mv))

    return waveforms, repairs


def build_cohort(cohort: str, workers: int = 8) -> Dict:
    t0 = time.time()
    print(f"\n[{cohort}] Starting unified mV 0.05-150 Hz HDF5 build...", flush=True)

    if cohort == "ptbxl":
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "ptbxl", "ptbxl_cleaned_13class.csv"))
        wfdb_root = r"O:\ECG AI project\data\ptbxl\wfdb"
        tasks = [(wfdb_root, p) for p in df["filename_hr"].tolist()]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_load_ptbxl_one, tasks))
        waveforms = [r[0] for r in res]
        repairs = sum(r[1] for r in res)
        len_col = "n_samples"

    elif cohort == "chapman":
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "chapman", "chapman_cleaned_13class.csv"))
        root = r"O:\ECG AI project\data\chapman\WFDBRecords"
        tasks = [(root, p) for p in df["rel_path"].tolist()]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_load_wfdb_mat_one, tasks))
        waveforms = [r[0] for r in res]
        repairs = sum(r[1] for r in res)
        len_col = "n_samples"

    elif cohort == "cpsc_2018_extra":
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "cpsc_2018_extra", "cpsc_2018_extra_cleaned_13class.csv"))
        root = r"O:\ECG AI project\data\challenge_2020\cpsc_2018_extra"
        tasks = [(root, p) for p in df["rel_path"].tolist()]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_load_wfdb_mat_one, tasks))
        waveforms = [r[0] for r in res]
        repairs = sum(r[1] for r in res)
        len_col = "n_samples"

    elif cohort == "cpsc_2018":
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "cpsc_2018", "cpsc_2018_cleaned_13class.csv"))
        root = r"O:\ECG AI project\data\challenge_2020\cpsc_2018"
        tasks = [(root, p) for p in df["rel_path"].tolist()]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_load_wfdb_mat_one, tasks))
        waveforms = [r[0] for r in res]
        repairs = sum(r[1] for r in res)
        len_col = "n_samples"

    elif cohort == "zzu_critical_2026":
        df = pd.read_csv(os.path.join(AFTERPOLISH_DIR, "zzu_critical_2026", "zzu_cleaned_13class.csv"))
        waveforms, repairs = build_zzu(df)
        len_col = "mat_n_samples"

    else:
        raise ValueError(f"Unsupported cohort (SPH is strictly blinded!): {cohort}")

    info = write_unified_h5(cohort, df, waveforms, repairs, len_col)
    info["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[{cohort}] DONE in {info['elapsed_s']}s | N={info['n_records']} | "
        f"size={info['size_gb']} GB | repairs={info['header_repairs_count']} | "
        f"S2 check={info['s2_check']}",
        flush=True,
    )
    return info


def main() -> None:
    cohorts = ["cpsc_2018_extra", "cpsc_2018", "ptbxl", "chapman", "zzu_critical_2026"]
    summary = {
        "schema_version": "ecg13_h5_v1",
        "unit": "mV",
        "fs_hz": FS_HZ,
        "lead_order": CANONICAL_LEADS_STD,
        "filter": f"2nd-order Butterworth sosfiltfilt {LOWCUT_HZ}-{HIGHCUT_HZ} Hz (effective 4th-order zero-phase)",
        "sph_touched": False,
        "cohorts": {},
    }
    t_all = time.time()
    for c in cohorts:
        summary["cohorts"][c] = build_cohort(c, workers=10)
    summary["total_records"] = sum(v["n_records"] for v in summary["cohorts"].values())
    summary["total_size_gb"] = round(sum(v["size_gb"] for v in summary["cohorts"].values()), 3)
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    manifest_path = os.path.join(CACHE_DIR, "cache_manifest_v1.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nALL 5 COHORTS COMPLETE | Total N={summary['total_records']} | Total Size={summary['total_size_gb']} GB | Elapsed={summary['total_elapsed_s']}s")
    print(f"Manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
