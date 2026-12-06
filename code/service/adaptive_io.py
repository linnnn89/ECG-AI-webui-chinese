# -*- coding: utf-8 -*-
"""
adaptive_io.py
Adaptive, clinically safe 12-lead ECG file ingestion & harmonization layer.

Automatically adapts heterogeneous uploaded ECG files without violating
IEC 60601-2-25 / CinC 2011 physical QC rules:
  1. Multi-format parsing: WFDB (.hea+.dat/.mat), .npy, .npz, .mat, .csv/.tsv/.txt
  2. Shape & delimiter adaptation: (12, L), (L, 12), (1, 12, L), BOM, comma/tab/semicolon/space,
     and automatic detection + stripping of a monotonic time column (s or ms) in CSV/TXT.
  3. Canonical 12-lead name recognition & reordering to [I, II, III, aVR, aVL, aVF, V1..V6]
     when lead headers/metadata are available.
  4. Sampling-rate (fs_hz) adaptation:
       explicit user override > file metadata (WFDB/NPZ/MAT/CSV time col or header)
       > safe 10 s standard-grid inference (100/125/200/250/300/360/400/500/1000 Hz)
       when user leaves fs_hz in "auto" mode.
  5. Amplitude-unit adaptation (mV / uV / V):
       explicit user override > file metadata (WFDB units / NPZ/MAT unit / CSV header)
       > spike-robust quantile inference (median IQR & median P95 across 12 leads),
         which distinguishes true uV or V recordings WITHOUT misclassifying localized
         >=20 mV hardware ADC rail saturation spikes as uV.
"""

from __future__ import annotations

import io
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io
import wfdb

CANONICAL_LEADS: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]

_LEAD_ALIAS_TO_CANON: Dict[str, str] = {
    "i": "I", "leadi": "I", "di": "I", "ecgi": "I", "ch1": "I",
    "ii": "II", "leadii": "II", "dii": "II", "mlii": "II", "ecgii": "II",
    "iii": "III", "leadiii": "III", "diii": "III", "ecgiii": "III",
    "avr": "aVR", "leadavr": "aVR", "-avr": "aVR",
    "avl": "aVL", "leadavl": "aVL",
    "avf": "aVF", "leadavf": "aVF",
    "v1": "V1", "leadv1": "V1", "c1": "V1",
    "v2": "V2", "leadv2": "V2", "c2": "V2",
    "v3": "V3", "leadv3": "V3", "c3": "V3",
    "v4": "V4", "leadv4": "V4", "c4": "V4",
    "v5": "V5", "leadv5": "V5", "c5": "V5",
    "v6": "V6", "leadv6": "V6", "c6": "V6",
}

# Standard 10-second resting ECG lengths -> sampling frequencies (Hz)
_STD_10S_LEN_TO_FS: Dict[int, float] = {
    1000: 100.0,
    1250: 125.0,
    1280: 128.0,
    2000: 200.0,
    2500: 250.0,
    2560: 256.0,
    3000: 300.0,
    3600: 360.0,
    4000: 400.0,
    5000: 500.0,
    10000: 1000.0,
}


def _normalize_lead_name(raw_name: str) -> Optional[str]:
    s = str(raw_name).strip()
    # Strip unit suffixes like "I(mV)", "V1 [uV]", "II_mv"
    s = re.sub(r"[\(\[\{][^)\]\}]+[\)\]\}]", "", s)
    s = re.sub(r"[_/\-\s]+(mv|uv|µv|v)$", "", s, flags=re.IGNORECASE)
    key = re.sub(r"[^a-zA-Z0-9]", "", s).lower()
    return _LEAD_ALIAS_TO_CANON.get(key)


def _extract_unit_from_text(text: str) -> Optional[str]:
    low = str(text).lower()
    if re.search(r"(\buv\b|\bµv\b|microvolt)", low):
        return "uV"
    if re.search(r"(\bmv\b|millivolt)", low):
        return "mV"
    if re.search(r"(\(\s*v\s*\)|\[\s*v\s*\]|\bvolt\b|\bvolts\b)", low):
        return "V"
    return None


def _extract_fs_from_text(text: str) -> Optional[float]:
    m = re.search(
        r"(?:fs|fs_hz|sampling[_\s-]*rate|sample[_\s-]*rate|srate|freq(?:uency)?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        val = float(m.group(1))
        if 50.0 <= val <= 4000.0:
            return val
    m2 = re.search(r"\b([0-9]{2,4}(?:\.[0-9]+)?)\s*hz\b", text, flags=re.IGNORECASE)
    if m2:
        val = float(m2.group(1))
        if 50.0 <= val <= 4000.0:
            return val
    return None


def _reorder_leads_if_mapped(
    arr_12xL: np.ndarray,
    lead_names: Optional[List[str]],
) -> Tuple[np.ndarray, bool, Optional[List[str]]]:
    """Reorder [12, L] into canonical [I..V6] if all 12 canonical leads are uniquely identified."""
    if not lead_names or len(lead_names) != 12:
        return arr_12xL, False, None
    mapped = [_normalize_lead_name(n) for n in lead_names]
    if any(m is None for m in mapped) or len(set(mapped)) != 12:
        return arr_12xL, False, None
    if mapped == CANONICAL_LEADS:
        return arr_12xL, False, mapped
    idx_map = {name: i for i, name in enumerate(mapped)}
    order = [idx_map[c] for c in CANONICAL_LEADS]
    return arr_12xL[order, :], True, mapped


def _squeeze_to_12xL(raw: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Normalize (12, L), (L, 12), (1, 12, L), or (12, L, 1) -> (12, L), returning (arr, transposed)."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim == 3:
        if x.shape[0] == 1:
            x = x[0]
        elif x.shape[-1] == 1:
            x = x[:, :, 0]
    if x.ndim != 2:
        raise ValueError(f"Expected 2D 12-lead ECG array, got shape {x.shape}")
    if x.shape[0] == 12:
        return x, False
    if x.shape[1] == 12:
        return x.T, True
    raise ValueError(f"Expected 12 leads along axis 0 or 1, got shape {x.shape}")


def _extract_scalar_float(val: Any) -> Optional[float]:
    try:
        arr = np.asarray(val).ravel()
        if arr.size == 1:
            f = float(arr[0])
            if np.isfinite(f):
                return f
    except Exception:
        pass
    return None


def _extract_str_list(val: Any) -> Optional[List[str]]:
    try:
        arr = np.asarray(val).ravel()
        out = []
        for item in arr:
            if isinstance(item, bytes):
                out.append(item.decode("utf-8", errors="ignore").strip())
            elif isinstance(item, np.ndarray) and item.size == 1:
                out.append(str(item.ravel()[0]).strip())
            else:
                out.append(str(item).strip())
        return out if out else None
    except Exception:
        return None


def infer_unit_spike_robust(raw_12xL: np.ndarray) -> Tuple[str, float, str]:
    """
    Spike-robust unit inference across 12 leads using median IQR and median P95 deviation.
    Returns (unit_name, scale_to_mv, reason).
    Immune to localized >=20 mV ADC rail saturation spikes so QC-3 is never bypassed.
    """
    fin_mask = np.isfinite(raw_12xL)
    if not np.any(fin_mask):
        return "mV", 1.0, "non-finite signal; kept raw scale for QC-1"

    iqrs: List[float] = []
    p95s: List[float] = []
    for c in range(raw_12xL.shape[0]):
        v = raw_12xL[c, fin_mask[c]]
        if v.size < 10:
            continue
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        iqrs.append(float(q75 - q25))
        p95s.append(float(np.percentile(np.abs(v - q50), 95)))

    if not p95s:
        return "mV", 1.0, "insufficient finite samples; kept mV"

    med_iqr = float(np.median(iqrs))
    med_p95 = float(np.median(p95s))

    # uV resting ECG: typical median IQR 20-400 uV, median P95 150-3500 uV
    if med_p95 >= 50.0 and med_iqr >= 5.0:
        return "uV", 1e-3, f"auto-detected uV -> mV (median P95={med_p95:.1f}, IQR={med_iqr:.1f})"

    # Volts resting ECG: typical median IQR 2e-5 to 4e-4 V, median P95 1.5e-4 to 3.5e-3 V
    if 1e-5 < med_p95 <= 0.02 and med_iqr <= 0.005:
        return "V", 1e3, f"auto-detected V -> mV (median P95={med_p95:.5f}, IQR={med_iqr:.5f})"

    return "mV", 1.0, f"auto-detected mV (median P95={med_p95:.3f}, IQR={med_iqr:.3f})"


def _infer_fs_when_auto(
    n_samples: int,
    meta_fs: Optional[float],
    meta_fs_source: Optional[str],
) -> Tuple[float, str]:
    """Resolve sampling rate in auto mode: file metadata > standard 10 s length grid > 500 Hz default."""
    if meta_fs is not None and 50.0 <= meta_fs <= 4000.0:
        return float(meta_fs), f"metadata ({meta_fs_source})"
    if n_samples in _STD_10S_LEN_TO_FS:
        inferred = _STD_10S_LEN_TO_FS[n_samples]
        if inferred == 500.0:
            return 500.0, "standard 500 Hz (5,000 samples = 10 s)"
        return inferred, f"inferred from 10 s standard length ({n_samples} samples -> {int(inferred)} Hz)"
    return 500.0, "default 500 Hz (no metadata)"


def _parse_csv_txt(content: bytes) -> Dict[str, Any]:
    text = content.decode("utf-8-sig", errors="ignore").strip()
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("Empty CSV/TXT ECG file.")

    meta_fs: Optional[float] = None
    meta_unit: Optional[str] = None
    comment_lines: List[str] = []
    data_lines: List[str] = []
    for ln in raw_lines:
        if ln.startswith("#") or ln.startswith("//"):
            comment_lines.append(ln)
        else:
            data_lines.append(ln)

    if comment_lines:
        joined_comments = " ".join(comment_lines)
        meta_fs = _extract_fs_from_text(joined_comments)
        meta_unit = _extract_unit_from_text(joined_comments)

    if not data_lines:
        raise ValueError("No numeric ECG rows found in CSV/TXT file.")

    # Auto-detect delimiter
    sample_ln = data_lines[min(1, len(data_lines) - 1)]
    if "\t" in sample_ln:
        delim = "\t"
    elif ";" in sample_ln and "," not in sample_ln:
        delim = ";"
    elif "," in sample_ln:
        delim = ","
    else:
        delim = None  # whitespace

    first_tokens = [tok.strip() for tok in (data_lines[0].split(delim) if delim else data_lines[0].split())]
    has_header = False
    try:
        [float(tok) for tok in first_tokens if tok != ""]
    except ValueError:
        has_header = True

    header_tokens = first_tokens if has_header else None
    if header_tokens:
        hdr_text = " ".join(header_tokens)
        if meta_fs is None:
            meta_fs = _extract_fs_from_text(hdr_text)
        if meta_unit is None:
            meta_unit = _extract_unit_from_text(hdr_text)

    body = "\n".join(data_lines[1:] if has_header else data_lines)
    arr = np.loadtxt(io.StringIO(body), delimiter=delim, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D numeric table in CSV/TXT, got shape {arr.shape}")

    time_col_stripped = False
    meta_fs_source = "csv_header" if meta_fs is not None else None
    lead_names: Optional[List[str]] = None

    # Check for 13-column [time, 12 leads] table
    if arr.shape[1] == 13 and arr.shape[0] >= 100:
        t_col = arr[:, 0]
        dt = np.diff(t_col)
        if np.all(np.isfinite(dt)) and np.all(dt > 0):
            med_dt = float(np.median(dt))
            if med_dt > 0:
                # Distinguish seconds (e.g. 0.002 s -> 500 Hz) vs milliseconds (e.g. 2.0 ms -> 500 Hz)
                fs_est = (1000.0 / med_dt) if med_dt >= 0.25 else (1.0 / med_dt)
                if 50.0 <= fs_est <= 4000.0:
                    meta_fs = round(fs_est, 2)
                    meta_fs_source = "csv_time_column"
            arr = arr[:, 1:]
            time_col_stripped = True
            if header_tokens and len(header_tokens) == 13:
                lead_names = header_tokens[1:]
    elif header_tokens and len(header_tokens) == 12:
        lead_names = header_tokens

    sig_12xL, transposed = _squeeze_to_12xL(arr)
    return {
        "raw_12xL": sig_12xL,
        "transposed": transposed,
        "lead_names": lead_names,
        "meta_fs": meta_fs,
        "meta_fs_source": meta_fs_source,
        "meta_unit": meta_unit,
        "meta_unit_source": "csv_header" if meta_unit else None,
        "time_col_stripped": time_col_stripped,
    }


def _parse_npz(content: bytes) -> Dict[str, Any]:
    d = np.load(io.BytesIO(content), allow_pickle=False)
    sig_arr = None
    for k in ["signal", "signals", "ecg", "x", "val", "data"]:
        if k in d:
            cand = d[k]
            if isinstance(cand, np.ndarray) and cand.ndim in (2, 3) and 12 in cand.shape:
                sig_arr = cand
                break
    if sig_arr is None:
        for k in d.keys():
            cand = d[k]
            if isinstance(cand, np.ndarray) and cand.ndim in (2, 3) and 12 in cand.shape:
                sig_arr = cand
                break
    if sig_arr is None:
        raise ValueError("No 12-lead ECG array found inside .npz file.")

    meta_fs = None
    meta_fs_source = None
    for fk in ["fs", "fs_hz", "sampling_rate", "sample_rate", "hz", "freq", "srate"]:
        if fk in d:
            val = _extract_scalar_float(d[fk])
            if val is not None and 50.0 <= val <= 4000.0:
                meta_fs = val
                meta_fs_source = f"npz:{fk}"
                break

    meta_unit = None
    meta_unit_source = None
    for uk in ["unit", "units", "amplitude_unit"]:
        if uk in d:
            sl = _extract_str_list(d[uk])
            if sl:
                u = _extract_unit_from_text(" ".join(sl))
                if u:
                    meta_unit = u
                    meta_unit_source = f"npz:{uk}"
                    break

    lead_names = None
    for lk in ["leads", "lead_names", "sig_name", "channels"]:
        if lk in d:
            sl = _extract_str_list(d[lk])
            if sl and len(sl) == 12:
                lead_names = sl
                break

    sig_12xL, transposed = _squeeze_to_12xL(sig_arr)
    return {
        "raw_12xL": sig_12xL,
        "transposed": transposed,
        "lead_names": lead_names,
        "meta_fs": meta_fs,
        "meta_fs_source": meta_fs_source,
        "meta_unit": meta_unit,
        "meta_unit_source": meta_unit_source,
        "time_col_stripped": False,
    }


def _parse_mat(content: bytes) -> Dict[str, Any]:
    md = scipy.io.loadmat(io.BytesIO(content))
    sig_arr = None
    meta_fs = None
    meta_fs_source = None
    meta_unit = None
    meta_unit_source = None
    lead_names = None

    for k in ["val", "ECG", "ecg", "signal", "signals", "data"]:
        if k in md:
            v = md[k]
            if hasattr(v, "dtype") and v.dtype.names:
                if "data" in v.dtype.names:
                    sig_arr = v["data"][0, 0]
                for fk in ["fs", "Fs", "sampling_rate", "freq"]:
                    if fk in v.dtype.names:
                        val = _extract_scalar_float(v[fk][0, 0])
                        if val is not None and 50.0 <= val <= 4000.0:
                            meta_fs = val
                            meta_fs_source = f"mat:{k}.{fk}"
                            break
                if sig_arr is not None:
                    break
            elif isinstance(v, np.ndarray) and v.ndim in (2, 3) and 12 in v.shape:
                sig_arr = v
                break

    if sig_arr is None:
        for k, v in md.items():
            if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim in (2, 3) and 12 in v.shape:
                sig_arr = v
                break
    if sig_arr is None:
        raise ValueError("No 12-lead 2D signal array found inside .mat file.")

    if meta_fs is None:
        for fk in ["fs", "Fs", "FS", "fs_hz", "sampling_rate", "sample_rate", "freq"]:
            if fk in md:
                val = _extract_scalar_float(md[fk])
                if val is not None and 50.0 <= val <= 4000.0:
                    meta_fs = val
                    meta_fs_source = f"mat:{fk}"
                    break

    for uk in ["unit", "units"]:
        if uk in md:
            sl = _extract_str_list(md[uk])
            if sl:
                u = _extract_unit_from_text(" ".join(sl))
                if u:
                    meta_unit = u
                    meta_unit_source = f"mat:{uk}"
                    break

    for lk in ["leads", "lead_names", "sig_name"]:
        if lk in md:
            sl = _extract_str_list(md[lk])
            if sl and len(sl) == 12:
                lead_names = sl
                break

    sig_12xL, transposed = _squeeze_to_12xL(sig_arr)
    return {
        "raw_12xL": sig_12xL,
        "transposed": transposed,
        "lead_names": lead_names,
        "meta_fs": meta_fs,
        "meta_fs_source": meta_fs_source,
        "meta_unit": meta_unit,
        "meta_unit_source": meta_unit_source,
        "time_col_stripped": False,
    }


def _parse_npy(content: bytes) -> Dict[str, Any]:
    arr = np.load(io.BytesIO(content), allow_pickle=False)
    sig_12xL, transposed = _squeeze_to_12xL(arr)
    return {
        "raw_12xL": sig_12xL,
        "transposed": transposed,
        "lead_names": None,
        "meta_fs": None,
        "meta_fs_source": None,
        "meta_unit": None,
        "meta_unit_source": None,
        "time_col_stripped": False,
    }


def parse_wfdb_files(named_contents: List[Tuple[str, bytes]]) -> Dict[str, Any]:
    """Parse uploaded WFDB (.hea + .dat/.mat) pair and extract exact fs, units, and lead order."""
    with tempfile.TemporaryDirectory() as tmpdir:
        hea_base = None
        for name, data in named_contents:
            safe_name = os.path.basename(name)
            out_p = os.path.join(tmpdir, safe_name)
            with open(out_p, "wb") as fp:
                fp.write(data)
            if safe_name.lower().endswith(".hea"):
                hea_base = os.path.splitext(out_p)[0]
        if hea_base is None:
            raise ValueError("Missing .hea header file in WFDB upload.")
        sig, info = wfdb.rdsamp(hea_base)
        sig_12xL, transposed = _squeeze_to_12xL(sig.T)
        actual_fs = float(info.get("fs", 500.0))
        units = info.get("units") or []
        norm_units = {str(u).strip().lower() for u in units if u}
        meta_unit = None
        if norm_units in ({"uv"}, {"µv"}):
            meta_unit = "uV"
        elif norm_units == {"v"}:
            meta_unit = "V"
        elif "mv" in norm_units:
            meta_unit = "mV"
        lead_names = [str(s) for s in (info.get("sig_name") or [])] or None
        return {
            "record_id": os.path.basename(hea_base),
            "raw_12xL": sig_12xL,
            "transposed": transposed,
            "lead_names": lead_names,
            "meta_fs": actual_fs,
            "meta_fs_source": "wfdb_header",
            "meta_unit": meta_unit,
            "meta_unit_source": "wfdb_header" if meta_unit else None,
            "time_col_stripped": False,
        }


def parse_single_digital_ecg(filename: str, content: bytes) -> Dict[str, Any]:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".npy":
        parsed = _parse_npy(content)
    elif ext == ".npz":
        parsed = _parse_npz(content)
    elif ext == ".mat":
        parsed = _parse_mat(content)
    elif ext in {".csv", ".tsv", ".txt"}:
        parsed = _parse_csv_txt(content)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    parsed["record_id"] = os.path.basename(filename or "uploaded_ecg")
    return parsed


def adapt_parsed_ecg(
    parsed: Dict[str, Any],
    user_fs_hz: Optional[float] = None,
    user_unit: str = "auto",
) -> Tuple[np.ndarray, float, str, Dict[str, Any]]:
    """
    Finalize lead ordering, sampling rate, and amplitude unit adaptation.
    Returns (sig_12xL_float32_in_mv, resolved_fs_hz, resolved_unit_tag, adaptation_report).
    Note: unit scaling is applied here (producing physical mV) so engine13 receives unit='mV'
    and runs strict QC-1..4 before diagnostic bandpass filtering.
    """
    raw = parsed["raw_12xL"].astype(np.float64, copy=False)
    raw, leads_reordered, orig_leads = _reorder_leads_if_mapped(raw, parsed.get("lead_names"))

    # 1. Sampling rate resolution
    if user_fs_hz is not None and user_fs_hz > 0:
        resolved_fs = float(user_fs_hz)
        fs_source = "user_specified"
    else:
        resolved_fs, fs_source = _infer_fs_when_auto(
            n_samples=int(raw.shape[1]),
            meta_fs=parsed.get("meta_fs"),
            meta_fs_source=parsed.get("meta_fs_source"),
        )

    # 2. Amplitude unit resolution -> convert to physical mV
    u_req = (user_unit or "auto").strip()
    if u_req in {"mV", "uV", "V"}:
        unit_name = u_req
        scale = 1e-3 if u_req == "uV" else (1e3 if u_req == "V" else 1.0)
        unit_source = f"user_specified ({u_req})"
    elif parsed.get("meta_unit") in {"mV", "uV", "V"}:
        unit_name = parsed["meta_unit"]
        scale = 1e-3 if unit_name == "uV" else (1e3 if unit_name == "V" else 1.0)
        unit_source = f"metadata ({parsed.get('meta_unit_source')}: {unit_name})"
    else:
        unit_name, scale, unit_source = infer_unit_spike_robust(raw)

    scaled_mv = (raw * scale).astype(np.float32)

    actions_en: List[str] = []
    actions_zh: List[str] = []
    if parsed.get("transposed"):
        actions_en.append("transposed (L×12 → 12×L)")
        actions_zh.append("已自动转置为 12×L")
    if parsed.get("time_col_stripped"):
        actions_en.append("stripped time column")
        actions_zh.append("已剥离时间列")
    if leads_reordered:
        actions_en.append("reordered leads to I–V6")
        actions_zh.append("已按标准 I–V6 重排导联")
    if abs(resolved_fs - 500.0) > 1e-3:
        actions_en.append(f"resampled {resolved_fs:g} Hz → 500 Hz")
        actions_zh.append(f"已从 {resolved_fs:g} Hz 重采样至 500 Hz")
    if unit_name != "mV":
        actions_en.append(f"scaled {unit_name} → mV")
        actions_zh.append(f"已将 {unit_name} 换算为物理 mV")

    report = {
        "orig_samples": int(raw.shape[1]),
        "resolved_fs_hz": round(resolved_fs, 2),
        "fs_source": fs_source,
        "resolved_unit": unit_name,
        "unit_source": unit_source,
        "transposed": bool(parsed.get("transposed", False)),
        "time_col_stripped": bool(parsed.get("time_col_stripped", False)),
        "leads_reordered": bool(leads_reordered),
        "orig_lead_order": orig_leads if leads_reordered else None,
        "actions_en": actions_en,
        "actions_zh": actions_zh,
    }
    return scaled_mv, resolved_fs, unit_source, report
