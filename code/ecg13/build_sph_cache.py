"""
D3 Step 1: Build standalone SPH external validation physical mV HDF5 cache
(`O:\ECG AI project\data\AfterPolish\_cache_sph\sph_0p05_150hz_mv.h5`) covering the exact
union of SPH Primary 13-class (21,275) and SPH All-Comers QC-pass (24,515) records (24,594 unique).

Uses the EXACT same `_filter_full_mv` (full-record DC removal + 2nd-order Butterworth zero-phase
0.05-150 Hz sosfiltfilt) imported from `ecg13.build_waveform_cache` and performs full S2 physical
consistency verification (Einthoven, Goldberger, and pure NORM Lead-II R-wave median & IQR).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.build_waveform_cache import (
    CANONICAL_LEADS_STD,
    FILTER_ORDER,
    FS_HZ,
    HIGHCUT_HZ,
    LOWCUT_HZ,
    _filter_full_mv,
)

SPH_TAR = r"O:\ECG AI project\data\sph\records.tar.gz"
SPH_PRIMARY_CSV = r"O:\ECG AI project\data\AfterPolish\sph\sph_cleaned_13class.csv"
SPH_ALLCOMERS_CSV = r"O:\ECG AI project\data\AfterPolish\sph\sph_all_comers_cohort.csv"
LOCK_MANIFEST = r"O:\ECG AI project\runs\pre_unblinding_lock_manifest.json"
OUT_DIR = r"O:\ECG AI project\data\AfterPolish\_cache_sph"
OUT_H5 = os.path.join(OUT_DIR, "sph_0p05_150hz_mv.h5")
OUT_META = os.path.join(OUT_DIR, "sph_cache_s2_audit.json")


def main() -> None:
    if not os.path.exists(LOCK_MANIFEST):
        raise RuntimeError(f"Refusing to unblind SPH: lock manifest missing at {LOCK_MANIFEST}")

    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    df_p = pd.read_csv(SPH_PRIMARY_CSV, usecols=["record_id", "tar_member", "label_NORM"])
    df_a = pd.read_csv(SPH_ALLCOMERS_CSV, usecols=["record_id", "tar_member", "qc_pass"])
    df_a_qc = df_a[df_a["qc_pass"] == True]

    norm_members = set(df_p.loc[df_p["label_NORM"] == 1, "tar_member"].tolist())
    union_members = sorted(set(df_p["tar_member"]).union(set(df_a_qc["tar_member"])))
    member_to_idx = {m: i for i, m in enumerate(union_members)}
    n_total = len(union_members)
    print(f"Building SPH physical mV cache for {n_total:,} unique records (Primary 21,275 U AllComers-QC 24,515)...", flush=True)

    signals_list: List[np.ndarray] = [None] * n_total  # type: ignore
    eint_res_uv: List[float] = []
    gold_res_uv: List[float] = []
    norm_r_amp_uv: List[float] = []

    found = 0
    with tarfile.open(SPH_TAR, "r:*") as tf:
        for m in tf:
            idx = member_to_idx.get(m.name, None)
            if idx is None:
                continue
            raw = tf.extractfile(m).read()
            with h5py.File(io.BytesIO(raw), "r") as hf:
                arr = hf["ecg"][:].astype(np.float64)  # already in physical mV, shape (12, L)
            if arr.shape[0] != 12 and arr.shape[1] == 12:
                arr = arr.T
            filt = _filter_full_mv(arr)  # float32 (12, L) in physical mV
            signals_list[idx] = filt

            # S2 physical audit on centered 10s
            L = filt.shape[1]
            c0 = (L - 5000) // 2
            w = filt[:, c0 : c0 + 5000].astype(np.float64)
            eint = np.median(np.abs(w[1] - (w[0] + w[2]))) * 1000.0
            gold = np.median(np.abs(w[3] + 0.5 * (w[0] + w[1]))) * 1000.0
            eint_res_uv.append(float(eint))
            gold_res_uv.append(float(gold))
            if m.name in norm_members:
                # 99.5th percentile positive peak on Lead II as robust R-wave amplitude proxy in uV
                norm_r_amp_uv.append(float(np.percentile(w[1], 99.5) * 1000.0))

            found += 1
            if found % 5000 == 0 or found == n_total:
                print(f"  Processed {found:,}/{n_total:,} ({time.time()-t0:.1f}s)", flush=True)

    if found != n_total:
        raise RuntimeError(f"Expected {n_total} members, found {found}")

    lengths = np.array([s.shape[1] for s in signals_list], dtype=np.int32)
    offsets = np.zeros(n_total + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths, dtype=np.int64)
    center_starts = offsets[:-1] + (lengths - 5000) // 2
    total_samples = int(offsets[-1])

    s2_summary = {
        "n_records": int(n_total),
        "einthoven_ii_median_uv": round(float(np.median(eint_res_uv)), 3),
        "einthoven_ii_p99_uv": round(float(np.percentile(eint_res_uv, 99)), 3),
        "goldberger_avr_median_uv": round(float(np.median(gold_res_uv)), 3),
        "goldberger_avr_p99_uv": round(float(np.percentile(gold_res_uv, 99)), 3),
        "pure_norm_n": int(len(norm_r_amp_uv)),
        "pure_norm_lead2_r_amp_median_uv": round(float(np.median(norm_r_amp_uv)), 1),
        "pure_norm_lead2_r_amp_iqr_uv": [
            round(float(np.percentile(norm_r_amp_uv, 25)), 1),
            round(float(np.percentile(norm_r_amp_uv, 75)), 1),
        ],
    }

    with h5py.File(OUT_H5, "w") as hf:
        ds = hf.create_dataset("signals", shape=(12, total_samples), dtype=np.float32)
        for i, sig in enumerate(signals_list):
            ds[:, offsets[i] : offsets[i + 1]] = sig
        hf.create_dataset("offsets", data=offsets)
        hf.create_dataset("center10s_starts", data=center_starts)
        hf.create_dataset("n_samples", data=lengths)
        dt_str = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("tar_members", data=np.array(union_members, dtype=object), dtype=dt_str)

        hf.attrs["schema_version"] = "ecg13_h5_v1"
        hf.attrs["cohort"] = "sph_external_validation"
        hf.attrs["unit"] = "mV"
        hf.attrs["fs_hz"] = FS_HZ
        hf.attrs["lead_order"] = ",".join(CANONICAL_LEADS_STD)
        hf.attrs["filter_type"] = "butter_sos_zero_phase_sosfiltfilt"
        hf.attrs["filter_order"] = FILTER_ORDER
        hf.attrs["bandpass_hz"] = f"{LOWCUT_HZ}-{HIGHCUT_HZ}"
        hf.attrs["s2_verification_summary_json"] = json.dumps(s2_summary)

    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(
            {
                "h5_path": OUT_H5,
                "size_gb": round(os.path.getsize(OUT_H5) / (1024**3), 3),
                "total_samples": total_samples,
                "s2_verification": s2_summary,
                "elapsed_s": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )

    print("\n=== SPH Physical mV Cache & S2 Verification Complete ===", flush=True)
    print(json.dumps(s2_summary, indent=2), flush=True)
    print(f"Saved {OUT_H5} ({os.path.getsize(OUT_H5)/(1024**3):.3f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
