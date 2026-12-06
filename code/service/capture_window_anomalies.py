# -*- coding: utf-8 -*-
"""
capture_window_anomalies.py
Standalone CLI for scanning long (>=10 s) 12-lead ECG files with Protocol 2
multi-window aggregation (max: 2AVB/PVC/PAC, mean: 9 sustained, min: NORM) while
automatically capturing every anomalous 10 s sub-window—specifically surfacing
transient sustained-class episodes that could otherwise be diluted below threshold
under multi-window mean pooling.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .adaptive_io import adapt_parsed_ecg, parse_single_digital_ecg, parse_wfdb_files
from .config import TARGET_FS, TARGET_LEN
from .engine13 import (
    CLASSES_13,
    HybridECG13Engine,
    PAROXYSMAL_CLASSES,
    SUSTAINED_CLASSES,
    apply_diagnostic_bandpass_mv,
    get_engine,
    harmonize_raw_to_500hz_mv,
)

DIGITAL_EXTS = {".npy", ".npz", ".mat", ".csv", ".tsv", ".txt"}


def discover_ecg_inputs(target: Path) -> List[Tuple[str, Path, List[Path]]]:
    """Return list of (kind['wfdb'|'digital'], primary_path, companion_paths)."""
    if target.is_file():
        ext = target.suffix.lower()
        if ext == ".hea":
            comps = [target]
            for c_ext in (".dat", ".mat"):
                cand = target.with_suffix(c_ext)
                if cand.exists():
                    comps.append(cand)
            return [("wfdb", target, comps)]
        if ext in DIGITAL_EXTS:
            return [("digital", target, [target])]
        raise ValueError(f"Unsupported ECG file extension: {target}")

    if not target.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    all_files = sorted(p for p in target.rglob("*") if p.is_file())
    wfdb_stems = {p.with_suffix("") for p in all_files if p.suffix.lower() == ".hea"}

    items: List[Tuple[str, Path, List[Path]]] = []
    for p in all_files:
        ext = p.suffix.lower()
        if ext == ".hea":
            comps = [p]
            for c_ext in (".dat", ".mat"):
                cand = p.with_suffix(c_ext)
                if cand.exists():
                    comps.append(cand)
            items.append(("wfdb", p, comps))
        elif ext in DIGITAL_EXTS:
            if ext == ".mat" and p.with_suffix("") in wfdb_stems:
                continue
            items.append(("digital", p, [p]))
    return items


def load_ecg_item(
    kind: str,
    primary_path: Path,
    companion_paths: List[Path],
    user_fs_hz: Optional[float],
    user_unit: str,
) -> Tuple[np.ndarray, float, str, Dict]:
    """Load and standardize a WFDB or digital ECG item via adaptive_io."""
    if kind == "wfdb":
        named = [(p.name, p.read_bytes()) for p in companion_paths]
        parsed = parse_wfdb_files(named)
    else:
        parsed = parse_single_digital_ecg(primary_path.name, primary_path.read_bytes())
    sig_mv, resolved_fs, _, adapt_report = adapt_parsed_ecg(
        parsed, user_fs_hz=user_fs_hz, user_unit=user_unit
    )
    return sig_mv, resolved_fs, parsed["record_id"], adapt_report


def scan_and_capture(
    engine: HybridECG13Engine,
    input_path: Path,
    out_dir: Path,
    operating_point: str = "f1",
    user_fs_hz: Optional[float] = None,
    user_unit: str = "auto",
    hr_low: float = 60.0,
    hr_high: float = 100.0,
    rr_thresh_ms: float = 160.0,
    rr_hard_override: bool = False,
    export_clips_dir: Optional[Path] = None,
) -> Dict:
    """Analyze discovered ECG files and export all captured abnormal 10 s windows."""
    items = discover_ecg_inputs(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if export_clips_dir is not None:
        export_clips_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: List[Dict] = []
    json_records: List[Dict] = []
    n_transient_diluted = 0
    n_paroxysmal_captured = 0

    for kind, primary_path, comps in items:
        sig_mv, resolved_fs, record_id, adapt_report = load_ecg_item(
            kind, primary_path, comps, user_fs_hz=user_fs_hz, user_unit=user_unit
        )
        res = engine.analyze(
            raw_sig=sig_mv,
            record_id=record_id,
            source=f"cli_{kind}",
            fs_hz=resolved_fs,
            unit="mV",
            already_filtered=False,
            operating_point=operating_point,
            hr_low=hr_low,
            hr_high=hr_high,
            rr_thresh_ms=rr_thresh_ms,
            rr_hard_override=rr_hard_override,
            top_k=5,
            adaptation_report=adapt_report,
        )

        sm = res["signal_meta"]
        hr = res["hr_module"]
        probs = res["probabilities"]
        abn_wins = sm.get("abnormal_windows", [])
        t_alerts = sm.get("transient_window_alerts", [])

        parox_hits = [c for c in res["final_labels"] if c in PAROXYSMAL_CLASSES]
        if parox_hits:
            n_paroxysmal_captured += 1
        if t_alerts:
            n_transient_diluted += len(t_alerts)

        # Prepare filtered 500 Hz mV signal once only if exporting abnormal window clips
        filt_500 = None
        if export_clips_dir is not None and abn_wins:
            raw_500, _ = harmonize_raw_to_500hz_mv(sig_mv, fs_hz=resolved_fs, unit="mV")
            filt_500 = apply_diagnostic_bandpass_mv(raw_500, already_filtered=False)

        for aw in abn_wins:
            trig_cls = aw["triggered_classes"]
            diluted_cls = aw.get("diluted_by_mean_classes", [])
            capture_mode = "MEAN_DILUTED_TRANSIENT" if diluted_cls else "RECORD_TRIGGERED"
            clip_rel = ""
            if filt_500 is not None:
                st = int(aw["start_sample"])
                clip = filt_500[:, st : st + TARGET_LEN]
                safe_id = Path(record_id).stem.replace(" ", "_")
                clip_name = f"{safe_id}_w{aw['window_index']:02d}_{aw['start_s']:.1f}s.npz"
                clip_path = export_clips_dir / clip_name
                np.savez_compressed(
                    clip_path,
                    signal_mv=clip,
                    fs_hz=np.float32(TARGET_FS),
                    start_s=np.float32(aw["start_s"]),
                    end_s=np.float32(aw["end_s"]),
                    triggered_classes=np.array(trig_cls),
                    diluted_classes=np.array(diluted_cls),
                )
                clip_rel = str(clip_path)

            csv_rows.append({
                "file": str(primary_path),
                "record_id": record_id,
                "duration_s": sm.get("duration_s"),
                "windows_evaluated": sm.get("windows_evaluated"),
                "record_final_labels": "|".join(res["final_labels"]),
                "hr_bpm": hr.get("hr_bpm"),
                "window_index": aw["window_index"],
                "window_start_s": aw["start_s"],
                "window_end_s": aw["end_s"],
                "capture_mode": capture_mode,
                "window_triggered_classes": "|".join(trig_cls),
                "diluted_by_mean_classes": "|".join(diluted_cls),
                "window_triggered_probs": json.dumps(aw["triggered_probs"], ensure_ascii=False),
                "record_agg_probs_for_window_classes": json.dumps(
                    {c: probs[c] for c in trig_cls}, ensure_ascii=False
                ),
                "clip_path": clip_rel,
            })

        json_records.append({
            "file": str(primary_path),
            "record_id": record_id,
            "operating_point": operating_point,
            "duration_s": sm.get("duration_s"),
            "windows_evaluated": sm.get("windows_evaluated"),
            "windows_qc_rejected": sm.get("windows_qc_rejected"),
            "protocol": sm.get("protocol"),
            "final_labels": res["final_labels"],
            "probabilities": probs,
            "hr_module": hr,
            "abnormal_windows": abn_wins,
            "transient_window_alerts": t_alerts,
        })

    csv_path = out_dir / "captured_window_anomalies.csv"
    fieldnames = [
        "file",
        "record_id",
        "duration_s",
        "windows_evaluated",
        "record_final_labels",
        "hr_bpm",
        "window_index",
        "window_start_s",
        "window_end_s",
        "capture_mode",
        "window_triggered_classes",
        "diluted_by_mean_classes",
        "window_triggered_probs",
        "record_agg_probs_for_window_classes",
        "clip_path",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "files_scanned": len(items),
        "operating_point": operating_point,
        "paroxysmal_max_classes": sorted(PAROXYSMAL_CLASSES),
        "sustained_mean_classes": sorted(SUSTAINED_CLASSES),
        "abnormal_windows_captured": len(csv_rows),
        "records_with_paroxysmal_capture": n_paroxysmal_captured,
        "transient_mean_diluted_alerts": n_transient_diluted,
        "csv_path": str(csv_path),
        "records": json_records,
    }
    json_path = out_dir / "captured_window_anomalies.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Auto-capture abnormal 10 s sub-windows across multi-window 12-lead ECGs "
            "(Protocol 2: max for 2AVB/PVC/PAC, mean for 9 sustained + transient window alert)."
        )
    )
    parser.add_argument("--input", required=True, help="Path to an ECG file or directory of ECG files.")
    parser.add_argument("--out-dir", default="outputs/window_anomaly_capture", help="Directory for CSV/JSON reports.")
    parser.add_argument("--operating-point", choices=["f1", "spec90", "spec95"], default="f1")
    parser.add_argument("--fs-hz", type=float, default=None, help="Override sampling rate in Hz (default: auto).")
    parser.add_argument("--unit", choices=["auto", "mV", "uV", "V"], default="auto")
    parser.add_argument("--hr-low", type=float, default=60.0)
    parser.add_argument("--hr-high", type=float, default=100.0)
    parser.add_argument("--rr-thresh-ms", type=float, default=160.0)
    parser.add_argument("--rr-hard-override", action="store_true")
    parser.add_argument(
        "--export-clips-dir",
        default=None,
        help="Optional directory to save captured 10 s [12, 5000] physical mV window clips as .npz.",
    )
    args = parser.parse_args()

    engine = get_engine()
    summary = scan_and_capture(
        engine=engine,
        input_path=Path(args.input),
        out_dir=Path(args.out_dir),
        operating_point=args.operating_point,
        user_fs_hz=args.fs_hz,
        user_unit=args.unit,
        hr_low=args.hr_low,
        hr_high=args.hr_high,
        rr_thresh_ms=args.rr_thresh_ms,
        rr_hard_override=args.rr_hard_override,
        export_clips_dir=Path(args.export_clips_dir) if args.export_clips_dir else None,
    )
    print(
        f"[AutoWindowCapture] Scanned {summary['files_scanned']} file(s) | "
        f"Captured {summary['abnormal_windows_captured']} abnormal 10 s windows | "
        f"Mean-diluted transient alerts: {summary['transient_mean_diluted_alerts']} | "
        f"Report: {summary['csv_path']}"
    )


if __name__ == "__main__":
    main()
