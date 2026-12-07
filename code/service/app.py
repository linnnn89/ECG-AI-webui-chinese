# -*- coding: utf-8 -*-
"""
app.py
FastAPI backend for the 13-Class Hierarchical Hybrid 12-Lead ECG Interpretation WebUI (v2.1).
Integrates:
  - 5-fold SE-ResNet1D (500 Hz, physical mV, 0.05-150 Hz zero-phase diagnostic filter)
  - Per-class 2-parameter Platt recalibration & Protocol 2 mechanism-specific multi-window pooling
  - Standalone deterministic ventricular-rate / RR-interval rule module (wfdb XQRS)
  - Stage 2 CaseBank v2 multi-granularity hubness-corrected retrieval (penultimate PCA + median/outlier beat + CSLS)
"""

from __future__ import annotations

import io
import os
import tempfile
from typing import List, Optional

import numpy as np
import scipy.io
import wfdb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .adaptive_io import adapt_parsed_ecg, parse_single_digital_ecg, parse_wfdb_files
from .config import (
    DIGITIZER_BACKEND,
    MIN_DIGITIZED_FINITE_FRACTION,
    MIN_DIGITIZED_LEAD_COUNT,
    MIN_DIGITIZED_LEAD_FINITE_FRACTION,
    ROOT,
    SE_RESNET1D_DIR,
)
from .digitize import DigitiseError, backend_status, digitize_image
from .engine13 import CLASS_NAMES, CLASSES_13, OOS_NAMES, get_engine
from .layout import Layout, detect_layout

APP = FastAPI(
    title="CardioHybrid 13 — 12-Lead ECG Interpretation Service",
    version="2.1.0",
)

PTB = os.path.join(ROOT, "data", "ptbxl")
WFDB_R = os.path.join(PTB, "wfdb")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per uploaded ECG file


def _wfdb_unit_from_info(info: dict) -> str:
    """Detect physical unit from WFDB header to avoid misclassifying >25 mV saturated leads as uV."""
    units = info.get("units") or []
    norm_units = {str(u).strip().lower() for u in units if u}
    if norm_units == {"uv"} or norm_units == {"µv"}:
        return "uV"
    if "mv" in norm_units:
        return "mV"
    return "auto"


def _parse_optional_fs(fs_raw: Optional[str]) -> Optional[float]:
    if fs_raw is None:
        return None
    s = str(fs_raw).strip().lower()
    if not s or s in {"auto", "none", "0", "0.0"}:
        return None
    val = float(s)
    if val <= 0:
        return None
    if not (50.0 <= val <= 4000.0):
        raise ValueError(f"Sampling rate out of supported range (50-4000 Hz): {val}")
    return val


@APP.get("/health")
@APP.get("/api/system_info")
def system_info():
    eng = get_engine()
    return {
        "status": "ok",
        "version": "2.0.0",
        "architecture": "SE-ResNet1D (5-fold ensemble, 16.8M params, 500 Hz, physical mV)",
        "device": str(eng.device),
        "classes": CLASSES_13,
        "class_names": CLASS_NAMES,
        "oos_names": OOS_NAMES,
        "thresholds": eng.thresholds,
        "model_dir": SE_RESNET1D_DIR,
        "casebank": {
            "enabled": eng.cb_loaded,
            "reference_pool_size": int(len(eng.cb_data["record_ids"])) if eng.cb_loaded else 0,
        },
        "digitizer": backend_status(),
    }


@APP.get("/digitizer_status")
def digitizer_status():
    return backend_status()


@APP.get("/api/demo_samples")
def demo_samples():
    eng = get_engine()
    return {"samples": eng.demos}


@APP.get("/api/casebank_waveform/{pool_idx}")
def casebank_waveform(pool_idx: int):
    eng = get_engine()
    try:
        return eng.get_casebank_waveform(pool_idx)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class DemoInferReq(BaseModel):
    demo_id: str
    operating_point: str = "f1"
    hr_low: float = 60.0
    hr_high: float = 100.0
    rr_thresh_ms: float = 160.0
    rr_hard_override: bool = False
    top_k: int = 10


@APP.post("/api/infer_demo")
def infer_demo(req: DemoInferReq):
    eng = get_engine()
    if req.demo_id not in eng.demo_signals:
        raise HTTPException(status_code=404, detail=f"Demo sample not found: {req.demo_id}")
    meta = next(d for d in eng.demos if d["demo_id"] == req.demo_id)
    sig = eng.demo_signals[req.demo_id]
    return eng.analyze(
        raw_sig=sig,
        record_id=meta["record_id"],
        source="demo_ptbxl_f10",
        fs_hz=500.0,
        unit="mV",
        already_filtered=True,
        operating_point=req.operating_point,
        hr_low=req.hr_low,
        hr_high=req.hr_high,
        rr_thresh_ms=req.rr_thresh_ms,
        rr_hard_override=req.rr_hard_override,
        top_k=req.top_k,
        gt_labels=meta["gt_labels"],
    )


@APP.post("/api/infer_upload")
async def infer_upload(
    files: List[UploadFile] = File(...),
    fs_hz: Optional[str] = Form("auto"),
    unit: str = Form("auto"),
    operating_point: str = Form("f1"),
    hr_low: float = Form(60.0),
    hr_high: float = Form(100.0),
    rr_thresh_ms: float = Form(160.0),
    rr_hard_override: bool = Form(False),
    top_k: int = Form(10),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    try:
        user_fs = _parse_optional_fs(fs_hz)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    eng = get_engine()
    names = [os.path.basename(f.filename or "ecg") for f in files]
    exts = {os.path.splitext(n)[1].lower() for n in names}

    # WFDB pair (.hea + .dat/.mat)
    if ".hea" in exts:
        named_contents = []
        for uf, name in zip(files, names):
            data = await uf.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"Uploaded file exceeds 25 MB limit: {name}")
            named_contents.append((name, data))
        try:
            parsed = parse_wfdb_files(named_contents)
            sig_mv, resolved_fs, _, adapt_report = adapt_parsed_ecg(
                parsed, user_fs_hz=user_fs, user_unit=unit
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse WFDB record: {exc}") from exc
        return eng.analyze(
            raw_sig=sig_mv,
            record_id=parsed["record_id"],
            source="wfdb_upload",
            fs_hz=resolved_fs,
            unit="mV",
            already_filtered=False,
            operating_point=operating_point,
            hr_low=hr_low,
            hr_high=hr_high,
            rr_thresh_ms=rr_thresh_ms,
            rr_hard_override=rr_hard_override,
            top_k=top_k,
            adaptation_report=adapt_report,
        )

    # Single digital ECG file (.npy / .npz / .csv / .tsv / .txt / .mat)
    uf = files[0]
    raw_bytes = await uf.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Uploaded file exceeds 25 MB limit: {names[0]}")
    try:
        parsed = parse_single_digital_ecg(names[0], raw_bytes)
        sig_mv, resolved_fs, _, adapt_report = adapt_parsed_ecg(
            parsed, user_fs_hz=user_fs, user_unit=unit
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse ECG file ({names[0]}): {exc}") from exc

    return eng.analyze(
        raw_sig=sig_mv,
        record_id=parsed["record_id"],
        source="digital_upload",
        fs_hz=resolved_fs,
        unit="mV",
        already_filtered=False,
        operating_point=operating_point,
        hr_low=hr_low,
        hr_high=hr_high,
        rr_thresh_ms=rr_thresh_ms,
        rr_hard_override=rr_hard_override,
        top_k=top_k,
        adaptation_report=adapt_report,
    )


class InferReq(BaseModel):
    record: str
    operating_point: str = "f1"


@APP.post("/infer_record")
def infer_record(req: InferReq):
    base_dir = os.path.realpath(WFDB_R)
    rec = os.path.splitext(os.path.realpath(os.path.join(base_dir, req.record)))[0]
    if not (rec == base_dir or rec.startswith(base_dir + os.sep)):
        raise HTTPException(status_code=400, detail="Invalid record path outside WFDB root.")
    try:
        sig, info = wfdb.rdsamp(rec)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Failed to load WFDB record: {exc}") from exc
    arr = sig.astype(np.float32).T
    eng = get_engine()
    return eng.analyze(
        raw_sig=arr,
        record_id=os.path.basename(req.record),
        source="wfdb",
        fs_hz=float(info.get("fs", 500.0)),
        unit=_wfdb_unit_from_info(info),
        already_filtered=False,
        operating_point=req.operating_point,
    )


@APP.post("/infer_image")
async def infer_image(
    file: UploadFile = File(...),
    layout: str = Form("auto"),
    operating_point: str = Form("f1"),
):
    if DIGITIZER_BACKEND == "none":
        raise HTTPException(
            status_code=501,
            detail={
                "error_code": "IMAGE_DIGITIZER_DISABLED",
                "message": "Image digitizer backend is disabled (ECG_DIGITIZER_BACKEND=none). Please upload digital ECG files (.npy/.npz/.csv/.mat or WFDB .hea+.dat).",
            },
        )
    suf = os.path.splitext(file.filename or "")[1].lower()
    if suf not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="Unsupported image extension.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suf)
    try:
        tmp.write(await file.read())
        tmp.close()
        lay = detect_layout(tmp.name) if layout == "auto" else (Layout.L3x4 if layout == "3x4" else Layout.L6x6)
        try:
            x = digitize_image(tmp.name)
        except DigitiseError as exc:
            raise HTTPException(status_code=422, detail=f"Digitization failed: {exc}") from exc
        finite_fraction = float(np.isfinite(x).sum() / x.size) if x.size else 0.0
        if finite_fraction < MIN_DIGITIZED_FINITE_FRACTION:
            raise HTTPException(status_code=422, detail="Digitized ECG quality below threshold.")
        lead_fractions = np.isfinite(x).mean(axis=1) if x.ndim == 2 and x.shape[0] == 12 else np.array([])
        if int((lead_fractions >= MIN_DIGITIZED_LEAD_FINITE_FRACTION).sum()) < MIN_DIGITIZED_LEAD_COUNT:
            raise HTTPException(status_code=422, detail="Incomplete 12-lead extraction.")
        eng = get_engine()
        return eng.analyze(
            raw_sig=x,
            record_id=os.path.basename(file.filename or "image_ecg"),
            source=f"image/{lay.value}",
            fs_hz=500.0,
            unit="auto",
            already_filtered=False,
            operating_point=operating_point,
        )
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


APP.mount(
    "/ui",
    StaticFiles(directory=os.path.join(ROOT, "code", "service", "ui"), html=True),
    name="ui",
)


@APP.get("/")
def _root():
    return RedirectResponse(url="/ui/")
