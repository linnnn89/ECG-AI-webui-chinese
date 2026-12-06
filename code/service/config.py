# -*- coding: utf-8 -*-
"""
config.py
Unified configuration for the 13-Class Hierarchical Hybrid ECG WebUI Service (v2.0).
"""
import os

ROOT = os.environ.get(
    "ECG_AI_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

# 13-class frozen 5-fold SE-ResNet1D ensemble directory
SE_RESNET1D_DIR = os.environ.get(
    "ECG_SE_RESNET1D_DIR",
    os.path.join(ROOT, "runs", "se_resnet1d_5fold"),
)
PLATT_CALIBRATION_JSON = os.path.join(
    SE_RESNET1D_DIR, "frozen_platt_calibration_and_thresholds.json"
)
PROTOCOL2_THRESHOLDS_JSON = os.path.join(
    SE_RESNET1D_DIR, "frozen_protocol2_thresholds_and_audit.json"
)

# 13-class CaseBank compact retrieval index & open-access demo ECGs
CASEBANK_DIR = os.environ.get(
    "ECG_CASEBANK_DIR",
    os.path.join(ROOT, "runs", "casebank_retrieval"),
)
CASEBANK_INDEX_NPZ = os.path.join(CASEBANK_DIR, "casebank_13class_index.npz")
DEMO_SAMPLES_NPZ = os.path.join(CASEBANK_DIR, "demo_samples_ptbxl_f10.npz")

# Open-access development 0.05-150 Hz physical mV HDF5 caches (for on-demand CaseBank waveform comparison)
DEV_CACHE_DIR = os.environ.get(
    "ECG_DEV_CACHE_DIR",
    os.path.join(ROOT, "data", "AfterPolish", "_cache"),
)
CASEBANK_COHORT_H5_MAP = {
    "ptbxl": os.path.join(DEV_CACHE_DIR, "ptbxl_0p05_150hz_mv.h5"),
    "chapman": os.path.join(DEV_CACHE_DIR, "chapman_0p05_150hz_mv.h5"),
    "cpsc_2018_extra": os.path.join(DEV_CACHE_DIR, "cpsc_2018_extra_0p05_150hz_mv.h5"),
    "cpsc_2018": os.path.join(DEV_CACHE_DIR, "cpsc_2018_0p05_150hz_mv.h5"),
    "zzu_critical_2026": os.path.join(DEV_CACHE_DIR, "zzu_critical_2026_0p05_150hz_mv.h5"),
    # Display-name aliases for resilience
    "PTB-XL": os.path.join(DEV_CACHE_DIR, "ptbxl_0p05_150hz_mv.h5"),
    "Chapman-Ningbo": os.path.join(DEV_CACHE_DIR, "chapman_0p05_150hz_mv.h5"),
    "CPSC 2018 Extra": os.path.join(DEV_CACHE_DIR, "cpsc_2018_extra_0p05_150hz_mv.h5"),
    "CPSC 2018": os.path.join(DEV_CACHE_DIR, "cpsc_2018_0p05_150hz_mv.h5"),
    "ZZU-ZUA 2026": os.path.join(DEV_CACHE_DIR, "zzu_critical_2026_0p05_150hz_mv.h5"),
}

# Image digitizer backend: none | felix | ahus
DIGITIZER_BACKEND = os.environ.get("ECG_DIGITIZER_BACKEND", "none").strip().lower()

FELIX_ROOT = os.environ.get(
    "ECG_FELIX_ROOT",
    os.path.join(ROOT, "third_party", "ECG-Digitiser"),
)
FELIX_PY = os.environ.get(
    "ECG_FELIX_PY",
    os.path.join(FELIX_ROOT, ".ecgdig", "Scripts", "python.exe"),
)
FELIX_MODEL_DIR = os.environ.get(
    "ECG_FELIX_MODEL_DIR",
    os.path.join(FELIX_ROOT, "models", "M3"),
)

AHUS_ROOT = os.environ.get(
    "ECG_AHUS_ROOT",
    os.path.join(ROOT, "third_party", "Open-ECG-Digitizer"),
)
_DEFAULT_AHUS_VENV = ".venv310"
if not os.path.exists(os.path.join(AHUS_ROOT, _DEFAULT_AHUS_VENV, "Scripts", "python.exe")):
    _DEFAULT_AHUS_VENV = ".venv"
AHUS_PY = os.environ.get(
    "ECG_AHUS_PY",
    os.path.join(AHUS_ROOT, _DEFAULT_AHUS_VENV, "Scripts", "python.exe"),
)
AHUS_MODEL_DIR = os.path.join(AHUS_ROOT, "models")
AHUS_WEIGHTS_DIR = os.path.join(AHUS_ROOT, "weights")
AHUS_LAYOUT_CONFIG = "src/config/lead_layouts_all.yml"

DIGITISER_PY = FELIX_PY
DIGITISER_MODEL_DIR = FELIX_MODEL_DIR

IMAGE_DIGITIZER_EVAL_DIR = os.path.join(ROOT, "data", "image_digitizer_eval")
IMAGE_DIGITIZER_INPUT_DIR = os.path.join(IMAGE_DIGITIZER_EVAL_DIR, "input_images")
IMAGE_DIGITIZER_OUTPUT_DIR = os.path.join(IMAGE_DIGITIZER_EVAL_DIR, "digitized_outputs")

TARGET_FS = 500
TARGET_LEN = 5000

MIN_DIGITIZED_FINITE_FRACTION = float(os.environ.get("ECG_MIN_DIGITIZED_FINITE_FRACTION", "0.40"))
MIN_DIGITIZED_LEAD_FINITE_FRACTION = float(
    os.environ.get("ECG_MIN_DIGITIZED_LEAD_FINITE_FRACTION", "0.18")
)
MIN_DIGITIZED_LEAD_COUNT = int(os.environ.get("ECG_MIN_DIGITIZED_LEAD_COUNT", "12"))

UNCERTAINTY_ENABLED = os.environ.get("ECG_UNCERTAINTY_ENABLED", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
UNCERTAINTY_MAX_PROB = float(os.environ.get("ECG_UNCERTAINTY_MAX_PROB", "0.30"))
UNCERTAINTY_LABEL = "UNKNOWN"
UNCERTAINTY_MESSAGE = os.environ.get(
    "ECG_UNCERTAINTY_MESSAGE",
    "结果高度不确定，建议结合临床并参考 CaseBank 相似病例复核。",
)
