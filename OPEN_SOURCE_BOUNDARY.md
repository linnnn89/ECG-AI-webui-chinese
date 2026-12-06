# Open-Source Boundary (v2.0)

This repository publishes **open-access source code, configuration, frozen pre-unblinding SHA-256 lock manifests, calibration/threshold metadata, and bilingual clinical WebUI assets** for the **CardioHybrid 13 (v2.0)** framework.

## Strictly Open-Access Data Scope

All experiments, model checkpoints, calibration parameters, and CaseBank indices in v2.0 are derived exclusively from **six unrestricted public open-access 12-lead ECG databases**:

1. **PTB-XL** (v1.0.3): https://physionet.org/content/ptb-xl/1.0.3/
2. **Chapman-Shaoxing & Ningbo** (`ecg-arrhythmia`, v1.0.0): https://physionet.org/content/ecg-arrhythmia/1.0.0/
3. **CPSC 2018 & CPSC 2018 Extra** (PhysioNet/CinC Challenge 2020, v1.0.2): https://physionet.org/content/challenge-2020/1.0.2/
4. **ZZU-ZUA 2026**: https://doi.org/10.6084/m9.figshare.31229326
5. **SPH (Shandong Provincial Hospital, external validation only)**: https://doi.org/10.6084/m9.figshare.17912444

## Excluded from Version Control

To keep the repository clean, lightweight, and compliant with open-access redistribution terms:

- No raw waveform binaries, HDF5 caches, or large model weight checkpoints (`*.h5`, `*.mat`, `*.dat`, `*.hea`, `*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.onnx`) are committed.
- No private or restricted institutional clinical records are used or distributed in this repository.
