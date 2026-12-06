"""
PyTorch Dataset for unified read-only HDF5 500 Hz physical mV ECG caches (schema ecg13_h5_v1).
- Lazy per-worker h5py.File opening (safe for Windows multiprocessing DataLoader).
- Strictly preserves physical mV scale (NO per-record Z-score, NO amplitude scaling by default).
- Mild physiological perturbations during training (S5): low-freq baseline wander,
  low-amplitude Gaussian noise, mild 50/60 Hz powerline ripple, and small valid time shift.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES_13 = [
    "NORM", "MI", "STTC", "LVH", "LBBB", "RBBB",
    "1AVB", "2AVB", "3AVB", "WPW", "AFIB_AFL", "PVC", "PAC",
]
LABEL_COLS = [f"label_{c}" for c in CLASSES_13]
MASK_COLS = [f"mask_{c}" for c in CLASSES_13]
H5_CACHE_DIR = r"O:\ECG AI project\data\AfterPolish\_cache"


class ECG13HDF5Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cache_dir: str = H5_CACHE_DIR,
        train: bool = False,
        window_len: int = 5000,
    ) -> None:
        self.cache_dir = cache_dir
        self.train = train
        self.window_len = int(window_len)

        self.cohorts = df["cohort"].astype(str).to_numpy()
        self.h5_indices = df["h5_index"].to_numpy(dtype=np.int64)
        self.labels = df[LABEL_COLS].to_numpy(dtype=np.float32)
        self.masks = df[MASK_COLS].to_numpy(dtype=np.float32)
        self.unique_cohorts = sorted(set(self.cohorts.tolist()))

        # Preload lightweight offset arrays into RAM so __getitem__ only reads signals
        self._offsets: Dict[str, np.ndarray] = {}
        self._center_starts: Dict[str, np.ndarray] = {}
        self._lengths: Dict[str, np.ndarray] = {}
        for c in self.unique_cohorts:
            p = os.path.join(self.cache_dir, f"{c}_0p05_150hz_mv.h5")
            with h5py.File(p, "r") as hf:
                self._offsets[c] = hf["offsets"][:]
                self._center_starts[c] = hf["center10s_starts"][:]
                self._lengths[c] = hf["n_samples"][:]

        # Lazy per-worker HDF5 handles (never pickled across Windows spawn workers)
        self._handles: Optional[Dict[str, h5py.File]] = None
        self._t_grid = (np.arange(self.window_len, dtype=np.float32) / 500.0)[None, :]  # (1, 5000)

    def _ensure_open(self) -> None:
        if self._handles is None:
            self._handles = {
                c: h5py.File(os.path.join(self.cache_dir, f"{c}_0p05_150hz_mv.h5"), "r")
                for c in self.unique_cohorts
            }

    def __len__(self) -> int:
        return len(self.h5_indices)

    def _augment_physiological_mv(self, x: np.ndarray) -> np.ndarray:
        """
        S5 mild physiological perturbations without amplitude scaling:
          1) Mild low-frequency respiratory baseline wander (0.15-0.45 Hz, <= 0.05 mV)
          2) Mild broadband Gaussian noise (std <= 0.015 mV)
          3) Mild 50/60 Hz powerline ripple (<= 0.01 mV)
        """
        # 1. Baseline wander (prob 0.5)
        if np.random.random() < 0.5:
            freq = np.random.uniform(0.15, 0.45)
            phase = np.random.uniform(0.0, 2.0 * np.pi, size=(12, 1)).astype(np.float32)
            amp = np.random.uniform(0.01, 0.05, size=(12, 1)).astype(np.float32)
            x = x + amp * np.sin(2.0 * np.pi * freq * self._t_grid + phase)

        # 2. Low-amplitude Gaussian noise (prob 0.5)
        if np.random.random() < 0.5:
            sigma = np.random.uniform(0.003, 0.015)
            x = x + np.random.normal(0.0, sigma, size=x.shape).astype(np.float32)

        # 3. Mild 50/60 Hz powerline interference (prob 0.3)
        if np.random.random() < 0.3:
            freq = 50.0 if np.random.random() < 0.5 else 60.0
            phase = np.random.uniform(0.0, 2.0 * np.pi)
            amp = np.random.uniform(0.002, 0.010)
            x = x + np.float32(amp) * np.sin(np.float32(2.0 * np.pi * freq) * self._t_grid + np.float32(phase))

        return x

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_open()
        c = self.cohorts[idx]
        hi = int(self.h5_indices[idx])
        L = int(self._lengths[c][hi])
        start_abs = int(self._center_starts[c][hi])

        if self.train and L > self.window_len:
            # Small random jitter around center window (within +/- 1.5s, strictly inside record)
            rec_start = int(self._offsets[c][hi])
            rec_end = rec_start + L - self.window_len
            lo = max(rec_start, start_abs - 750)
            hi_lim = min(rec_end, start_abs + 750)
            if hi_lim > lo:
                start_abs = int(np.random.randint(lo, hi_lim + 1))

        x = self._handles[c]["signals"][:, start_abs : start_abs + self.window_len].astype(np.float32, copy=True)

        if self.train:
            # Small circular-free time shift (+/- 0.2s) via edge-zero padding for 10s records
            if L == self.window_len and np.random.random() < 0.5:
                shift = int(np.random.randint(-100, 101))
                if shift > 0:
                    x_pad = np.zeros_like(x)
                    x_pad[:, shift:] = x[:, :-shift]
                    x = x_pad
                elif shift < 0:
                    s = -shift
                    x_pad = np.zeros_like(x)
                    x_pad[:, :-s] = x[:, s:]
                    x = x_pad
            x = self._augment_physiological_mv(x)

        y = self.labels[idx]
        m = self.masks[idx]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

    def __del__(self) -> None:
        if getattr(self, "_handles", None) is not None:
            for hf in self._handles.values():
                try:
                    hf.close()
                except Exception:
                    pass
            self._handles = None
