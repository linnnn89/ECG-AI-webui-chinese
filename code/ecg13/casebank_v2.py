"""
Stage 2 CaseBank v2: Multi-Granularity Hubness-Corrected ECG Retrieval (Route 1+2 Fusion).

Architecture (strictly derivation-fitted; zero external-test parameters or records):
  1. Global deep representation: 5-fold SE-ResNet1D penultimate dual-pooling embeddings
     (5 x 1024-dim -> per-fold PCA-64 whitened & L2-normalized -> 320-dim L2-normalized).
  2. Dominant beat morphology: 100 Hz 12-lead R-peak-aligned median beat ([-250, +450] ms,
     840-dim -> PCA-128 whitened & L2-normalized -> 128-dim), fused with global embedding
     into a 448-dim L2-normalized coarse descriptor (weights 0.70 / 0.30).
  3. Hubness reduction (CSLS, k = 10): Cross-Domain Similarity Local Scaling using
     derivation-only reference neighborhood mean cosine r_T to retrieve Top-200 candidates.
  4. Adaptive local outlier-beat refinement: uncentered orthogonal SVD-128 beat subspace
     (preserving >99% beat energy) evaluates MaxSim between the query's most deviant beat
     and each candidate's outlier/median beat, adaptively weighted by query beat deviance
     w2 = min(0.35, 0.10 + 0.50 * outlier_dist).
  5. Compact symmetric per-row int8 storage for identical offline audit and CPU WebUI deployment.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from scipy.signal import butter, filtfilt, find_peaks

# Fixed 100 Hz QRS-bandpass filter for 12-lead R-peak envelope detection
_B_QRS, _A_QRS = butter(2, [5.0 / 50.0, 20.0 / 50.0], btype="bandpass")
_ENV_KERNEL = np.ones(11, dtype=np.float32) / 11.0

PEN_WEIGHT = 0.70
MED_WEIGHT = 0.30
CSLS_K = 10
COARSE_TOPK = 200
OUTLIER_MED_DISCOUNT = 0.85
W2_BASE = 0.10
W2_SLOPE = 0.50
W2_MAX = 0.35


def extract_beat_morphology_single(sig_12x5000: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract L2-normalized 100 Hz 12-lead median beat (840,), most deviant outlier beat (840,),
    and scalar outlier deviance (1 - cos(outlier, median)) from a 10 s 500 Hz 12-lead ECG.
    """
    x = np.asarray(sig_12x5000, dtype=np.float32)
    if x.shape != (12, 5000):
        raise ValueError(f"Expected (12, 5000) waveform, got {x.shape}")
    sig = x.reshape(12, 1000, 5).mean(axis=-1)  # 100 Hz (12, 1000)

    win_l, win_r = 25, 45  # [-0.25 s, +0.45 s] -> 70 samples x 12 leads = 840 dims
    qrs = filtfilt(_B_QRS, _A_QRS, sig, axis=-1)
    energy = np.mean(qrs * qrs, axis=0)
    env = np.convolve(energy, _ENV_KERNEL, mode="same")
    thr = max(float(np.percentile(env, 75)) * 1.5, float(np.max(env)) * 0.15, 1e-6)
    peaks, _ = find_peaks(env, distance=32, height=thr)
    valid_peaks = [int(p) for p in peaks if p >= win_l and p + win_r <= 1000]

    if len(valid_peaks) == 0:
        seg = sig[:, 465:535].reshape(-1).astype(np.float32)
        nrm = float(np.linalg.norm(seg)) + 1e-8
        med_norm = seg / nrm
        return med_norm, med_norm.copy(), 0.0

    beats = np.stack([sig[:, p - win_l : p + win_r].reshape(-1) for p in valid_peaks], axis=0).astype(np.float32)
    med = np.median(beats, axis=0).astype(np.float32)
    med_norm = med / (float(np.linalg.norm(med)) + 1e-8)

    if len(valid_peaks) >= 3:
        b_norms = beats / (np.linalg.norm(beats, axis=1, keepdims=True) + 1e-8)
        cos_to_med = b_norms @ med_norm
        worst_idx = int(np.argmin(cos_to_med))
        out_norm = b_norms[worst_idx].astype(np.float32)
        dist = float(max(0.0, 1.0 - float(cos_to_med[worst_idx])))
    else:
        out_norm = med_norm.copy()
        dist = 0.0

    return med_norm, out_norm, dist


def extract_beat_morphology_batch(x_500hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch wrapper over (N, 12, 5000) float32 waveforms."""
    n = x_500hz.shape[0]
    med_all = np.zeros((n, 840), dtype=np.float32)
    out_all = np.zeros((n, 840), dtype=np.float32)
    dist_all = np.zeros(n, dtype=np.float32)
    for i in range(n):
        m, o, d = extract_beat_morphology_single(x_500hz[i])
        med_all[i] = m
        out_all[i] = o
        dist_all[i] = d
    return med_all, out_all, dist_all


def fit_pca_whitening(x_dev: np.ndarray, n_comp: int, reg: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mean-centered regularized PCA whitening strictly on derivation data."""
    x = np.asarray(x_dev, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = (xc.T @ xc) / float(len(x))
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1][:n_comp]
    evals = evals[idx]
    evecs = evecs[:, idx]
    w = evecs / np.sqrt(np.maximum(evals, 0.0) + reg)[None, :]
    return mu.squeeze(0).astype(np.float32), w.astype(np.float32)


def transform_pca_l2(x: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply PCA whitening and row-wise L2 normalization."""
    z = (np.asarray(x, dtype=np.float32) - mu) @ w
    if z.ndim == 1:
        return (z / (float(np.linalg.norm(z)) + 1e-8)).astype(np.float32)
    return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def fit_orthogonal_svd(x_dev: np.ndarray, n_comp: int = 128) -> Tuple[np.ndarray, float]:
    """
    Fit uncentered orthogonal SVD basis U (D, n_comp) strictly on derivation beats.
    Preserves inner products (<U^T x, U^T y> ~= <x, y>) while shrinking 840-dim -> 128-dim.
    """
    x = np.asarray(x_dev, dtype=np.float64)
    gram = (x.T @ x) / float(len(x))
    evals, evecs = np.linalg.eigh(gram)
    idx = np.argsort(evals)[::-1][:n_comp]
    explained = float(evals[idx].sum() / max(float(evals.sum()), 1e-12))
    return evecs[:, idx].astype(np.float32), explained


def build_coarse_vector(pen_320: np.ndarray, med_w_128: np.ndarray) -> np.ndarray:
    """Fuse L2-normalized 320-dim penultimate embedding and 128-dim whitened median beat."""
    w_p = np.float32(np.sqrt(PEN_WEIGHT))
    w_m = np.float32(np.sqrt(MED_WEIGHT))
    if pen_320.ndim == 1:
        v = np.concatenate([pen_320 * w_p, med_w_128 * w_m], axis=0).astype(np.float32)
        return (v / (float(np.linalg.norm(v)) + 1e-8)).astype(np.float32)
    v = np.concatenate([pen_320 * w_p, med_w_128 * w_m], axis=1).astype(np.float32)
    return (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def quantize_int8(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization with float16 scale factors."""
    a = np.asarray(arr, dtype=np.float32)
    mx = np.max(np.abs(a), axis=1, keepdims=True)
    mx = np.where(mx < 1e-8, 1.0, mx)
    q = np.clip(np.round(a / mx * 127.0), -127.0, 127.0).astype(np.int8)
    scale = (mx.squeeze(1) / 127.0).astype(np.float16)
    return q, scale


def dequantize_int8(q: np.ndarray, scale: np.ndarray, l2_norm: bool = False) -> np.ndarray:
    """Reconstruct float32 matrix from symmetric per-row int8 storage."""
    out = q.astype(np.float32) * scale[:, None].astype(np.float32)
    if l2_norm:
        out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return out


@torch.no_grad()
def compute_csls_r_t(ref_unit: np.ndarray, csls_k: int = CSLS_K, batch_size: int = 1024) -> np.ndarray:
    """Compute derivation-only reference hubness penalty r_T (mean cosine to top-k self-excluded neighbors)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_t = torch.from_numpy(np.asarray(ref_unit, dtype=np.float32)).to(device)
    ref_t = torch.nn.functional.normalize(ref_t, dim=1)
    n_ref = ref_t.shape[0]
    r_t = torch.zeros(n_ref, device=device, dtype=torch.float32)
    for s in range(0, n_ref, batch_size):
        e = min(s + batch_size, n_ref)
        sim = ref_t[s:e] @ ref_t.T
        sim[torch.arange(e - s, device=device), torch.arange(s, e, device=device)] = -2.0
        r_t[s:e] = torch.topk(sim, k=csls_k, dim=1).values.mean(dim=1)
    return r_t.cpu().numpy().astype(np.float32)


@torch.no_grad()
def search_route12_batch_gpu(
    ref_r1: np.ndarray,
    ref_r_t: np.ndarray,
    ref_med128: np.ndarray,
    ref_out128: np.ndarray,
    qry_r1: np.ndarray,
    qry_out128: np.ndarray,
    qry_dist: np.ndarray,
    top_k: int = 10,
    coarse_k: int = COARSE_TOPK,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Route 1+2 Fusion retrieval for a batch of queries.
    Returns (top_idx [N_q, top_k], top_cos01 [N_q, top_k]) where top_cos01 is coarse cosine rescaled to [0, 1].
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_t = torch.nn.functional.normalize(torch.from_numpy(ref_r1.astype(np.float32)).to(device), dim=1)
    rt_t = torch.from_numpy(ref_r_t.astype(np.float32)).to(device)
    qry_t = torch.nn.functional.normalize(torch.from_numpy(qry_r1.astype(np.float32)).to(device), dim=1)

    n_q = qry_t.shape[0]
    k_c = min(int(coarse_k), int(ref_t.shape[0]))
    cand_idx = np.zeros((n_q, k_c), dtype=np.int32)
    cand_csls = np.zeros((n_q, k_c), dtype=np.float32)
    cand_cos = np.zeros((n_q, k_c), dtype=np.float32)

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        cos = qry_t[s:e] @ ref_t.T
        csls = 2.0 * cos - rt_t[None, :]
        vals, inds = torch.topk(csls, k=k_c, dim=1)
        cand_idx[s:e] = inds.cpu().numpy().astype(np.int32)
        cand_csls[s:e] = vals.cpu().numpy().astype(np.float32)
        cand_cos[s:e] = torch.gather(cos, 1, inds).cpu().numpy().astype(np.float32)

    out_idx = np.zeros((n_q, top_k), dtype=np.int32)
    out_sim01 = np.zeros((n_q, top_k), dtype=np.float32)

    for i in range(n_q):
        cands = cand_idx[i]
        s1 = cand_csls[i]
        s1_n = (s1 - s1.min()) / (s1.max() - s1.min() + 1e-8)
        qo = qry_out128[i]
        s2 = np.maximum(ref_out128[cands] @ qo, OUTLIER_MED_DISCOUNT * (ref_med128[cands] @ qo))
        s2_n = (s2 - s2.min()) / (s2.max() - s2.min() + 1e-8)
        w2 = min(W2_MAX, W2_BASE + W2_SLOPE * float(qry_dist[i]))
        sf = (1.0 - w2) * s1_n + w2 * s2_n
        order = np.argsort(-sf)[:top_k]
        out_idx[i] = cands[order]
        out_sim01[i] = np.clip((cand_cos[i, order] + 1.0) * 0.5, 0.0, 1.0)

    return out_idx, out_sim01


def search_route12_single_cpu(
    ref_r1: np.ndarray,
    ref_r_t: np.ndarray,
    ref_med128: np.ndarray,
    ref_out128: np.ndarray,
    q_r1: np.ndarray,
    q_out128: np.ndarray,
    q_dist: float,
    top_k: int = 10,
    coarse_k: int = COARSE_TOPK,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact single-query Route 1+2 Fusion retrieval on CPU (< 2 ms typical).
    Returns (top_idx [top_k], top_cos01 [top_k]).
    """
    cos = ref_r1 @ q_r1  # (N_ref,)
    csls = 2.0 * cos - ref_r_t
    n_pool = int(len(csls))
    k_c = min(int(coarse_k), n_pool)
    if k_c < n_pool:
        cands = np.argpartition(-csls, k_c - 1)[:k_c]
    else:
        cands = np.arange(n_pool, dtype=np.int32)

    s1 = csls[cands]
    s1_n = (s1 - float(s1.min())) / (float(s1.max()) - float(s1.min()) + 1e-8)
    s2 = np.maximum(ref_out128[cands] @ q_out128, OUTLIER_MED_DISCOUNT * (ref_med128[cands] @ q_out128))
    s2_n = (s2 - float(s2.min())) / (float(s2.max()) - float(s2.min()) + 1e-8)
    w2 = min(W2_MAX, W2_BASE + W2_SLOPE * float(q_dist))
    sf = (1.0 - w2) * s1_n + w2 * s2_n

    k_out = max(1, min(int(top_k), k_c))
    order = np.argsort(-sf)[:k_out]
    top_idx = cands[order].astype(np.int32)
    top_sim01 = np.clip((cos[top_idx] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    return top_idx, top_sim01


def transform_query_from_index(
    feats_5f_1024: np.ndarray,
    sig_12x5000: np.ndarray,
    pen_mu: np.ndarray,
    pen_w: np.ndarray,
    med_mu: np.ndarray,
    med_w: np.ndarray,
    beat_u128: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Transform a single query ECG's 5-fold penultimate features (5, 1024) and centered 10 s
    0.05-150 Hz mV waveform (12, 5000) into (q_r1 [448], q_out128 [128], q_dist).
    """
    pen_parts = [transform_pca_l2(feats_5f_1024[fi], pen_mu[fi], pen_w[fi]) for fi in range(5)]
    q_pen = np.concatenate(pen_parts, axis=0).astype(np.float32)
    q_pen /= float(np.linalg.norm(q_pen)) + 1e-8

    q_med, q_out, q_dist = extract_beat_morphology_single(sig_12x5000)
    q_med_w = transform_pca_l2(q_med, med_mu, med_w)
    q_r1 = build_coarse_vector(q_pen, q_med_w)
    q_out128 = (q_out @ beat_u128).astype(np.float32)
    return q_r1, q_out128, float(q_dist)


def fit_casebank_index_from_raw(
    feats_5f: np.ndarray,
    med_840: np.ndarray,
    out_840: np.ndarray,
    pca_reg: float = 1e-3,
    csls_k: int = CSLS_K,
) -> dict:
    """
    Fit all CaseBank v2 projections, symmetric int8 tables, and CSLS r_T strictly on
    a derivation reference set.
    Inputs:
      feats_5f: (5, N, 1024) float16/float32
      med_840:  (N, 840) float16/float32
      out_840:  (N, 840) float16/float32
    """
    pen_mu = np.zeros((5, 1024), dtype=np.float32)
    pen_w = np.zeros((5, 1024, 64), dtype=np.float32)
    pen_list = []
    for fi in range(5):
        mu_f, w_f = fit_pca_whitening(feats_5f[fi].astype(np.float32), n_comp=64, reg=pca_reg)
        pen_mu[fi] = mu_f
        pen_w[fi] = w_f
        pen_list.append(transform_pca_l2(feats_5f[fi], mu_f, w_f))
    ref_pen = np.concatenate(pen_list, axis=1).astype(np.float32)
    ref_pen /= np.linalg.norm(ref_pen, axis=1, keepdims=True) + 1e-8

    med_f32 = med_840.astype(np.float32)
    out_f32 = out_840.astype(np.float32)
    med_mu, med_w = fit_pca_whitening(med_f32, n_comp=128, reg=pca_reg)
    ref_med_w = transform_pca_l2(med_f32, med_mu, med_w)
    ref_r1_raw = build_coarse_vector(ref_pen, ref_med_w)

    beat_u128, beat_energy = fit_orthogonal_svd(np.vstack([med_f32, out_f32]), n_comp=128)
    ref_med128_raw = (med_f32 @ beat_u128).astype(np.float32)
    ref_out128_raw = (out_f32 @ beat_u128).astype(np.float32)

    ref_r1_q, ref_r1_s = quantize_int8(ref_r1_raw)
    ref_med128_q, ref_med128_s = quantize_int8(ref_med128_raw)
    ref_out128_q, ref_out128_s = quantize_int8(ref_out128_raw)

    ref_r1_dq = dequantize_int8(ref_r1_q, ref_r1_s, l2_norm=True)
    ref_med128_dq = dequantize_int8(ref_med128_q, ref_med128_s, l2_norm=False)
    ref_out128_dq = dequantize_int8(ref_out128_q, ref_out128_s, l2_norm=False)
    ref_r_t = compute_csls_r_t(ref_r1_dq, csls_k=csls_k)

    return {
        "pen_mu": pen_mu,
        "pen_w": pen_w,
        "med_mu": med_mu,
        "med_w": med_w,
        "beat_u128": beat_u128,
        "beat_svd_explained_energy": float(beat_energy),
        "ref_r1_q": ref_r1_q,
        "ref_r1_s": ref_r1_s,
        "ref_r_t": ref_r_t,
        "ref_med128_q": ref_med128_q,
        "ref_med128_s": ref_med128_s,
        "ref_out128_q": ref_out128_q,
        "ref_out128_s": ref_out128_s,
        "ref_r1_dq": ref_r1_dq,
        "ref_med128_dq": ref_med128_dq,
        "ref_out128_dq": ref_out128_dq,
    }


def transform_queries_batch(
    feats_5f: np.ndarray,
    med_840: np.ndarray,
    out_840: np.ndarray,
    idx_pack: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform batch of query raw features using a derivation-fitted index pack -> (qry_r1, qry_out128)."""
    pen_list = [
        transform_pca_l2(feats_5f[fi], idx_pack["pen_mu"][fi], idx_pack["pen_w"][fi])
        for fi in range(5)
    ]
    qry_pen = np.concatenate(pen_list, axis=1).astype(np.float32)
    qry_pen /= np.linalg.norm(qry_pen, axis=1, keepdims=True) + 1e-8
    qry_med_w = transform_pca_l2(med_840.astype(np.float32), idx_pack["med_mu"], idx_pack["med_w"])
    qry_r1 = build_coarse_vector(qry_pen, qry_med_w)
    qry_out128 = (out_840.astype(np.float32) @ idx_pack["beat_u128"]).astype(np.float32)
    return qry_r1, qry_out128

