"""
5-fold cross-validation trainer for 13-class multi-label 12-lead ECG SE-ResNet1D.
- Reads frozen splits from O:\ECG AI project\data\AfterPolish\dev_65075_splits_frozen.csv
- Reads unified mV 0.05-150 Hz HDF5 caches from O:\ECG AI project\data\AfterPolish\_cache\
- Trains with sample-level 13-channel Masked BCE (pos_weight = 1), prevalence bias init,
  bfloat16 AMP on CUDA, AdamW + 2-epoch warmup + CosineAnnealingLR, and per-fold early
  stopping on validation Masked BCE loss.
- Saves per-fold best checkpoints, training history, and merged 65,075 x 13 OOF logits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, r"O:\ECG AI project\code")
from ecg13.dataset import CLASSES_13, LABEL_COLS, MASK_COLS, ECG13HDF5Dataset
from ecg13.models import ARCH_DISPLAY_NAMES, build_model, masked_bce_loss

SPLITS_CSV = r"O:\ECG AI project\data\AfterPolish\dev_65075_splits_frozen.csv"
DEFAULT_OUT_DIR = r"O:\ECG AI project\runs\se_resnet1d_5fold"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_masked_metrics(logits: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Compute per-channel effective-N Masked BCE and per-class AUROC strictly on mask == 1."""
    # Stable BCE in float64
    z = logits.astype(np.float64)
    y = targets.astype(np.float64)
    m = masks.astype(np.float64)
    bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    eff_n = m.sum(axis=0)
    per_ch_loss = np.where(eff_n > 0, (bce * m).sum(axis=0) / np.maximum(eff_n, 1.0), 0.0)
    mean_loss = float(per_ch_loss[eff_n > 0].mean())

    probs = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    aucs: Dict[str, float] = {}
    for c_idx, cname in enumerate(CLASSES_13):
        valid = m[:, c_idx] > 0.5
        yt = y[valid, c_idx]
        yp = probs[valid, c_idx]
        if len(np.unique(yt)) < 2:
            aucs[cname] = float("nan")
        else:
            aucs[cname] = float(roc_auc_score(yt, yp))
    return mean_loss, aucs


def train_one_fold(
    fold: int,
    df: pd.DataFrame,
    out_dir: str,
    arch: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    num_workers: int,
    seed: int,
) -> Tuple[np.ndarray, Dict]:
    set_seed(seed + fold * 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_df = df[df["cv_fold"] != fold].reset_index(drop=True)
    va_df = df[df["cv_fold"] == fold].reset_index(drop=True)

    # Effective prevalences on training fold (strictly on mask == 1)
    y_tr = tr_df[LABEL_COLS].to_numpy(dtype=np.float64)
    m_tr = tr_df[MASK_COLS].to_numpy(dtype=np.float64)
    prevalences = (y_tr * m_tr).sum(axis=0) / np.maximum(m_tr.sum(axis=0), 1.0)

    train_ds = ECG13HDF5Dataset(tr_df, train=True)
    val_ds = ECG13HDF5Dataset(va_df, train=False)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    model = build_model(arch, in_channels=12, num_classes=len(CLASSES_13)).to(device)
    model.init_output_bias_from_prevalence(prevalences)
    arch_name = ARCH_DISPLAY_NAMES[arch]

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n================ FOLD {fold} ================\n"
        f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | "
        f"Params: {n_params:,} | Train: {len(tr_df):,} | Val: {len(va_df):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = 2

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_loss = float("inf")
    best_macro_auc = -1.0
    best_epoch = -1
    best_oof_logits = None
    no_improve = 0
    history: List[Dict] = []

    ckpt_path = os.path.join(out_dir, f"fold_{fold}_best.pt")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_steps = 0

        for xb, yb, mb in train_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = model(xb)
                loss = masked_bce_loss(logits, yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss_sum += float(loss.detach().item())
            tr_steps += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_steps, 1)

        # Validation pass
        model.eval()
        va_logits_list = []
        va_targets_list = []
        va_masks_list = []
        with torch.no_grad():
            for xb, yb, mb in val_dl:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    logits = model(xb)
                va_logits_list.append(logits.float().cpu().numpy())
                va_targets_list.append(yb.numpy())
                va_masks_list.append(mb.numpy())

        va_logits = np.concatenate(va_logits_list, axis=0)
        va_targets = np.concatenate(va_targets_list, axis=0)
        va_masks = np.concatenate(va_masks_list, axis=0)

        va_loss, va_aucs = compute_masked_metrics(va_logits, va_targets, va_masks)
        macro_auc = float(np.nanmean(list(va_aucs.values())))
        min_cls = min(va_aucs, key=lambda k: va_aucs[k])
        cur_lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "val_loss": round(va_loss, 6),
            "val_macro_auc": round(macro_auc, 5),
            "val_aucs": {k: round(v, 5) for k, v in va_aucs.items()},
            "lr": cur_lr,
            "elapsed_s": round(dt, 1),
        })

        improved = va_loss < best_val_loss - 1e-5
        mark = ""
        if improved:
            best_val_loss = va_loss
            best_macro_auc = macro_auc
            best_epoch = epoch
            best_oof_logits = va_logits.astype(np.float32)
            no_improve = 0
            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES_13,
                    "val_masked_bce": best_val_loss,
                    "val_macro_auc": best_macro_auc,
                    "val_aucs": va_aucs,
                    "arch": arch_name,
                },
                ckpt_path,
            )
            mark = " *BEST*"
        else:
            no_improve += 1

        print(
            f"[Fold {fold} | Ep {epoch:02d}/{epochs}] "
            f"tr_loss={tr_loss:.5f} | val_loss={va_loss:.5f} | "
            f"val_mAUC={macro_auc:.4f} (min {min_cls}={va_aucs[min_cls]:.4f}) | "
            f"lr={cur_lr:.2e} | {dt:.1f}s{mark}",
            flush=True,
        )

        if no_improve >= patience:
            print(f"[Fold {fold}] Early stopping at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.5f})", flush=True)
            break

    # Save per-fold OOF logits & history
    np.save(os.path.join(out_dir, f"fold_{fold}_oof_logits.npy"), best_oof_logits)
    with open(os.path.join(out_dir, f"fold_{fold}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    fold_meta = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_masked_bce": round(best_val_loss, 6),
        "best_val_macro_auc": round(best_macro_auc, 5),
        "best_val_aucs": history[best_epoch - 1]["val_aucs"],
    }
    return best_oof_logits, fold_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="se_resnet1d", choices=["se_resnet1d", "inception1d"])
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true", help="Run a 2-batch smoke test and exit")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(SPLITS_CSV)
    assert len(df) == 65075, f"Expected 65,075 dev rows, got {len(df)}"

    if args.smoke:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds = ECG13HDF5Dataset(df.head(512), train=True)
        dl = DataLoader(ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
        model = build_model(args.arch).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[SMOKE] arch={args.arch} ({ARCH_DISPLAY_NAMES[args.arch]}) | params={n_params:,}")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        t0 = time.time()
        for step, (xb, yb, mb) in enumerate(dl):
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                z = model(xb)
                loss = masked_bce_loss(z, yb, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            print(f"[SMOKE step {step}] x={tuple(xb.shape)} z={tuple(z.shape)} loss={loss.item():.5f} mem_MB={torch.cuda.max_memory_allocated()/1e6:.1f}")
            if step >= 1:
                break
        print(f"SMOKE TEST PASSED in {time.time() - t0:.2f}s")
        return

    torch.backends.cudnn.benchmark = True
    target_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    t_all = time.time()
    fold_metas = []
    for f in target_folds:
        _, meta = train_one_fold(
            fold=f,
            df=df,
            out_dir=args.out_dir,
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        fold_metas.append(meta)

    # If all 5 fold OOF files exist, merge into global 65,075 x 13 OOF array
    all_oof_present = all(os.path.exists(os.path.join(args.out_dir, f"fold_{f}_oof_logits.npy")) for f in range(5))
    if all_oof_present:
        oof_logits = np.zeros((len(df), len(CLASSES_13)), dtype=np.float32)
        for f in range(5):
            idx = np.where(df["cv_fold"].to_numpy() == f)[0]
            f_logits = np.load(os.path.join(args.out_dir, f"fold_{f}_oof_logits.npy"))
            assert len(idx) == len(f_logits), f"OOF length mismatch on fold {f}"
            oof_logits[idx] = f_logits

        np.save(os.path.join(args.out_dir, "oof_logits_65075x13.npy"), oof_logits)
        y_all = df[LABEL_COLS].to_numpy(dtype=np.float32)
        m_all = df[MASK_COLS].to_numpy(dtype=np.float32)
        oof_loss, oof_aucs = compute_masked_metrics(oof_logits, y_all, m_all)
        oof_macro_auc = float(np.nanmean(list(oof_aucs.values())))

        summary = {
            "arch": ARCH_DISPLAY_NAMES[args.arch],
            "n_params": sum(p.numel() for p in build_model(args.arch).parameters()),
            "total_dev_records": len(df),
            "oof_raw_masked_bce": round(oof_loss, 6),
            "oof_raw_macro_auc": round(oof_macro_auc, 5),
            "oof_raw_per_class_auc": {k: round(v, 5) for k, v in oof_aucs.items()},
            "folds": fold_metas,
            "total_elapsed_min": round((time.time() - t_all) / 60.0, 2),
        }
        with open(os.path.join(args.out_dir, "oof_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"\n=== ALL 5 FOLDS COMPLETE ({summary['total_elapsed_min']} min) ===")
        print(f"Global OOF Raw Masked BCE = {oof_loss:.6f} | Global OOF Macro-AUROC = {oof_macro_auc:.5f}")
        for k, v in oof_aucs.items():
            print(f"  {k:<10}: {v:.4f}")


if __name__ == "__main__":
    main()
