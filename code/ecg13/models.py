"""
Primary 1D deep-learning architecture: SE-ResNet1D (ResNet34-1D with Squeeze-and-Excitation
channel attention and dual global Avg+Max pooling) for 13-class multi-label 12-lead ECG.
Also defines sample-level 13-channel effective-N Masked BCE loss (pos_weight = 1).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)  # (B, C)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w)).unsqueeze(-1)
        return x * w


class SEResBlock1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=se_reduction)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + self.shortcut(x)
        return self.act(out)


class SEResNet1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 13,
        base_channels: int = 64,
        layers: tuple[int, int, int, int] = (3, 4, 6, 3),
        kernel_size: int = 7,
        block_dropout: float = 0.1,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.in_ch = base_channels
        self.stage1 = self._make_stage(base_channels, layers[0], kernel_size, stride=1, dropout=block_dropout)
        self.stage2 = self._make_stage(base_channels * 2, layers[1], kernel_size, stride=2, dropout=block_dropout)
        self.stage3 = self._make_stage(base_channels * 4, layers[2], kernel_size, stride=2, dropout=block_dropout)
        self.stage4 = self._make_stage(base_channels * 8, layers[3], kernel_size, stride=2, dropout=block_dropout)

        feat_dim = base_channels * 8 * 2  # concat AdaptiveAvgPool1d + AdaptiveMaxPool1d
        self.head_drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(feat_dim, num_classes)

        self._init_weights()

    def _make_stage(self, out_ch: int, n_blocks: int, kernel_size: int, stride: int, dropout: float) -> nn.Sequential:
        blocks = [SEResBlock1D(self.in_ch, out_ch, kernel_size=kernel_size, stride=stride, dropout=dropout)]
        self.in_ch = out_ch
        for _ in range(1, n_blocks):
            blocks.append(SEResBlock1D(out_ch, out_ch, kernel_size=kernel_size, stride=1, dropout=dropout))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def init_output_bias_from_prevalence(self, prevalences: np.ndarray) -> None:
        """Initialize final linear bias to log(p / (1 - p)) for stable calibration-first convergence."""
        p = np.clip(np.asarray(prevalences, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        bias = np.log(p / (1.0 - p))
        with torch.no_grad():
            self.fc.bias.copy_(torch.from_numpy(bias.astype(np.float32)))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg_p = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_p = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        return torch.cat([avg_p, max_p], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.fc(self.head_drop(feat))


class InceptionBlock1D(nn.Module):
    """Multi-scale 1D Inception block following Ismail Fawaz et al. (2020) & Strodthoff et al. (2021)."""

    def __init__(
        self,
        in_ch: int,
        nb_filters: int = 32,
        kss: tuple[int, ...] = (39, 19, 9),
        bottleneck_size: int = 32,
    ) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_ch, bottleneck_size, kernel_size=1, bias=False)
            if bottleneck_size > 0
            else nn.Identity()
        )
        conv_in = bottleneck_size if bottleneck_size > 0 else in_ch
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(conv_in, nb_filters, kernel_size=k, padding=(k - 1) // 2, bias=False)
                for k in kss
            ]
        )
        self.conv_pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False),
        )
        out_ch = (len(kss) + 1) * nb_filters
        self.bn_relu = nn.Sequential(nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottled = self.bottleneck(x)
        branches = [c(bottled) for c in self.convs] + [self.conv_pool(x)]
        return self.bn_relu(torch.cat(branches, dim=1))


class InceptionShortcut1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return self.act(out + self.bn(self.conv(inp)))


class Inception1D(nn.Module):
    """
    Strodthoff et al. (IEEE JBHI 2021) PTB-XL 100 Hz Inception1D (InceptionTime) benchmark:
      - Internal 5x AvgPool1d downsampling from 500 Hz [B, 12, 5000] -> 100 Hz [B, 12, 1000]
      - depth=6 InceptionBlock1D (kss=(39, 19, 9), nb_filters=32, bottleneck=32) with residual
        shortcuts every 3 blocks -> receptive field = 229 samples @ 100 Hz (2.29 s)
      - AdaptiveConcatPool1d (Avg+Max -> 256-dim) + BatchNorm1d + Dropout + Linear(256, num_classes)
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 13,
        depth: int = 6,
        nb_filters: int = 32,
        bottleneck_size: int = 32,
        kss: tuple[int, ...] = (39, 19, 9),
        downsample_factor: int = 5,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        assert depth % 3 == 0, "depth must be divisible by 3"
        self.depth = depth
        self.downsample = (
            nn.AvgPool1d(kernel_size=downsample_factor, stride=downsample_factor)
            if downsample_factor > 1
            else nn.Identity()
        )
        block_out = (len(kss) + 1) * nb_filters
        self.blocks = nn.ModuleList(
            [
                InceptionBlock1D(
                    in_ch=in_channels if d == 0 else block_out,
                    nb_filters=nb_filters,
                    kss=kss,
                    bottleneck_size=bottleneck_size,
                )
                for d in range(depth)
            ]
        )
        self.shortcuts = nn.ModuleList(
            [
                InceptionShortcut1D(in_channels if i == 0 else block_out, block_out)
                for i in range(depth // 3)
            ]
        )
        feat_dim = block_out * 2
        self.head_bn = nn.BatchNorm1d(feat_dim)
        self.head_drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(feat_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def init_output_bias_from_prevalence(self, prevalences: np.ndarray) -> None:
        p = np.clip(np.asarray(prevalences, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        bias = np.log(p / (1.0 - p))
        with torch.no_grad():
            self.fc.bias.copy_(torch.from_numpy(bias.astype(np.float32)))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        res_in = x
        for d in range(self.depth):
            x = self.blocks[d](x)
            if d % 3 == 2:
                x = self.shortcuts[d // 3](res_in, x)
                res_in = x
        avg_p = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_p = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        return torch.cat([avg_p, max_p], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head_bn(self.forward_features(x))
        return self.fc(self.head_drop(feat))


ARCH_DISPLAY_NAMES = {
    "se_resnet1d": "SEResNet1D_34_DualPool",
    "inception1d": "Inception1D_100Hz_Strodthoff2021",
}


def build_model(arch: str, in_channels: int = 12, num_classes: int = 13) -> nn.Module:
    key = arch.lower().strip()
    if key == "se_resnet1d":
        return SEResNet1D(in_channels=in_channels, num_classes=num_classes)
    if key == "inception1d":
        return Inception1D(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """
    Per-channel effective-N sample-level Masked BCE Loss (pos_weight = 1, calibration-first):
      L_c = sum_i(m_{i,c} * BCE(z_{i,c}, y_{i,c})) / max(sum_i(m_{i,c}), 1)
      L   = mean over active channels (sum_i m_{i,c} > 0)
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    masked = bce * masks
    eff_n = masks.sum(dim=0)  # (C,)
    active = eff_n > 0
    if not active.any():
        return masked.sum() * 0.0
    per_ch = masked.sum(dim=0)[active] / eff_n[active]
    return per_ch.mean()
