# faunet.py
"""
FAU-Net — Feature-Aggregation U-Net for joint OD/OC segmentation.

Architecture:
    1. Standard 4-stage convolutional encoder.
    2. Frequency-Aware (FA) channel attention block at every stage —
       combines (a) GAP statistics and (b) DCT-style high-frequency energy
       (mean of |x - GAP(x)|), producing a channel-wise gate.
    3. Dense Aggregated Skip Connections — every decoder stage concatenates
       all higher-resolution encoder skips (resampled to its size) instead
       of only the matching-stage skip. This is the "feature aggregation"
       contribution that distinguishes FAU-Net from vanilla UNet/UNet++.
    4. Standard 1x1 segmentation head -> (B, 2, H, W).

Loss:
    Standard BCE + Dice (uses the shared BaselineLoss).

Output:
    forward(x) -> (B, 2, H, W) seg logits  (cup, disc)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Frequency-Aware Channel Attention
# ==============================================================================

class FAAttention(nn.Module):
    """Channel attention from low-freq (GAP) and high-freq (residual) energy."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc_low = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.fc_high = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        low = F.adaptive_avg_pool2d(x, 1)                  # (B,C,1,1) — DC term
        high = (x - low).abs().mean(dim=[2, 3], keepdim=True)  # high-freq energy
        gate = torch.sigmoid(self.fc_low(low) + self.fc_high(high))
        return x * gate


# ==============================================================================
# Conv blocks
# ==============================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ==============================================================================
# Full FAU-Net
# ==============================================================================

class FAUNet(nn.Module):
    """FAU-Net: Feature-Aggregation U-Net with Frequency-Aware attention."""

    def __init__(self, in_channels=3, out_channels=2,
                 features=(64, 128, 256, 512)):
        super().__init__()
        c1, c2, c3, c4 = features

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.bottleneck = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)

        # Frequency-aware attention on each encoder skip
        self.fa1 = FAAttention(c1)
        self.fa2 = FAAttention(c2)
        self.fa3 = FAAttention(c3)

        # Decoder with dense aggregated skips
        # dec3: upsample(c4) + (e3, e2 down, e1 down) -> aggregated
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(c3 + c3 + c2 + c1, c3)

        # dec2: upsample(c3) + (e2, e1 down to s2 size, e3 up to s2 size)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c2 + c2 + c1 + c3, c2)

        # dec1: upsample(c2) + (e1, e2 up, e3 up)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c1 + c1 + c2 + c3, c1)

        self.head = nn.Conv2d(c1, out_channels, 1)

    @staticmethod
    def _resize(x, size):
        if x.shape[2:] == size:
            return x
        return F.interpolate(x, size=size, mode='bilinear', align_corners=True)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)                       # H
        e2 = self.enc2(self.pool(e1))           # H/2
        e3 = self.enc3(self.pool(e2))           # H/4
        b  = self.bottleneck(self.pool(e3))     # H/8

        # Frequency-aware attention on skips
        e1a = self.fa1(e1)
        e2a = self.fa2(e2)
        e3a = self.fa3(e3)

        # ── Decoder stage 3 (target spatial = H/4) ───────────────────────
        u3 = self.up3(b)                        # H/4
        size3 = u3.shape[2:]
        d3_in = torch.cat([
            u3,
            self._resize(e3a, size3),
            self._resize(e2a, size3),
            self._resize(e1a, size3),
        ], dim=1)
        d3 = self.dec3(d3_in)                   # (B, c3, H/4)

        # ── Decoder stage 2 (target spatial = H/2) ───────────────────────
        u2 = self.up2(d3)                       # H/2
        size2 = u2.shape[2:]
        d2_in = torch.cat([
            u2,
            self._resize(e2a, size2),
            self._resize(e1a, size2),
            self._resize(e3a, size2),
        ], dim=1)
        d2 = self.dec2(d2_in)                   # (B, c2, H/2)

        # ── Decoder stage 1 (target spatial = H) ─────────────────────────
        u1 = self.up1(d2)                       # H
        size1 = u1.shape[2:]
        d1_in = torch.cat([
            u1,
            self._resize(e1a, size1),
            self._resize(e2a, size1),
            self._resize(e3a, size1),
        ], dim=1)
        d1 = self.dec1(d1_in)                   # (B, c1, H)

        return self.head(d1)


if __name__ == "__main__":
    model = FAUNet()
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"FAU-Net | Input: {x.shape} -> Output: {out.shape}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {n:,}")
