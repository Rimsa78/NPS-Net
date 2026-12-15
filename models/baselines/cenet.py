# cenet.py
"""
CE-Net — Context Encoder Network for 2D Medical Image Segmentation.
Gu et al., IEEE TMI 2019.

Architecture:
    1. ResNet-34 encoder (from scratch — no pretrained for fair comparison).
    2. DAC — Dense Atrous Convolution block (4 parallel branches with
       atrous rates 1, 3, 5, and 1+3+5 cascaded), summed with the input.
    3. RMP — Residual Multi-kernel Pooling (4 parallel adaptive pools at
       grid sizes 2, 3, 5, 6, then 1x1 reduce, upsample, concat).
    4. Decoder — three transpose-conv up-blocks with skip connections back
       to encoder s2, s1, stem.
    5. (B, 2, H, W) seg logits — channel 0 = cup, 1 = disc.

Loss:
    Standard BCE + Dice (uses the shared BaselineLoss).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# ResNet-34 encoder (matched to BEAL/DoFE/MBG/TriLA/pOSAL)
# ==============================================================================

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet34Encoder(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = self._make_stage(64,  64,  3, stride=1)
        self.stage2 = self._make_stage(64,  128, 4, stride=2)
        self.stage3 = self._make_stage(128, 256, 6, stride=2)
        self.stage4 = self._make_stage(256, 512, 3, stride=2)

    def _make_stage(self, in_ch, out_ch, n, stride):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [BasicBlock(in_ch, out_ch, stride, downsample)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x0 = self.stem(x)
        s1 = self.stage1(x0); s2 = self.stage2(s1)
        s3 = self.stage3(s2); s4 = self.stage4(s3)
        return x0, s1, s2, s3, s4


# ==============================================================================
# DAC — Dense Atrous Convolution
# ==============================================================================

class DACBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))
        self.b4 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=5, dilation=5),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))

    def forward(self, x):
        return x + self.b1(x) + self.b2(x) + self.b3(x) + self.b4(x)


# ==============================================================================
# RMP — Residual Multi-kernel Pooling
# ==============================================================================

class RMPBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool_sizes = [2, 3, 5, 6]
        self.reduces = nn.ModuleList([
            nn.Conv2d(channels, 1, 1) for _ in self.pool_sizes
        ])

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        feats = [x]
        for size, reduce in zip(self.pool_sizes, self.reduces):
            p = F.adaptive_avg_pool2d(x, size)
            r = reduce(p)
            r = F.interpolate(r, size=(h, w), mode='bilinear', align_corners=True)
            feats.append(r)
        return torch.cat(feats, dim=1)   # channels = C + 4


# ==============================================================================
# Decoder block
# ==============================================================================

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.up = nn.ConvTranspose2d(mid_ch, mid_ch, 4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 1)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.up(x)))
        x = self.relu(self.bn3(self.conv2(x)))
        return x


# ==============================================================================
# CE-Net
# ==============================================================================

class CENet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()
        self.encoder = ResNet34Encoder(in_channels)
        self.dac = DACBlock(512)
        self.rmp = RMPBlock(512)
        rmp_out = 512 + 4   # RMP concatenates 4 single-channel pooled maps

        self.dec4 = DecoderBlock(rmp_out, 256, 256)   # H/16 -> H/8
        self.dec3 = DecoderBlock(256 + 256, 128, 128) # H/8 -> H/4 (skip s3)
        self.dec2 = DecoderBlock(128 + 128, 64, 64)   # H/4 -> H/2 (skip s2)
        self.dec1 = DecoderBlock(64 + 64,  32, 32)    # H/2 -> H   (skip s1)

        self.final = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        x0, s1, s2, s3, s4 = self.encoder(x)
        # Context encoder
        c = self.dac(s4)
        c = self.rmp(c)

        d4 = self.dec4(c)                               # -> match s3 size
        if d4.shape[2:] != s3.shape[2:]:
            d4 = F.interpolate(d4, size=s3.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.dec3(torch.cat([d4, s3], dim=1))
        if d3.shape[2:] != s2.shape[2:]:
            d3 = F.interpolate(d3, size=s2.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.dec2(torch.cat([d3, s2], dim=1))
        if d2.shape[2:] != s1.shape[2:]:
            d2 = F.interpolate(d2, size=s1.shape[2:], mode='bilinear', align_corners=True)
        d1 = self.dec1(torch.cat([d2, s1], dim=1))

        out = self.final(d1)
        if out.shape[2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=True)
        return out


if __name__ == "__main__":
    model = CENet()
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"CE-Net | {x.shape} -> {out.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
