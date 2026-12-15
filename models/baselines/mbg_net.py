# mbg_net.py
"""
MBG-Net — Multi-scale Boundary-Guided Network for joint OD and OC segmentation.

Architecture:
    1. ResNet-34 encoder (from scratch — no pretrained weights for fair
       comparison with BEAL / DoFE).
    2. Multi-Scale Boundary Guidance (MSBG) module that aggregates features
       across encoder stages and predicts auxiliary boundary maps for the
       cup and disc (deep supervision at the encoder side).
    3. Boundary-Guided Decoder where each decoder stage receives the
       boundary attention map as a soft spatial gate fused with the skip
       connection.
    4. Two output heads: (B, 2, H, W) segmentation + (B, 2, H, W) boundary.

Loss:
    L = L_seg(BCE+Dice) + lambda_bnd * L_bnd(BCE on extracted GT boundaries)

Output:
    forward(x)              -> (B, 2, H, W)  seg logits  (channel 0 = cup, 1 = disc)
    forward_with_boundary(x) -> dict { seg_logits, boundary_logits }
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# ResNet-34 building blocks (matched to BEAL / DoFE for fair comparison)
# ==============================================================================

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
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
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = self._make_stage(64,  64,  3, stride=1)
        self.stage2 = self._make_stage(64,  128, 4, stride=2)
        self.stage3 = self._make_stage(128, 256, 6, stride=2)
        self.stage4 = self._make_stage(256, 512, 3, stride=2)

    def _make_stage(self, in_ch, out_ch, n_blocks, stride):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [BasicBlock(in_ch, out_ch, stride, downsample)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x0 = self.stem(x)
        s1 = self.stage1(x0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return [s1, s2, s3, s4]


# ==============================================================================
# Multi-Scale Boundary Guidance module
# ==============================================================================

class MSBGModule(nn.Module):
    """Aggregates [s1,s2,s3,s4] -> boundary logits + per-stage boundary attention.

    The boundary logits are auxiliary outputs (deep supervision).
    The attention maps are returned at the spatial resolutions of s1..s4 so
    the decoder can use them as soft spatial gates on the skip connections.
    """

    def __init__(self, stage_channels=(64, 128, 256, 512), proj_dim=32,
                 out_channels=2):
        super().__init__()
        c1, c2, c3, c4 = stage_channels
        self.reduce1 = nn.Conv2d(c1, proj_dim, 1)
        self.reduce2 = nn.Conv2d(c2, proj_dim, 1)
        self.reduce3 = nn.Conv2d(c3, proj_dim, 1)
        self.reduce4 = nn.Conv2d(c4, proj_dim, 1)

        self.fuse = nn.Sequential(
            nn.Conv2d(4 * proj_dim, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.boundary_head = nn.Conv2d(32, out_channels, 1)

        # Per-class soft spatial gate (cup edge + disc edge -> single map)
        self.gate_proj = nn.Conv2d(out_channels, 1, 1)

    def forward(self, features, target_size):
        """
        features: [s1, s2, s3, s4]
        target_size: (H, W) of the original image

        Returns:
            boundary_logits: (B, 2, H, W) auxiliary boundary prediction
            gates: list of (B, 1, h_i, w_i) soft attention maps aligned with
                   each encoder stage spatial size.
        """
        s1, s2, s3, s4 = features
        H, W = target_size

        f1 = F.interpolate(self.reduce1(s1), (H, W), mode='bilinear', align_corners=True)
        f2 = F.interpolate(self.reduce2(s2), (H, W), mode='bilinear', align_corners=True)
        f3 = F.interpolate(self.reduce3(s3), (H, W), mode='bilinear', align_corners=True)
        f4 = F.interpolate(self.reduce4(s4), (H, W), mode='bilinear', align_corners=True)

        fused = self.fuse(torch.cat([f1, f2, f3, f4], dim=1))   # (B, 32, H, W)
        boundary_logits = self.boundary_head(fused)             # (B, 2, H, W)

        # Soft spatial gate (boundary saliency); boost decoder activations on edges
        gate = torch.sigmoid(self.gate_proj(boundary_logits))   # (B, 1, H, W)

        gates = [
            F.interpolate(gate, size=s.shape[2:], mode='bilinear', align_corners=True)
            for s in features
        ]
        return boundary_logits, gates


# ==============================================================================
# Boundary-Guided Decoder
# ==============================================================================

class BGDecoderBlock(nn.Module):
    """Upsample, gate skip with boundary attention, concat, double conv."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                     kernel_size=2, stride=2)
        cat_ch = in_channels // 2 + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(cat_ch, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip, gate):
        x = self.up(x)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        # Boundary-guided gating: emphasise but do not erase non-edge regions
        skip = skip * (1.0 + gate)
        return self.conv(torch.cat([skip, x], dim=1))


class BGDecoder(nn.Module):
    def __init__(self, out_channels=2):
        super().__init__()
        self.dec4 = BGDecoderBlock(512, 256, 256)
        self.dec3 = BGDecoderBlock(256, 128, 128)
        self.dec2 = BGDecoderBlock(128, 64,  64)
        self.final = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1),
        )

    def forward(self, features, gates):
        s1, s2, s3, s4 = features
        g1, g2, g3, _g4 = gates
        x = self.dec4(s4, s3, g3)
        x = self.dec3(x, s2, g2)
        x = self.dec2(x, s1, g1)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)
        return self.final(x)


# ==============================================================================
# Full MBG-Net
# ==============================================================================

class MBGNet(nn.Module):
    """MBG-Net: Multi-scale Boundary-Guided Network."""

    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()
        self.encoder = ResNet34Encoder(in_channels)
        self.msbg = MSBGModule(stage_channels=(64, 128, 256, 512),
                               proj_dim=32, out_channels=out_channels)
        self.decoder = BGDecoder(out_channels)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        features = self.encoder(x)
        _, gates = self.msbg(features, (H, W))
        return self.decoder(features, gates)

    def forward_with_boundary(self, x):
        H, W = x.shape[2], x.shape[3]
        features = self.encoder(x)
        boundary_logits, gates = self.msbg(features, (H, W))
        seg_logits = self.decoder(features, gates)
        return {
            'seg_logits': seg_logits,
            'boundary_logits': boundary_logits,
        }


if __name__ == "__main__":
    model = MBGNet(in_channels=3, out_channels=2)
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"MBG-Net | Input: {x.shape} -> Seg Output: {out.shape}")
    full = model.forward_with_boundary(x)
    print(f"MBG-Net | Seg: {full['seg_logits'].shape}, "
          f"Bnd: {full['boundary_logits'].shape}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {n:,}")
