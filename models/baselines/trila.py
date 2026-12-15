# trila.py
"""
TriLA — Triple-aware Learning Architecture for joint OD/OC segmentation
with domain-adaptation focus (JBHI 2024 style).

Three "aware" branches share a single encoder and contribute complementary
supervision in a single-task, single-network formulation:

    1. Region-aware branch  -> (B, 2, H, W) seg logits  (cup, disc)
    2. Boundary-aware branch -> (B, 2, H, W) edge logits (cup edge, disc edge)
    3. Domain-aware branch   -> (B, K) domain prototype attention

The domain-aware branch implements a single-source surrogate for the
JBHI domain-adaptation idea: a learnable bank of K domain prototypes is
softly attended to from the global feature, and an MMD-style alignment
loss between batch features and the attended prototype is added at training
time (handled in trila_loss.py).

Output:
    forward(x) -> (B, 2, H, W) seg logits
    forward_with_aux(x) -> dict { seg_logits, boundary_logits,
                                  domain_attn, global_feat }
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# ResNet-34 encoder (shared with BEAL/DoFE/MBG-Net)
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
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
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
# Decoder shared by region + boundary heads
# ==============================================================================

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        cat_ch = in_ch // 2 + skip_ch
        self.conv = nn.Sequential(
            nn.Conv2d(cat_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class SharedDecoder(nn.Module):
    """Returns the H/4 feature map; heads pick from there."""

    def __init__(self):
        super().__init__()
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64,  64)

    def forward(self, features):
        s1, s2, s3, s4 = features
        x = self.dec4(s4, s3)
        x = self.dec3(x, s2)
        x = self.dec2(x, s1)        # (B, 64, H/4, W/4)
        return x


# ==============================================================================
# Domain-aware branch
# ==============================================================================

class DomainProtoBank(nn.Module):
    """Learnable bank of K domain prototypes; soft-attends from global feature.

    Returns:
        attn:  (B, K) softmax attention to each prototype
        proto: (B, C) attended prototype (used by alignment loss)
    """

    def __init__(self, feat_dim=512, n_domains=4):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(n_domains, feat_dim) * 0.02)
        self.q = nn.Linear(feat_dim, feat_dim)
        self.k = nn.Linear(feat_dim, feat_dim)

    def forward(self, global_feat):
        q = self.q(global_feat)                      # (B, C)
        k = self.k(self.prototypes)                  # (K, C)
        attn = F.softmax(q @ k.t() / (q.shape[-1] ** 0.5), dim=1)  # (B, K)
        proto = attn @ self.prototypes               # (B, C)
        return attn, proto


# ==============================================================================
# Full TriLA
# ==============================================================================

class TriLA(nn.Module):
    """Triple-aware Learning Architecture.

    Single shared encoder + shared decoder; three lightweight heads:
        - region head (segmentation logits)
        - boundary head (edge logits)
        - domain head (prototype attention + global feature for alignment)
    """

    def __init__(self, in_channels=3, out_channels=2, n_domains=4):
        super().__init__()
        self.encoder = ResNet34Encoder(in_channels)
        self.decoder = SharedDecoder()

        # Region (segmentation) head
        self.region_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1),
        )
        # Boundary head — same input feature, separate path
        self.boundary_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1),
        )
        # Domain head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.domain_bank = DomainProtoBank(feat_dim=512, n_domains=n_domains)

    def _shared_features(self, x):
        H, W = x.shape[2], x.shape[3]
        feats = self.encoder(x)                  # [s1, s2, s3, s4]
        dec_feat = self.decoder(feats)           # (B, 64, H/4, W/4)
        dec_feat = F.interpolate(dec_feat, size=(H, W), mode='bilinear',
                                 align_corners=True)
        return feats, dec_feat

    def forward(self, x):
        _, dec_feat = self._shared_features(x)
        return self.region_head(dec_feat)

    def forward_with_aux(self, x):
        feats, dec_feat = self._shared_features(x)
        seg_logits = self.region_head(dec_feat)
        bnd_logits = self.boundary_head(dec_feat)

        global_feat = self.global_pool(feats[-1]).flatten(1)   # (B, 512)
        attn, proto = self.domain_bank(global_feat)

        return {
            'seg_logits':      seg_logits,
            'boundary_logits': bnd_logits,
            'domain_attn':     attn,
            'global_feat':     global_feat,
            'domain_proto':    proto,
        }


if __name__ == "__main__":
    model = TriLA()
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"TriLA | Input: {x.shape} -> Seg Output: {out.shape}")
    full = model.forward_with_aux(x)
    print(f"TriLA | Seg: {full['seg_logits'].shape}, "
          f"Bnd: {full['boundary_logits'].shape}, "
          f"DomAttn: {full['domain_attn'].shape}, "
          f"Feat: {full['global_feat'].shape}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {n:,}")
