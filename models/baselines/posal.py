# posal.py
"""
pOSAL — patch-based Output Space Adversarial Learning for joint OD/OC
segmentation. Wang et al., MICCAI 2019.

Architecture:
    1. ResNet-34 encoder + UNet-style decoder -> (B, 2, H, W) seg logits
       (channel 0 = cup, channel 1 = disc).
    2. Patch discriminator (PatchGAN) on the **output space** (cup+disc
       prediction maps) — distinguishes predicted masks from GT masks at
       patch level (not image-level). This is the core distinction from
       BEAL (which uses an image-level discriminator on boundary maps).

Single-source variant: The original pOSAL trains on labeled source +
unlabeled target. Here we apply the patch output-space adversarial
objective on labeled training data as a regulariser to encourage
mask-distribution priors (smoothness, connectivity) — same role the
adversarial term plays in pOSAL.

Training drops into the existing BEAL training loop (alternating
generator/discriminator) — see train.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        return [s1, s2, s3, s4]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        cat = in_ch // 2 + skip_ch
        self.conv = nn.Sequential(
            nn.Conv2d(cat, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        dy = skip.size(2) - x.size(2); dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class PatchDiscriminator(nn.Module):
    """PatchGAN-style output-space discriminator (70x70 receptive field).

    Input: (B, 2, H, W) — predicted or GT mask probabilities (cup, disc).
    Output: (B, 1, H/16, W/16) patch logits (real/fake per patch).
    """

    def __init__(self, in_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),  # patch logits
        )

    def forward(self, x):
        return self.net(x)


class POSAL(nn.Module):
    """pOSAL generator: encoder-decoder for joint OD/OC segmentation."""

    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()
        self.encoder = ResNet34Encoder(in_channels)
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64,  64)
        self.final = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1),
        )

    def forward(self, x):
        s1, s2, s3, s4 = self.encoder(x)
        x = self.dec4(s4, s3)
        x = self.dec3(x, s2)
        x = self.dec2(x, s1)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)
        return self.final(x)

    def forward_with_boundary(self, x):
        """Compatibility shim so the BEAL training loop works for pOSAL too.

        pOSAL has no boundary branch — return zeros for the boundary channel
        so the loss can ignore it (lambda_bnd is set to 0 in pOSAL loss).
        """
        seg = self.forward(x)
        return {'seg_logits': seg,
                'boundary_logits': torch.zeros_like(seg)}


if __name__ == "__main__":
    g = POSAL(); d = PatchDiscriminator()
    x = torch.randn(2, 3, 512, 512)
    out = g(x)
    fake = torch.sigmoid(out).detach()
    d_out = d(fake)
    print(f"pOSAL Gen | {x.shape} -> {out.shape}")
    print(f"pOSAL Disc | {fake.shape} -> {d_out.shape}")
    print(f"Gen params: {sum(p.numel() for p in g.parameters()):,}")
    print(f"Disc params: {sum(p.numel() for p in d.parameters()):,}")
