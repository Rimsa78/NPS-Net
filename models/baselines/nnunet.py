# nnunet.py
"""
nnU-Net (2D) — A faithful, self-contained reimplementation of the nnU-Net
architectural recipe (Isensee et al., Nat. Methods 2021):

    - Plain encoder-decoder U-Net with 5 stages (no transformer, no attention).
    - InstanceNorm + LeakyReLU(0.01) everywhere.
    - Convolutional downsampling (stride-2 conv), transposed-conv upsampling.
    - Two 3x3 convs per resolution stage.
    - Deep supervision: side-output heads at the 3 deepest decoder levels;
      training loss is a weighted sum across resolutions.
    - Input pad to the next multiple of 32 for safety, undone at output.

Loss:
    Deep-supervised BCE+Dice via nnunet_loss.py.

Output:
    forward(x)              -> (B, 2, H, W) seg logits  (cup, disc)
    forward_with_ds(x)      -> dict { seg_logits, ds: list of (B,2,h,w) at
                                      progressively coarser scales }
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Building blocks
# ==============================================================================

def conv_bn_act(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
        nn.InstanceNorm2d(out_ch, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
    )


class StageBlock(nn.Module):
    """Two 3x3 conv (with optional first-stride for downsampling)."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.c1 = conv_bn_act(in_ch, out_ch, stride=stride)
        self.c2 = conv_bn_act(out_ch, out_ch, stride=1)

    def forward(self, x):
        return self.c2(self.c1(x))


# ==============================================================================
# Full nnU-Net (2D)
# ==============================================================================

class NNUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2,
                 features=(32, 64, 128, 256, 320)):
        super().__init__()
        c1, c2, c3, c4, c5 = features

        # Encoder (stride-2 convs for downsampling, except first)
        self.enc1 = StageBlock(in_channels, c1, stride=1)   # H
        self.enc2 = StageBlock(c1, c2, stride=2)            # H/2
        self.enc3 = StageBlock(c2, c3, stride=2)            # H/4
        self.enc4 = StageBlock(c3, c4, stride=2)            # H/8
        self.bottleneck = StageBlock(c4, c5, stride=2)      # H/16

        # Decoder (transposed conv upsampling + concat skip + StageBlock)
        self.up4  = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.dec4 = StageBlock(c4 * 2, c4)
        self.up3  = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = StageBlock(c3 * 2, c3)
        self.up2  = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = StageBlock(c2 * 2, c2)
        self.up1  = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = StageBlock(c1 * 2, c1)

        # Heads — main + deep supervision at the 3 coarser decoder levels
        self.head_main = nn.Conv2d(c1, out_channels, 1)
        self.head_ds2  = nn.Conv2d(c2, out_channels, 1)
        self.head_ds3  = nn.Conv2d(c3, out_channels, 1)
        self.head_ds4  = nn.Conv2d(c4, out_channels, 1)

    def _pad_to_multiple(self, x, multiple=32):
        H, W = x.shape[2], x.shape[3]
        pad_h = (multiple - H % multiple) % multiple
        pad_w = (multiple - W % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, [0, pad_w, 0, pad_h])
        return x, (H, W, pad_h, pad_w)

    @staticmethod
    def _crop(x, info):
        H, W, pad_h, pad_w = info
        if pad_h or pad_w:
            x = x[..., :H, :W]
        return x

    def _forward_features(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.bottleneck(e4)

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return d1, d2, d3, d4

    def forward(self, x):
        x_p, info = self._pad_to_multiple(x, 32)
        d1, _, _, _ = self._forward_features(x_p)
        out = self.head_main(d1)
        return self._crop(out, info)

    def forward_with_ds(self, x):
        x_p, info = self._pad_to_multiple(x, 32)
        d1, d2, d3, d4 = self._forward_features(x_p)

        main = self.head_main(d1)
        ds2 = self.head_ds2(d2)
        ds3 = self.head_ds3(d3)
        ds4 = self.head_ds4(d4)

        return {
            'seg_logits': self._crop(main, info),
            'ds':         [self._crop(ds2, info),
                           self._crop(ds3, info),
                           self._crop(ds4, info)],
        }


if __name__ == "__main__":
    model = NNUNet()
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"nnU-Net | {x.shape} -> {out.shape}")
    full = model.forward_with_ds(x)
    print("Deep supervision shapes:")
    print(f"  main:  {full['seg_logits'].shape}")
    for i, d in enumerate(full['ds']):
        print(f"  ds{i+2}: {d.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
