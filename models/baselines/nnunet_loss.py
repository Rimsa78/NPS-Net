# nnunet_loss.py
"""
nnU-Net Loss — Deep-supervised BCE + Dice (cup, disc).

Following the nnU-Net recipe, the per-resolution losses are summed with
exponentially-decaying weights (the deepest output gets the smallest
weight). For our 2D variant we have:
    - main   resolution (H)        weight 1.0
    - ds2    resolution (H/2)      weight 0.5
    - ds3    resolution (H/4)      weight 0.25
    - ds4    resolution (H/8)      weight 0.125
The weights are normalised to sum to 1.

GT masks are downsampled (nearest) to match each side-output resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_CUP, LAMBDA_DISC


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        p_flat = p.reshape(-1)
        t_flat = targets.reshape(-1)
        inter = (p_flat * t_flat).sum()
        return 1.0 - (2.0 * inter + self.smooth) / (
            p_flat.sum() + t_flat.sum() + self.smooth)


def _seg_loss(logits, cup_mask, disc_mask, bce, dice):
    cup_l = logits[:, 0:1]
    disc_l = logits[:, 1:2]
    l_cup = bce(cup_l, cup_mask) + dice(cup_l, cup_mask)
    l_disc = bce(disc_l, disc_mask) + dice(disc_l, disc_mask)
    return LAMBDA_CUP * l_cup + LAMBDA_DISC * l_disc


def _resize_mask(mask, target_size):
    if mask.shape[2:] == target_size:
        return mask
    return F.interpolate(mask, size=target_size, mode='nearest')


class NNUNetLoss(nn.Module):
    """Deep-supervised BCE+Dice across main + 3 side-outputs."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        # Normalise so weights sum to 1
        raw = [1.0, 0.5, 0.25, 0.125]
        s = sum(raw)
        self.weights = [w / s for w in raw]

    def forward(self, model_output, cup_mask, disc_mask):
        main = model_output['seg_logits']
        sides = model_output['ds']

        l_main = _seg_loss(main, cup_mask, disc_mask, self.bce, self.dice)

        l_ds = []
        for s in sides:
            cup_t = _resize_mask(cup_mask, s.shape[2:])
            disc_t = _resize_mask(disc_mask, s.shape[2:])
            l_ds.append(_seg_loss(s, cup_t, disc_t, self.bce, self.dice))

        total = (self.weights[0] * l_main
                 + self.weights[1] * l_ds[0]
                 + self.weights[2] * l_ds[1]
                 + self.weights[3] * l_ds[2])

        return total, {
            'total': total.item(),
            'main':  l_main.item(),
            'ds2':   l_ds[0].item(),
            'ds3':   l_ds[1].item(),
            'ds4':   l_ds[2].item(),
        }
