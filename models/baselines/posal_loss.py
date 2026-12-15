# posal_loss.py
"""
pOSAL Loss — Segmentation + Output-space adversarial.

L_pOSAL_G = L_seg + lambda_adv * L_adv
L_pOSAL_D = patch BCE: real on GT mask patches, fake on predicted mask patches.

Differs from BEAL: discriminator is patch-level (PatchGAN) and operates on
the output mask probability maps, not on a separate boundary branch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_CUP, LAMBDA_DISC, LAMBDA_ADV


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


class POSALLoss(nn.Module):
    """pOSAL generator loss: segmentation + output-space adversarial.

    Expects model_output dict with 'seg_logits' (boundary_logits is unused).
    Discriminator score is a patch logit map (B,1,h,w) — target is "all real".
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, model_output, cup_mask, disc_mask, disc_score=None):
        seg_logits = model_output['seg_logits']
        cup_l = seg_logits[:, 0:1]
        disc_l = seg_logits[:, 1:2]

        l_cup = self.bce(cup_l, cup_mask) + self.dice(cup_l, cup_mask)
        l_disc = self.bce(disc_l, disc_mask) + self.dice(disc_l, disc_mask)
        l_seg = LAMBDA_CUP * l_cup + LAMBDA_DISC * l_disc

        l_adv = torch.tensor(0.0, device=seg_logits.device)
        if disc_score is not None:
            target_real = torch.ones_like(disc_score)
            l_adv = F.binary_cross_entropy_with_logits(disc_score, target_real)

        total = l_seg + LAMBDA_ADV * l_adv

        return total, {
            'total':    total.item(),
            'seg':      l_seg.item(),
            'cup':      l_cup.item(),
            'disc':     l_disc.item(),
            'adv':      l_adv.item(),
            'cup_bce':  l_cup.item(),
            'cup_dice': 0.0,
            'disc_bce': l_disc.item(),
            'disc_dice': 0.0,
            'bnd':      0.0,
        }


class PatchDiscriminatorLoss(nn.Module):
    """Patch-level real/fake BCE for the pOSAL discriminator."""

    def forward(self, d_real, d_fake):
        real = torch.ones_like(d_real)
        fake = torch.zeros_like(d_fake)
        return 0.5 * (
            F.binary_cross_entropy_with_logits(d_real, real)
            + F.binary_cross_entropy_with_logits(d_fake, fake)
        )
