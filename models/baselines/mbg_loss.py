# mbg_loss.py
"""
MBG-Net Loss — Segmentation + Multi-scale Boundary supervision.

L_MBG = L_seg + lambda_bnd * L_bnd

Where:
    L_seg = lambda_cup * (BCE + Dice)(cup) + lambda_disc * (BCE + Dice)(disc)
    L_bnd = BCE(pred_boundary, gt_boundary) for cup + disc edges

Boundary GT is extracted on the fly via morphological erosion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_CUP, LAMBDA_DISC, LAMBDA_BND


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


def extract_boundary(mask, kernel_size=3):
    """Extract boundary from a binary mask via morphological erosion."""
    pad = kernel_size // 2
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=pad)
    return (mask - eroded).clamp(0, 1)


class MBGLoss(nn.Module):
    """MBG-Net loss: segmentation + boundary supervision (no adversarial)."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, model_output, cup_mask, disc_mask):
        seg_logits = model_output['seg_logits']
        bnd_logits = model_output['boundary_logits']

        cup_logits  = seg_logits[:, 0:1]
        disc_logits = seg_logits[:, 1:2]

        # ── Segmentation ──────────────────────────────────────────────────
        l_cup_bce  = self.bce(cup_logits, cup_mask)
        l_cup_dice = self.dice(cup_logits, cup_mask)
        l_cup = l_cup_bce + l_cup_dice

        l_disc_bce  = self.bce(disc_logits, disc_mask)
        l_disc_dice = self.dice(disc_logits, disc_mask)
        l_disc = l_disc_bce + l_disc_dice

        l_seg = LAMBDA_CUP * l_cup + LAMBDA_DISC * l_disc

        # ── Boundary ──────────────────────────────────────────────────────
        gt_cup_bnd  = extract_boundary(cup_mask)
        gt_disc_bnd = extract_boundary(disc_mask)
        l_bnd = (self.bce(bnd_logits[:, 0:1], gt_cup_bnd)
                 + self.bce(bnd_logits[:, 1:2], gt_disc_bnd))

        total = l_seg + LAMBDA_BND * l_bnd

        loss_dict = {
            'total':     total.item(),
            'seg':       l_seg.item(),
            'cup_bce':   l_cup_bce.item(),
            'cup_dice':  l_cup_dice.item(),
            'disc_bce':  l_disc_bce.item(),
            'disc_dice': l_disc_dice.item(),
            'bnd':       l_bnd.item(),
        }
        return total, loss_dict
