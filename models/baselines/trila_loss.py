# trila_loss.py
"""
TriLA Loss — Triple-aware: region + boundary + domain alignment.

L_TriLA = L_seg + lambda_bnd * L_bnd + lambda_dom * L_dom_align

Where:
    L_seg       = lambda_cup * (BCE+Dice)(cup) + lambda_disc * (BCE+Dice)(disc)
    L_bnd       = BCE(pred_boundary, gt_boundary)  for cup + disc edges
    L_dom_align = ||global_feat - domain_proto||^2 (mean)
                  — pulls the encoder global feature toward the attended
                    domain prototype (single-source surrogate for the
                    domain-adaptation alignment objective).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_CUP, LAMBDA_DISC, LAMBDA_BND, LAMBDA_DOM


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
    pad = kernel_size // 2
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=pad)
    return (mask - eroded).clamp(0, 1)


class TriLALoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, model_output, cup_mask, disc_mask):
        seg_logits = model_output['seg_logits']
        bnd_logits = model_output['boundary_logits']
        global_feat = model_output['global_feat']      # (B, C)
        domain_proto = model_output['domain_proto']    # (B, C)

        cup_l = seg_logits[:, 0:1]
        disc_l = seg_logits[:, 1:2]

        # ── Region (segmentation) ────────────────────────────────────────
        l_cup_bce  = self.bce(cup_l, cup_mask)
        l_cup_dice = self.dice(cup_l, cup_mask)
        l_cup = l_cup_bce + l_cup_dice

        l_disc_bce  = self.bce(disc_l, disc_mask)
        l_disc_dice = self.dice(disc_l, disc_mask)
        l_disc = l_disc_bce + l_disc_dice

        l_seg = LAMBDA_CUP * l_cup + LAMBDA_DISC * l_disc

        # ── Boundary ─────────────────────────────────────────────────────
        gt_cup_bnd  = extract_boundary(cup_mask)
        gt_disc_bnd = extract_boundary(disc_mask)
        l_bnd = (self.bce(bnd_logits[:, 0:1], gt_cup_bnd)
                 + self.bce(bnd_logits[:, 1:2], gt_disc_bnd))

        # ── Domain alignment ─────────────────────────────────────────────
        l_dom = F.mse_loss(global_feat, domain_proto.detach())

        total = l_seg + LAMBDA_BND * l_bnd + LAMBDA_DOM * l_dom

        loss_dict = {
            'total':     total.item(),
            'seg':       l_seg.item(),
            'cup_bce':   l_cup_bce.item(),
            'cup_dice':  l_cup_dice.item(),
            'disc_bce':  l_disc_bce.item(),
            'disc_dice': l_disc_dice.item(),
            'bnd':       l_bnd.item(),
            'dom':       l_dom.item(),
        }
        return total, loss_dict
