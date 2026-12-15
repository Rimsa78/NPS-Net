#!/usr/bin/env python3
"""
Clinical Scatter Plot — Predicted vs. Ground-Truth vCDR.

Two-panel figure (RIM-ONE | PAPILA). Each point is one patient.
Three series per panel: NPS-Net, nnU-Net, MedSAM.
NPS-Net uses vanilla forward on RIM-ONE and Polar-TTA on PAPILA.

Usage (from repo root):
    python analysis/plot_vcdr_scatter.py \\
        --rim-csv   data/rim_one_test.csv \\
        --papila-csv data/papila_test.csv \\
        --out       figures/vcdr_scatter.png
"""

import argparse
import itertools
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score
from torch.amp import autocast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.config import DEVICE, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, N_THETA
from datasets.dataset import get_external_dataloader
from evaluation.inference import compute_vcdr, load_model as load_baseline_model
from models.nps_net.model_b4 import AblationB4

NPSNET_CKPT = os.path.join(ROOT, "checkpoints", "nps_net", "best_model.pth")

BASELINES = [
    ("nnunet", "nnU-Net", "#D67B4A"),
    ("medsam", "MedSAM",  "#7B68EE"),
]
NPSNET_COLOR = "#0E6655"

_OFFSETS_PX = [0, 8, 16]
_SCALES     = [0.85, 1.0, 1.15]
_TOP_K      = 3
_W_MASS, _W_SHARP, _W_COMPACT = 0.4, 0.4, 0.2


def load_npsnet():
    if not os.path.isfile(NPSNET_CKPT):
        raise FileNotFoundError(
            f"NPS-Net checkpoint not found: {NPSNET_CKPT}\n"
            "Download from HuggingFace: Rimsa66/nps-net"
        )
    m = AblationB4().to(DEVICE)
    state = torch.load(NPSNET_CKPT, map_location=DEVICE, weights_only=False)
    m.load_state_dict(state.get("model_state_dict", state))
    m.eval()
    return m


def _build_polar_grid(cx_offset=0.0, cy_offset=0.0, scale=1.0):
    H = W = IMAGE_SIZE
    cx = (W - 1) / 2.0 + cx_offset
    cy = (H - 1) / 2.0 + cy_offset
    R  = min(H, W) / 2.0 * scale
    theta = torch.linspace(0, 2 * math.pi, N_THETA + 1)[:N_THETA]
    rho   = torch.linspace(0, 1, 256)
    px = cx + R * rho.unsqueeze(1) * torch.cos(theta.unsqueeze(0))
    py = cy + R * rho.unsqueeze(1) * torch.sin(theta.unsqueeze(0))
    return torch.stack([2.0 * px / (W - 1) - 1.0,
                        2.0 * py / (H - 1) - 1.0], dim=-1).unsqueeze(0)


def _build_cartesian_grid(cx_offset=0.0, cy_offset=0.0, scale=1.0):
    H = W = IMAGE_SIZE
    cx = (W - 1) / 2.0 + cx_offset
    cy = (H - 1) / 2.0 + cy_offset
    R  = min(H, W) / 2.0 * scale
    gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                             torch.arange(W, dtype=torch.float32), indexing="ij")
    dx = gx - cx; dy = gy - cy
    rho_c   = torch.sqrt(dx ** 2 + dy ** 2) / R
    theta_c = torch.atan2(dy, dx) % (2 * math.pi)
    inside  = (rho_c <= 1.0).float()
    return torch.stack([theta_c / math.pi - 1.0,
                        2.0 * rho_c - 1.0], dim=-1).unsqueeze(0), inside


def _make_hypotheses():
    pairs = list(itertools.product(_OFFSETS_PX, _OFFSETS_PX))
    hyps  = [(dx, dy, s) for (dx, dy) in pairs for s in _SCALES]
    canonical = (0.0, 0.0, 1.0)
    return [canonical] + [h for h in hyps if h != canonical]


def _self_score(out, inside_dev):
    disc_mass   = out["P_d_polar"].mean(dim=[1, 2, 3])
    sharpness   = out["gamma_d"].mean(dim=[1, 2])
    disc_bin    = (out["Y_d_cart"] > 0.5).float()
    n_disc      = disc_bin.sum(dim=[1, 2, 3]).clamp(min=1.0)
    compactness = (disc_bin * inside_dev.unsqueeze(0).unsqueeze(0)).sum(dim=[1, 2, 3]) / n_disc
    return _W_MASS * disc_mass + _W_SHARP * sharpness + _W_COMPACT * compactness


@torch.no_grad()
def _polar_tta_forward(model, images, hypotheses):
    B = images.size(0)
    H = W = IMAGE_SIZE
    polar_grids, cart_grids, inside_masks = [], [], []
    for (dx, dy, sc) in hypotheses:
        polar_grids.append(_build_polar_grid(dx, dy, sc).to(DEVICE))
        ig, ins = _build_cartesian_grid(dx, dy, sc)
        cart_grids.append(ig.to(DEVICE)); inside_masks.append(ins.to(DEVICE))
    orig_grid = model.polar_grid.grid.clone()
    all_cup, all_disc, all_scores = [], [], []
    for h_idx, _ in enumerate(hypotheses):
        model.polar_grid.grid = polar_grids[h_idx].expand(B, -1, -1, -1)
        orig_inv = model.warper.inv_grid.clone()
        orig_ins = model.warper.inside_circle.clone()
        model.warper.inv_grid      = cart_grids[h_idx].expand(B, -1, -1, -1)
        model.warper.inside_circle = inside_masks[h_idx]
        with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
            out = model(images)
        model.polar_grid.grid      = orig_grid
        model.warper.inv_grid      = orig_inv
        model.warper.inside_circle = orig_ins
        all_cup.append(out["Y_c_cart"]); all_disc.append(out["Y_d_cart"])
        all_scores.append(_self_score(out, inside_masks[h_idx]))
    model.polar_grid.grid = orig_grid
    scores_stk = torch.stack(all_scores, dim=1)
    k = min(_TOP_K, len(hypotheses))
    topk_vals, topk_idx = scores_stk.topk(k, dim=1)
    w = torch.softmax(topk_vals, dim=1)
    ie = topk_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, H, W)
    wc = w.view(B, k, 1, 1, 1)
    cup_prob  = (torch.stack(all_cup,  dim=1).gather(1, ie) * wc).sum(dim=1)
    disc_prob = (torch.stack(all_disc, dim=1).gather(1, ie) * wc).sum(dim=1)
    return cup_prob, disc_prob


@torch.no_grad()
def collect_vcdr_baseline(model, loader):
    pred_vcdrs, gt_vcdrs = [], []
    model.eval()
    for batch in loader:
        x      = batch["image"].to(DEVICE)
        gt_cdr = batch["cdr"]
        with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
            logits = model(x)
        cp = (torch.sigmoid(logits[:, 0:1]) > 0.5).float()
        dp = (torch.sigmoid(logits[:, 1:2]) > 0.5).float()
        for i in range(x.size(0)):
            pred_vcdrs.append(compute_vcdr(cp[i, 0], dp[i, 0]))
            gt_vcdrs.append(gt_cdr[i].item())
    return np.array(pred_vcdrs), np.array(gt_vcdrs)


@torch.no_grad()
def collect_vcdr_npsnet(model, loader, use_tta=False):
    pred_vcdrs, gt_vcdrs = [], []
    hypotheses = _make_hypotheses() if use_tta else None
    model.eval()
    for batch in loader:
        x      = batch["image"].to(DEVICE)
        gt_cdr = batch["cdr"]
        if use_tta:
            cup_prob, disc_prob = _polar_tta_forward(model, x, hypotheses)
            cp = (cup_prob  > 0.5).float()
            dp = (disc_prob > 0.5).float()
        else:
            with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
                out = model(x)
            cp = (out["Y_c_cart"] > 0.5).float()
            dp = (out["Y_d_cart"] > 0.5).float()
        for i in range(x.size(0)):
            pred_vcdrs.append(compute_vcdr(cp[i, 0], dp[i, 0]))
            gt_vcdrs.append(gt_cdr[i].item())
    return np.array(pred_vcdrs), np.array(gt_vcdrs)


def plot_panel(ax, series, subtitle):
    lims = [0, 1]
    ax.plot(lims, lims, "--", color="#888888", linewidth=1.2, zorder=1,
            label="Perfect prediction")
    for z, s in enumerate(series):
        gt, pred, color, lbl = s["gt"], s["pred"], s["color"], s["label"]
        ax.scatter(gt, pred, s=s.get("marker_size", 32), alpha=s.get("alpha", 0.55),
                   color=color, edgecolors="none", zorder=2 + 2 * z, label=None)
        if len(gt) > 1 and np.std(gt) > 1e-6:
            coeffs = np.polyfit(gt, pred, 1)
            xs = np.linspace(0, 1, 100)
            ax.plot(xs, np.polyval(coeffs, xs), "-", color=color, linewidth=2,
                    zorder=3 + 2 * z)
            r2 = r2_score(gt, pred)
            ax.scatter([], [], s=50, color=color, label=f"{lbl}  (R²={r2:.3f})")
        else:
            ax.scatter([], [], s=50, color=color, label=lbl)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Ground-Truth vCDR", fontsize=14, fontweight="bold")
    ax.set_ylabel("Predicted vCDR",    fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=15, fontweight="bold", pad=10)
    ax.tick_params(labelsize=12)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=11, loc="upper left", frameon=True, fancybox=True, edgecolor="gray")
    ax.grid(True, alpha=0.25, linewidth=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rim-csv",    required=True)
    ap.add_argument("--papila-csv", required=True)
    ap.add_argument("--out", default="figures/vcdr_scatter.png")
    ap.add_argument("--dpi", type=int, default=250)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rim_loader    = get_external_dataloader(args.rim_csv,    BATCH_SIZE, NUM_WORKERS)
    papila_loader = get_external_dataloader(args.papila_csv, BATCH_SIZE, NUM_WORKERS)

    rim_results, papila_results = {}, {}
    for key, label, color in BASELINES:
        print(f"[info] {label} ...")
        m = load_baseline_model(key)
        rim_results[key]    = collect_vcdr_baseline(m, rim_loader)
        papila_results[key] = collect_vcdr_baseline(m, papila_loader)
        del m; torch.cuda.empty_cache()

    print("[info] NPS-Net RIM-ONE (vanilla) ...")
    nps = load_npsnet()
    nps_rim_pred,    nps_rim_gt    = collect_vcdr_npsnet(nps, rim_loader,    use_tta=False)
    print("[info] NPS-Net PAPILA (Polar-TTA) ...")
    nps_papila_pred, nps_papila_gt = collect_vcdr_npsnet(nps, papila_loader, use_tta=True)
    del nps; torch.cuda.empty_cache()

    def _series(results, gt_nps, pred_nps):
        s = []
        for key, label, color in BASELINES:
            pred, gt = results[key]
            s.append(dict(label=label, color=color, gt=gt, pred=pred,
                          marker_size=30, alpha=0.55))
        s.append(dict(label="NPS-Net (Ours)", color=NPSNET_COLOR,
                      gt=gt_nps, pred=pred_nps, marker_size=36, alpha=0.75))
        return s

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5.8))
    plot_panel(ax_l, _series(rim_results,    nps_rim_gt,    nps_rim_pred),    "RIM-ONE")
    plot_panel(ax_r, _series(papila_results, nps_papila_gt, nps_papila_pred), "PAPILA")
    plt.tight_layout(w_pad=3.0)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"\n[done] → {args.out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
