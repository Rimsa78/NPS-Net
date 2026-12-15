#!/usr/bin/env python3
"""
Rim-Correlation Scatter — NPS-Net vs. baseline (per-sample).

Two-panel figure (RIM-ONE | PAPILA). Each point is one patient.
X-axis: baseline per-sample rim Pearson r.
Y-axis: NPS-Net per-sample rim Pearson r.
Points above the diagonal → NPS-Net wins.

NPS-Net uses vanilla forward on RIM-ONE and Polar-TTA on PAPILA.

Usage (from repo root):
    python analysis/plot_rim_corr_scatter.py \\
        --rim-csv   data/rim_one_test.csv \\
        --papila-csv data/papila_test.csv \\
        --out       figures/rim_corr_scatter.png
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
from scipy.stats import pearsonr
from torch.amp import autocast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.config import DEVICE, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, N_THETA
from datasets.dataset import get_external_dataloader
from evaluation.inference import extract_radial_profile, load_model as load_baseline_model
from models.nps_net.model_b4 import AblationB4

NPSNET_CKPT = os.path.join(ROOT, "checkpoints", "nps_net", "best_model.pth")

# Only two representative baselines for the scatter (matches vCDR scatter)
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
    polar_grids, cart_grids, inside_masks = [], [], []
    for (dx, dy, sc) in hypotheses:
        polar_grids.append(_build_polar_grid(dx, dy, sc).to(DEVICE))
        ig, ins = _build_cartesian_grid(dx, dy, sc)
        cart_grids.append(ig.to(DEVICE))
        inside_masks.append(ins.to(DEVICE))
    orig_grid = model.polar_grid.grid.clone()
    all_r_c, all_r_d, all_scores = [], [], []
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
        all_r_c.append(out["r_c_m"])
        all_r_d.append(out["r_d_m"])
        all_scores.append(_self_score(out, inside_masks[h_idx]))
    model.polar_grid.grid = orig_grid
    scores_stk = torch.stack(all_scores, dim=1)
    k = min(_TOP_K, len(hypotheses))
    topk_vals, topk_idx = scores_stk.topk(k, dim=1)
    w = torch.softmax(topk_vals, dim=1).view(B, k, 1)
    r_c_avg = (torch.stack(all_r_c, dim=1).gather(
        1, topk_idx.unsqueeze(-1).expand(-1, -1, N_THETA)) * w).sum(dim=1)
    r_d_avg = (torch.stack(all_r_d, dim=1).gather(
        1, topk_idx.unsqueeze(-1).expand(-1, -1, N_THETA)) * w).sum(dim=1)
    return r_c_avg, r_d_avg


@torch.no_grad()
def collect_rim_corr_baseline(model, loader):
    corrs = []
    model.eval()
    for batch in loader:
        x    = batch["image"].to(DEVICE)
        gt_c = batch["cup_mask"].to(DEVICE)
        gt_d = batch["disc_mask"].to(DEVICE)
        with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
            logits = model(x)
        cp = (torch.sigmoid(logits[:, 0:1]) > 0.5).float()
        dp = (torch.sigmoid(logits[:, 1:2]) > 0.5).float()
        for i in range(x.size(0)):
            rim_p = (extract_radial_profile(dp[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE) -
                     extract_radial_profile(cp[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE))
            rim_g = (extract_radial_profile(gt_d[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE) -
                     extract_radial_profile(gt_c[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE))
            if rim_g.std() > 1e-6 and rim_p.std() > 1e-6:
                c, _ = pearsonr(rim_p, rim_g)
                corrs.append(float(c))
            else:
                corrs.append(float("nan"))
    return np.array(corrs)


@torch.no_grad()
def collect_rim_corr_npsnet(model, loader, use_tta=False):
    corrs = []
    hypotheses = _make_hypotheses() if use_tta else None
    model.eval()
    for batch in loader:
        x    = batch["image"].to(DEVICE)
        gt_c = batch["cup_mask"].to(DEVICE)
        gt_d = batch["disc_mask"].to(DEVICE)
        if use_tta:
            r_c_avg, r_d_avg = _polar_tta_forward(model, x, hypotheses)
        else:
            with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
                out = model(x)
            r_c_avg = out["r_c_m"]
            r_d_avg = out["r_d_m"]
        for i in range(x.size(0)):
            rim_p = r_d_avg[i].cpu().numpy() - r_c_avg[i].cpu().numpy()
            rim_g = (extract_radial_profile(gt_d[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE) -
                     extract_radial_profile(gt_c[i, 0].cpu().numpy().astype(np.uint8), N_THETA, IMAGE_SIZE))
            if rim_g.std() > 1e-6 and rim_p.std() > 1e-6:
                c, _ = pearsonr(rim_p, rim_g)
                corrs.append(float(c))
            else:
                corrs.append(float("nan"))
    return np.array(corrs)


def _pct_above(nps_corr, base_corr):
    mask = ~(np.isnan(nps_corr) | np.isnan(base_corr))
    if mask.sum() == 0:
        return float("nan")
    return 100.0 * (nps_corr[mask] > base_corr[mask]).mean()


def plot_panel(ax, nps_corr, baseline_series, subtitle):
    lims = [-1, 1]
    ax.plot(lims, lims, "--", color="#888888", linewidth=1.2, zorder=1,
            label="Equal performance")
    for z, (base_corr, color, lbl) in enumerate(baseline_series):
        mask = ~(np.isnan(nps_corr) | np.isnan(base_corr))
        x = base_corr[mask]; y = nps_corr[mask]
        pct = 100.0 * (y > x).mean()
        ax.scatter(x, y, s=28, alpha=0.50, color=color, edgecolors="none",
                   zorder=2 + 2 * z, label=f"vs {lbl}  ({pct:.0f}% wins)")
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Baseline Rim Corr (Pearson r)", fontsize=14, fontweight="bold")
    ax.set_ylabel("NPS-Net Rim Corr (Pearson r)",  fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=15, fontweight="bold", pad=10)
    ax.tick_params(labelsize=12)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=11, loc="upper left", frameon=True, fancybox=True, edgecolor="gray")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    # Shade region above diagonal (NPS-Net wins)
    ax.fill_between([-1.05, 1.05], [-1.05, 1.05], [1.05, 1.05],
                    alpha=0.04, color=NPSNET_COLOR, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rim-csv",    required=True)
    ap.add_argument("--papila-csv", required=True)
    ap.add_argument("--out", default="figures/rim_corr_scatter.png")
    ap.add_argument("--dpi", type=int, default=250)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rim_loader    = get_external_dataloader(args.rim_csv,    BATCH_SIZE, NUM_WORKERS)
    papila_loader = get_external_dataloader(args.papila_csv, BATCH_SIZE, NUM_WORKERS)

    print("[info] NPS-Net RIM-ONE (vanilla) ...")
    nps = load_npsnet()
    nps_rim = collect_rim_corr_npsnet(nps, rim_loader, use_tta=False)
    print(f"  mean={np.nanmean(nps_rim):.4f}")
    print("[info] NPS-Net PAPILA (Polar-TTA) ...")
    nps_pap = collect_rim_corr_npsnet(nps, papila_loader, use_tta=True)
    print(f"  mean={np.nanmean(nps_pap):.4f}")
    del nps; torch.cuda.empty_cache()

    rim_series, pap_series = [], []
    for key, label, color in BASELINES:
        print(f"[info] {label} ...")
        m = load_baseline_model(key)
        b_rim = collect_rim_corr_baseline(m, rim_loader)
        b_pap = collect_rim_corr_baseline(m, papila_loader)
        del m; torch.cuda.empty_cache()
        rim_series.append((b_rim, color, label))
        pap_series.append((b_pap, color, label))
        print(f"  RIM mean={np.nanmean(b_rim):.4f}  PAPILA mean={np.nanmean(b_pap):.4f}")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5.8))
    plot_panel(ax_l, nps_rim, rim_series, "RIM-ONE")
    plot_panel(ax_r, nps_pap, pap_series, "PAPILA")
    plt.tight_layout(w_pad=3.0)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"\n[done] → {args.out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
