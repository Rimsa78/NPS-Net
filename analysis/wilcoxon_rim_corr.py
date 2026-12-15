#!/usr/bin/env python3
"""
Per-sample Rim Correlation Wilcoxon signed-rank test.

Tests H1: NPS-Net rim_corr_i > baseline_rim_corr_i (one-sided, greater)
on RIM-ONE (N=64) and PAPILA (N=488).

NPS-Net uses vanilla forward on RIM-ONE and Polar-TTA on PAPILA.

Usage (from repo root):
    python analysis/wilcoxon_rim_corr.py \\
        --rim-csv  data/rim_one_test.csv \\
        --papila-csv data/papila_test.csv
"""

import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, wilcoxon
from torch.amp import autocast

# ── repo root on path ─────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.config import DEVICE, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, N_THETA
from datasets.dataset import get_external_dataloader
from evaluation.inference import extract_radial_profile, load_model as load_baseline_model
from models.nps_net.model_b4 import AblationB4

NPSNET_CKPT = os.path.join(ROOT, "checkpoints", "nps_net", "best_model.pth")

BASELINES = [
    ("polar_unet", "Polar UNet"),
    ("transunet",  "TransUNet"),
    ("beal",       "BEAL"),
    ("dofe",       "DoFE"),
    ("mbg_net",    "MBG-Net"),
    ("trila",      "TriLA"),
    ("faunet",     "FAU-Net"),
    ("posal",      "pOSAL"),
    ("cenet",      "CE-Net"),
    ("medsam",     "MedSAM"),
    ("nnunet",     "nnU-Net"),
]

# ── Polar-TTA constants ───────────────────────────────────────────────────────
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
def collect_baseline(model, loader):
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
def collect_npsnet(model, loader, use_tta=False):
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


def wilcox_p(nps, base):
    diff = nps - base
    mask = ~np.isnan(diff)
    diff = diff[mask]
    if len(diff) < 2 or np.all(diff == 0):
        return 1.0
    try:
        _, p = wilcoxon(diff, alternative="greater")
        return float(p)
    except Exception:
        return 1.0


def pstar(p):
    if p < 0.001: return r"$^{***}$"
    if p < 0.01:  return r"$^{**}$"
    if p < 0.05:  return r"$^{*}$"
    return "ns"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rim-csv",    required=True, help="CSV for RIM-ONE test set")
    ap.add_argument("--papila-csv", required=True, help="CSV for PAPILA test set")
    ap.add_argument("--out", default="/tmp/wilcox_rim_corr.json")
    args = ap.parse_args()

    rim_loader    = get_external_dataloader(args.rim_csv,    BATCH_SIZE, NUM_WORKERS)
    papila_loader = get_external_dataloader(args.papila_csv, BATCH_SIZE, NUM_WORKERS)

    nm = load_npsnet()
    print("[info] NPS-Net RIM-ONE (vanilla) ...")
    nps_rim = collect_npsnet(nm, rim_loader, use_tta=False)
    print(f"  mean={np.nanmean(nps_rim):.4f}")
    print("[info] NPS-Net PAPILA (Polar-TTA) ...")
    nps_pap = collect_npsnet(nm, papila_loader, use_tta=True)
    print(f"  mean={np.nanmean(nps_pap):.4f}")
    del nm; torch.cuda.empty_cache()

    results = {}
    for key, label in BASELINES:
        print(f"[info] {label} ...")
        try:
            m = load_baseline_model(key)
        except Exception as e:
            print(f"  skip ({e})")
            continue
        b_rim = collect_baseline(m, rim_loader)
        b_pap = collect_baseline(m, papila_loader)
        del m; torch.cuda.empty_cache()
        p_rim = wilcox_p(nps_rim, b_rim)
        p_pap = wilcox_p(nps_pap, b_pap)
        d_rim = float(np.nanmean(nps_rim) - np.nanmean(b_rim))
        d_pap = float(np.nanmean(nps_pap) - np.nanmean(b_pap))
        results[key] = dict(label=label, delta_rim=d_rim, p_rim=p_rim,
                            delta_pap=d_pap, p_pap=p_pap)
        print(f"  RIM Δ={d_rim:+.3f} p={p_rim:.3e}  PAPILA Δ={d_pap:+.3f} p={p_pap:.3e}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {args.out}")

    print("\n% ---- LaTeX table (Tab. wilcox_rim_corr) ----")
    print(r"\begin{tabular}{l cc cc}")
    print(r"\toprule")
    print(r"& \multicolumn{2}{c}{\textbf{RIM-ONE} ($N\!=\!64$)}")
    print(r"& \multicolumn{2}{c}{\textbf{PAPILA} ($N\!=\!488$)} \\")
    print(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    print(r"& $\Delta$ & $p$ & $\Delta$ & $p$ \\")
    print(r"\midrule")
    for key, label in BASELINES:
        if key not in results:
            continue
        r = results[key]
        sr = ("+" if r["delta_rim"] >= 0 else "$-$") + f"{abs(r['delta_rim']):.3f}"
        sp = ("+" if r["delta_pap"] >= 0 else "$-$") + f"{abs(r['delta_pap']):.3f}"
        print(f"{label:<12s} & {sr} & {pstar(r['p_rim']):<14s} & {sp} & {pstar(r['p_pap']):<14s} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
