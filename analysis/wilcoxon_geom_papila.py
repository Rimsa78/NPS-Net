#!/usr/bin/env python3
"""
Per-sample geometric-metric Wilcoxon signed-rank test on PAPILA (N=488).

NPS-Net uses Polar-TTA (27 hypotheses, top-K=3) — identical to the paper's
PAPILA evaluation so metrics match Table tab:papila exactly.

Metrics compared (NPS-Net vs each baseline):
  - vCDR MAE   (lower is better → test NPS errors < baseline errors)
  - Rim MAE    (lower is better)
  - Rim Corr   (higher is better → test NPS corrs > baseline corrs)

Usage (from repo root):
    python analysis/wilcoxon_geom_papila.py --papila-csv data/papila_test.csv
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.config import DEVICE, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, N_THETA
from datasets.dataset import get_external_dataloader
from evaluation.inference import (
    load_model as load_baseline_model,
    compute_vcdr,
    extract_radial_profile,
)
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

_OFFSETS_PX = [0, 8, 16]
_SCALES     = [0.85, 1.0, 1.15]
_TOP_K      = 3
_W_MASS, _W_SHARP, _W_COMPACT = 0.4, 0.4, 0.2


# ── Polar-TTA helpers ─────────────────────────────────────────────────────────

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
        cart_grids.append(ig.to(DEVICE))
        inside_masks.append(ins.to(DEVICE))
    orig_grid = model.polar_grid.grid.clone()
    all_cup, all_disc, all_r_c, all_r_d, all_scores = [], [], [], [], []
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
        all_cup.append(out["Y_c_cart"])
        all_disc.append(out["Y_d_cart"])
        all_r_c.append(out["r_c_m"])
        all_r_d.append(out["r_d_m"])
        all_scores.append(_self_score(out, inside_masks[h_idx]))
    model.polar_grid.grid = orig_grid
    scores_stk = torch.stack(all_scores, dim=1)
    k = min(_TOP_K, len(hypotheses))
    topk_vals, topk_idx = scores_stk.topk(k, dim=1)
    w = torch.softmax(topk_vals, dim=1)
    ie = topk_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, H, W)
    ir = topk_idx.unsqueeze(-1).expand(-1, -1, N_THETA)
    wc = w.view(B, k, 1, 1, 1)
    wr = w.view(B, k, 1)
    cup_prob  = (torch.stack(all_cup,  dim=1).gather(1, ie) * wc).sum(dim=1)
    disc_prob = (torch.stack(all_disc, dim=1).gather(1, ie) * wc).sum(dim=1)
    r_c_avg   = (torch.stack(all_r_c,  dim=1).gather(1, ir) * wr).sum(dim=1)
    r_d_avg   = (torch.stack(all_r_d,  dim=1).gather(1, ir) * wr).sum(dim=1)
    return cup_prob, disc_prob, r_c_avg, r_d_avg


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


# ── Per-sample metric collectors ─────────────────────────────────────────────

@torch.no_grad()
def collect_baseline(model, loader):
    vcdr_ae, rim_mae_arr, rim_corr_arr = [], [], []
    model.eval()
    for batch in loader:
        x      = batch["image"].to(DEVICE)
        gt_c   = batch["cup_mask"].to(DEVICE)
        gt_d   = batch["disc_mask"].to(DEVICE)
        gt_cdr = batch["cdr"]
        with autocast("cuda", enabled=(str(DEVICE) == "cuda")):
            logits = model(x)
        cp = (torch.sigmoid(logits[:, 0:1]) > 0.5).float()
        dp = (torch.sigmoid(logits[:, 1:2]) > 0.5).float()
        for i in range(x.size(0)):
            cp_np = cp[i, 0].cpu().numpy().astype(np.uint8)
            dp_np = dp[i, 0].cpu().numpy().astype(np.uint8)
            cg_np = gt_c[i, 0].cpu().numpy().astype(np.uint8)
            dg_np = gt_d[i, 0].cpu().numpy().astype(np.uint8)
            vcdr_ae.append(abs(compute_vcdr(cp[i, 0], dp[i, 0]) - gt_cdr[i].item()))
            rc_p = extract_radial_profile(cp_np, N_THETA, IMAGE_SIZE)
            rd_p = extract_radial_profile(dp_np, N_THETA, IMAGE_SIZE)
            rc_g = extract_radial_profile(cg_np, N_THETA, IMAGE_SIZE)
            rd_g = extract_radial_profile(dg_np, N_THETA, IMAGE_SIZE)
            rim_p = rd_p - rc_p; rim_g = rd_g - rc_g
            rim_mae_arr.append(float(np.abs(rim_p - rim_g).mean()))
            if rim_g.std() > 1e-6 and rim_p.std() > 1e-6:
                c, _ = pearsonr(rim_p, rim_g)
                rim_corr_arr.append(float(c))
            else:
                rim_corr_arr.append(float("nan"))
    return np.array(vcdr_ae), np.array(rim_mae_arr), np.array(rim_corr_arr)


@torch.no_grad()
def collect_npsnet(model, loader):
    hypotheses = _make_hypotheses()
    vcdr_ae, rim_mae_arr, rim_corr_arr = [], [], []
    model.eval()
    for batch in loader:
        x      = batch["image"].to(DEVICE)
        gt_c   = batch["cup_mask"].to(DEVICE)
        gt_d   = batch["disc_mask"].to(DEVICE)
        gt_cdr = batch["cdr"]
        cup_prob, disc_prob, r_c_avg, r_d_avg = _polar_tta_forward(model, x, hypotheses)
        cp = (cup_prob  > 0.5).float()
        dp = (disc_prob > 0.5).float()
        for i in range(x.size(0)):
            cg_np = gt_c[i, 0].cpu().numpy().astype(np.uint8)
            dg_np = gt_d[i, 0].cpu().numpy().astype(np.uint8)
            vcdr_ae.append(abs(compute_vcdr(cp[i, 0], dp[i, 0]) - gt_cdr[i].item()))
            rc_g = extract_radial_profile(cg_np, N_THETA, IMAGE_SIZE)
            rd_g = extract_radial_profile(dg_np, N_THETA, IMAGE_SIZE)
            rim_p = r_d_avg[i].cpu().numpy() - r_c_avg[i].cpu().numpy()
            rim_g = rd_g - rc_g
            rim_mae_arr.append(float(np.abs(rim_p - rim_g).mean()))
            if rim_g.std() > 1e-6 and rim_p.std() > 1e-6:
                c, _ = pearsonr(rim_p, rim_g)
                rim_corr_arr.append(float(c))
            else:
                rim_corr_arr.append(float("nan"))
    return np.array(vcdr_ae), np.array(rim_mae_arr), np.array(rim_corr_arr)


def wilcox_pval(x_nps, x_base, alternative):
    diff = x_nps - x_base
    mask = ~np.isnan(diff)
    diff = diff[mask]
    if len(diff) < 2 or np.all(diff == 0):
        return 1.0
    try:
        _, p = wilcoxon(diff, alternative=alternative)
        return float(p)
    except Exception:
        return 1.0


def pval_star(p):
    if p < 0.001: return r"$^{***}$"
    if p < 0.01:  return r"$^{**}$"
    if p < 0.05:  return r"$^{*}$"
    return "ns"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papila-csv", required=True, help="CSV for PAPILA test set")
    ap.add_argument("--out", default="/tmp/wilcox_geom_papila.json")
    args = ap.parse_args()

    loader = get_external_dataloader(args.papila_csv, BATCH_SIZE, NUM_WORKERS)

    print("[info] Running NPS-Net (Polar-TTA) ...")
    nm = load_npsnet()
    nps_vcdr, nps_rim_mae, nps_rim_corr = collect_npsnet(nm, loader)
    del nm; torch.cuda.empty_cache()
    print(f"  vCDR MAE={np.nanmean(nps_vcdr):.4f}  "
          f"RimMAE={np.nanmean(nps_rim_mae):.4f}  "
          f"RimCorr={np.nanmean(nps_rim_corr):.4f}")

    results = {}
    for key, label in BASELINES:
        print(f"[info] Running {label} ...")
        try:
            m = load_baseline_model(key)
        except Exception as e:
            print(f"  skip ({e})")
            continue
        b_vcdr, b_rim_mae, b_rim_corr = collect_baseline(m, loader)
        del m; torch.cuda.empty_cache()
        p_vcdr     = wilcox_pval(nps_vcdr,     b_vcdr,     "less")
        p_rim_mae  = wilcox_pval(nps_rim_mae,  b_rim_mae,  "less")
        p_rim_corr = wilcox_pval(nps_rim_corr, b_rim_corr, "greater")
        results[key] = dict(
            label=label,
            delta_vcdr     = float(np.nanmean(nps_vcdr)     - np.nanmean(b_vcdr)),
            delta_rim_mae  = float(np.nanmean(nps_rim_mae)  - np.nanmean(b_rim_mae)),
            delta_rim_corr = float(np.nanmean(nps_rim_corr) - np.nanmean(b_rim_corr)),
            p_vcdr=p_vcdr, p_rim_mae=p_rim_mae, p_rim_corr=p_rim_corr,
        )
        print(f"  vCDR p={p_vcdr:.4e}  RimMAE p={p_rim_mae:.4e}  RimCorr p={p_rim_corr:.4e}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {args.out}")

    print("\n% ---- LaTeX table fragment ----")
    print(r"\begin{tabular}{l cc cc cc}")
    print(r"\toprule")
    print(r"& \multicolumn{2}{c}{\textbf{vCDR MAE}$\downarrow$}")
    print(r"& \multicolumn{2}{c}{\textbf{Rim MAE}$\downarrow$}")
    print(r"& \multicolumn{2}{c}{\textbf{Rim Corr}$\uparrow$} \\")
    print(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    print(r"& $\Delta$ & $p$ & $\Delta$ & $p$ & $\Delta$ & $p$ \\")
    print(r"\midrule")
    for key, label in BASELINES:
        if key not in results:
            continue
        r = results[key]
        sv = ("+" if r["delta_vcdr"]     >= 0 else "$-$") + f'{abs(r["delta_vcdr"]):.3f}'
        sr = ("+" if r["delta_rim_mae"]  >= 0 else "$-$") + f'{abs(r["delta_rim_mae"]):.3f}'
        sc = ("+" if r["delta_rim_corr"] >= 0 else "$-$") + f'{abs(r["delta_rim_corr"]):.3f}'
        print(f"{label:<12s} & {sv} & {pval_star(r['p_vcdr']):<14s} "
              f"& {sr} & {pval_star(r['p_rim_mae']):<14s} "
              f"& {sc} & {pval_star(r['p_rim_corr']):<14s} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
