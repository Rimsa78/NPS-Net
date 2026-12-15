#!/usr/bin/env python3
"""Revision evaluator (JBHI-03102-2026).

Per-image metrics for any baseline or NPS-Net (ablation B4) on any evaluation set,
with optional Polar-TTA, input perturbation (disc-center shift / zoom), gate
interventions and per-angle gate dumps.

Reuses the ORIGINAL Comparision modules unmodified (metrics, loaders, model
builders, TTA) so that numbers are comparable to the published tables. Runs with
cwd = phoenix/Comparision because those modules use relative checkpoint paths.

Outputs: <out>.csv (one row per image), <out>.json (aggregate in the original
print format + provenance), optional <out>_gamma.npz.
"""
import argparse, os, sys, json, math, hashlib, time, datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.amp import autocast
from scipy.stats import pearsonr

COMP = '/home/rojan/Desktop/phoenix/Comparision'
MAP = '/home/rojan/Desktop/phoenix/Map'
os.chdir(COMP)
sys.path.insert(0, COMP)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from config import DEVICE, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, N_THETA  # noqa: E402
from dataset import get_test_dataloader, BaselineDataset  # noqa: E402
from inference import (dice_score, iou_score, hausdorff_95, average_surface_distance,  # noqa: E402
                       compute_vcdr, compute_acdr, extract_radial_profile,
                       compute_4sector_rim, nesting_violation_check)
import inference_papila as IP  # noqa: E402  (load_npsnet, load_baseline_model, polar_tta_forward, make_hypotheses)
from rev_metrics import surface_metrics, extract_radial_profile, METRIC_VERSION
from rev_common import code_provenance

SETS = {
    'rim':     f'{MAP}/Corrected_testrim.csv',
    'drishti': f'{MAP}/Corrected_DristiTest.csv',
    'refuge':  f'{MAP}/Corrected_refuge.csv',
    'papila':  f'{MAP}/Corrected_papila.csv',
}


def _exists_filter(df):
    ok = (df['Raw'].apply(lambda x: os.path.isfile(str(x))) &
          df['Disk'].apply(lambda x: os.path.isfile(str(x))) &
          df['Cup'].apply(lambda x: os.path.isfile(str(x))))
    return df[ok].reset_index(drop=True)


def get_df(name):
    if name == 'internal':
        loader = get_test_dataloader(BATCH_SIZE, NUM_WORKERS)
        return loader.dataset.df.reset_index(drop=True)
    if name == 'combined':  # same order as inference_combined.py: REFUGE then DRISHTI
        parts = [_exists_filter(pd.read_csv(SETS['refuge'])), _exists_filter(pd.read_csv(SETS['drishti']))]
        return pd.concat(parts, ignore_index=True)
    return _exists_filter(pd.read_csv(SETS[name]))


def make_loader(df, batch_size):
    ds = BaselineDataset(df, is_train=False)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                       num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)


def perturb(x, dx, dy, zoom, mode):
    """Shift content by (dx, dy) px and zoom about the frame center.
    output(p) = input(c + (p - c - d) / zoom). Zero padding outside the frame."""
    if dx == 0 and dy == 0 and zoom == 1.0:
        return x
    B, C, H, W = x.shape
    dxn, dyn = 2.0 * dx / (W - 1), 2.0 * dy / (H - 1)
    theta = torch.tensor([[1.0 / zoom, 0.0, -dxn / zoom],
                          [0.0, 1.0 / zoom, -dyn / zoom]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).expand(B, -1, -1)
    grid = F.affine_grid(theta, (B, C, H, W), align_corners=True)
    return F.grid_sample(x, grid, mode=mode, padding_mode='zeros', align_corners=True)



def dense_gate(L_c_app):
    """Confidence from the DENSE path: 1 - normalised entropy of the boundary PMF implied
    by the monotone cup gate along rho (identical to ablation_gate/model_b4.py)."""
    Q = torch.sigmoid(L_c_app.float())
    p = (Q[:, :, :-1, :] - Q[:, :, 1:, :]).clamp(min=0) + 1e-8
    p = p / p.sum(dim=2, keepdim=True)
    H = -(p * p.log()).sum(dim=2) / math.log(p.size(2))
    return (1.0 - H).clamp(0.0, 1.0)


def load_variant(variant, checkpoint_path):
    """Load an ablation variant (b3 = dense path only, no shape prior) with the same
    explicit-file import mechanics as inference_papila.load_npsnet."""
    abl_dir = '/home/rojan/Desktop/phoenix/ThreeSixty/ablation'
    saved = {m: sys.modules.pop(m, None) for m in ['config', 'model_b2', 'model_b3', 'model_b4']}
    IP._import_from_file('config', os.path.join(abl_dir, 'config.py'))
    IP._import_from_file('model_b2', os.path.join(abl_dir, 'model_b2.py'))
    b3 = IP._import_from_file('model_b3', os.path.join(abl_dir, 'model_b3.py'))
    model = b3.AblationB3().to(DEVICE)
    for m, mod in saved.items():
        if mod is not None:
            sys.modules[m] = mod
    state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    sd = state.get('model_state_dict', state) if isinstance(state, dict) else state
    model.load_state_dict(sd)
    print(f"[{variant}] loaded {checkpoint_path} epoch={state.get('epoch') if isinstance(state, dict) else None}")
    return model


@torch.no_grad()
def generic_tta(model, mtype, images, hyps):
    """Model-agnostic input-space TTA with the SAME 27 (dx, dy, scale) hypotheses as
    Polar-TTA: shift/zoom the input, run the model, warp the probability maps back,
    average uniformly (no model-specific scoring). For NPS-Net the Cartesian outputs
    Y_c_cart / Y_d_cart are used, so the comparison with the baselines is like for like."""
    cup_acc = disc_acc = None
    for (dx, dy, s) in hyps:
        # Polar-TTA moves the polar origin by (+dx,+dy) and scales R by s; the equivalent
        # input-space operation moves the content by (-dx,-dy) and zooms by 1/s.
        xin = perturb(images, -dx / s, -dy / s, 1.0 / s, 'bilinear')
        with autocast('cuda'):
            out = model(xin)
        if mtype == 'npsnet':
            cup, disc = out['Y_c_cart'].float(), out['Y_d_cart'].float()
        else:
            cup, disc = torch.sigmoid(out[:, 0:1].float()), torch.sigmoid(out[:, 1:2].float())
        # inverse warp of the probability maps back to the original frame
        cup = perturb(cup, dx, dy, s, 'bilinear'); disc = perturb(disc, dx, dy, s, 'bilinear')
        cup_acc = cup if cup_acc is None else cup_acc + cup
        disc_acc = disc if disc_acc is None else disc_acc + disc
    return cup_acc / len(hyps), disc_acc / len(hyps)

def install_gate_hook(model, mode, lambda_override):
    fusion = model.fusion
    orig = fusion.forward

    def fwd(P_d, L_c_app, S_c, gamma_c):
        g = gamma_c
        if mode == 'one':
            g = torch.ones_like(gamma_c)
        elif mode == 'zero':
            g = torch.zeros_like(gamma_c)
        elif mode == 'inverse':
            g = 1.0 - gamma_c
        elif mode == 'dense':
            g = dense_gate(L_c_app).to(gamma_c.dtype)
        return orig(P_d, L_c_app, S_c, g)
    fusion.forward = fwd
    if lambda_override is not None:
        with torch.no_grad():
            fusion.lambda_c.fill_(float(lambda_override))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='npsnet or a baseline name')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--variant', default='b4', choices=['b4', 'b3'], help='ablation variant for --model npsnet')
    ap.add_argument('--dataset', required=True, choices=['internal', 'rim', 'drishti', 'refuge', 'papila', 'combined'])
    ap.add_argument('--out', required=True, help='output prefix (absolute)')
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--generic-tta', action='store_true', help='model-agnostic input-space TTA, same 27 hypotheses, uniform average')
    ap.add_argument('--offsets', default=','.join(str(o) for o in IP.DEFAULT_OFFSETS_PX))
    ap.add_argument('--scales', default=','.join(str(s) for s in IP.DEFAULT_SCALES))
    ap.add_argument('--top-k', type=int, default=IP.DEFAULT_TOP_K)
    ap.add_argument('--tta-weights', default=None, help='override Polar-TTA score weights mass,sharpness,compactness (default 0.4,0.4,0.2)')
    ap.add_argument('--shift', type=float, nargs=2, default=[0, 0], metavar=('DX', 'DY'))
    ap.add_argument('--zoom', type=float, default=1.0)
    ap.add_argument('--gamma-mode', default='model', choices=['model', 'one', 'zero', 'inverse', 'dense'])
    ap.add_argument('--lambda-override', type=float, default=None)
    ap.add_argument('--dump-gamma', action='store_true')
    ap.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    if os.path.exists(args.out + '.json'):
        raise FileExistsError(f'Refusing to overwrite completed run: {args.out}')

    t0 = time.time()
    # Reset mutable score globals between runs in the persistent replay process.
    IP.W_MASS, IP.W_SHARPNESS, IP.W_COMPACT = 0.4, 0.4, 0.2
    if args.tta_weights:
        IP.W_MASS, IP.W_SHARPNESS, IP.W_COMPACT = [float(x) for x in args.tta_weights.split(',')]
        print(f'[tta] score weights mass={IP.W_MASS} sharpness={IP.W_SHARPNESS} compact={IP.W_COMPACT}')
    if args.model == 'npsnet' and args.variant == 'b3':
        model = load_variant('b3', args.checkpoint)
        mtype = 'npsnet'
        ckpt = args.checkpoint
    elif args.model == 'npsnet':
        model = IP.load_npsnet(args.checkpoint)
        mtype = 'npsnet'
        ckpt = args.checkpoint or os.path.join('/home/rojan/Desktop/phoenix/ThreeSixty/ablation/checkpoints/b4/best_model.pth')
        if args.gamma_mode != 'model' or args.lambda_override is not None:
            install_gate_hook(model, args.gamma_mode, args.lambda_override)
    else:
        model = IP.load_baseline_model(args.model, args.checkpoint)
        mtype = 'baseline'
        ckpt = args.checkpoint or os.path.join(COMP, 'checkpoints', args.model, 'best_model.pth')
        if not os.path.isfile(ckpt):
            ckpt = os.path.join(COMP, 'checkpoints', args.model, 'final_model.pth')
    model.eval()

    df = get_df(args.dataset)
    if args.limit:
        df = df.iloc[:args.limit].reset_index(drop=True)
    loader = make_loader(df, args.batch_size)
    hyps = IP.make_hypotheses([float(x) for x in args.offsets.split(',')],
                              [float(x) for x in args.scales.split(',')]) if (args.tta or args.generic_tta) else None

    rows, gam_c, gam_d = [], [], []
    packed_cup, packed_disc = [], []
    idx = 0
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(DEVICE)
            cup_gt = batch['cup_mask'].to(DEVICE)
            disc_gt = batch['disc_mask'].to(DEVICE)
            gt_cdr = batch['cdr']
            if args.shift != [0, 0] or args.zoom != 1.0:
                dx, dy = args.shift
                images = perturb(images, dx, dy, args.zoom, 'bilinear')
                cup_gt = perturb(cup_gt, dx, dy, args.zoom, 'nearest')
                disc_gt = perturb(disc_gt, dx, dy, args.zoom, 'nearest')

            best_hyps = [None] * images.size(0)
            gc = gd = None
            if args.generic_tta:
                cp_, dp_ = generic_tta(model, mtype, images, hyps)
                cup_pred = (cp_ > 0.5).float(); disc_pred = (dp_ > 0.5).float()
            elif mtype == 'npsnet' and args.tta:
                tta = IP.polar_tta_forward(model, images, hyps, DEVICE, args.top_k)
                cup_pred = (tta['cup_prob'] > 0.5).float()
                disc_pred = (tta['disc_prob'] > 0.5).float()
                best_hyps = tta['best_hyps']
            elif mtype == 'npsnet':
                with autocast('cuda'):
                    out = model(images)
                cup_pred = (out['Y_c_cart'] > 0.5).float()
                disc_pred = (out['Y_d_cart'] > 0.5).float()
                if 'gamma_c' in out:
                    gc = out['gamma_c'].float().cpu().numpy()[:, 0, :]
                    gd = out['gamma_d'].float().cpu().numpy()[:, 0, :]
            else:
                with autocast('cuda'):
                    out = model(images)
                cup_pred = (torch.sigmoid(out[:, 0:1]) > 0.5).float()
                disc_pred = (torch.sigmoid(out[:, 1:2]) > 0.5).float()

            for i in range(images.size(0)):
                cp, dp, cg, dg = cup_pred[i, 0], disc_pred[i, 0], cup_gt[i, 0], disc_gt[i, 0]
                cp_np, dp_np = cp.cpu().numpy().astype(np.uint8), dp.cpu().numpy().astype(np.uint8)
                cg_np, dg_np = cg.cpu().numpy().astype(np.uint8), dg.cpu().numpy().astype(np.uint8)
                packed_cup.append(np.packbits(cp_np, axis=1)); packed_disc.append(np.packbits(dp_np, axis=1))
                chd, cassd = surface_metrics(cp_np, cg_np)
                dhd, dassd = surface_metrics(dp_np, dg_np)
                rc_p, rd_p = extract_radial_profile(cp_np, N_THETA, IMAGE_SIZE), extract_radial_profile(dp_np, N_THETA, IMAGE_SIZE)
                rc_g, rd_g = extract_radial_profile(cg_np, N_THETA, IMAGE_SIZE), extract_radial_profile(dg_np, N_THETA, IMAGE_SIZE)
                rim_p, rim_g = rd_p - rc_p, rd_g - rc_g
                corr = float('nan')
                if rim_g.std() > 1e-6 and rim_p.std() > 1e-6:
                    corr = float(pearsonr(rim_p, rim_g)[0])
                sec_p, sec_g = compute_4sector_rim(rc_p, rd_p, N_THETA), compute_4sector_rim(rc_g, rd_g, N_THETA)
                has_v, vf = nesting_violation_check(cp_np, dp_np)
                r = dict(
                    idx=idx, raw=str(df.iloc[idx]['Raw']),
                    cup_dice=dice_score(cp, cg).item(), disc_dice=dice_score(dp, dg).item(),
                    cup_iou=iou_score(cp, cg).item(), disc_iou=iou_score(dp, dg).item(),
                    cup_hd95=chd, disc_hd95=dhd,
                    cup_assd=cassd, disc_assd=dassd,
                    vcdr_pred=compute_vcdr(cp, dp), vcdr_gt_csv=float(gt_cdr[i].item()), vcdr_gt_mask=compute_vcdr(cg, dg),
                    acdr_pred=compute_acdr(cp, dp), acdr_gt=compute_acdr(cg, dg),
                    r_c_mae=float(np.abs(rc_p - rc_g).mean()), r_d_mae=float(np.abs(rd_p - rd_g).mean()),
                    rim_mae=float(np.abs(rim_p - rim_g).mean()), rim_corr=corr,
                    sector_mae=float(np.mean([abs(sec_p[s] - sec_g[s]) for s in sec_p])),
                    nesting_viol=int(bool(has_v)), viol_frac=float(vf),
                    cup_area_pred=int(cp_np.sum()), disc_area_pred=int(dp_np.sum()),
                    cup_area_gt=int(cg_np.sum()), disc_area_gt=int(dg_np.sum()),
                    gamma_c_mean=float(gc[i].mean()) if gc is not None else float('nan'),
                    gamma_d_mean=float(gd[i].mean()) if gd is not None else float('nan'),
                    best_hyp='' if best_hyps[i] is None else f'{best_hyps[i][0]:+.0f},{best_hyps[i][1]:+.0f},{best_hyps[i][2]:.2f}',
                )
                rows.append(r)
                if args.dump_gamma and gc is not None:
                    gam_c.append(gc[i]); gam_d.append(gd[i])
                idx += 1

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out + '.csv', index=False)
    np.savez_compressed(args.out + '_masks.npz', cup=np.stack(packed_cup), disc=np.stack(packed_disc), raw=out.raw.to_numpy(dtype=str), width=IMAGE_SIZE)

    def nanmean(s):
        v = s[~s.isna()]
        return float(v.mean()) if len(v) else float('nan')
    agg = dict(
        n=len(out),
        cup_dice=float(out.cup_dice.mean()), disc_dice=float(out.disc_dice.mean()),
        cup_dice_std=float(out.cup_dice.std(ddof=0)), disc_dice_std=float(out.disc_dice.std(ddof=0)),
        cup_iou=float(out.cup_iou.mean()), disc_iou=float(out.disc_iou.mean()),
        cup_hd95=nanmean(out.cup_hd95), disc_hd95=nanmean(out.disc_hd95),
        cup_assd=nanmean(out.cup_assd), disc_assd=nanmean(out.disc_assd),
        vcdr_mae=float((out.vcdr_pred - out.vcdr_gt_csv).abs().mean()),
        vcdr_mae_maskgt=float((out.vcdr_pred - out.vcdr_gt_mask).abs().mean()),
        acdr_mae=float((out.acdr_pred - out.acdr_gt).abs().mean()),
        r_c_mae=float(out.r_c_mae.mean()), r_d_mae=float(out.r_d_mae.mean()),
        rim_mae=float(out.rim_mae.mean()), sector_rim_mae=float(out.sector_mae.mean()),
        rim_corr=nanmean(out.rim_corr), rim_corr_n_defined=int(out.rim_corr.notna().sum()),
        nesting_viol_pct=100.0 * float(out.nesting_viol.mean()), viol_pixel_frac=float(out.viol_frac.mean()),
        gamma_c_mean=nanmean(out.gamma_c_mean), gamma_d_mean=nanmean(out.gamma_d_mean),
        cup_empty_pred_n=int((out.cup_area_pred == 0).sum()), disc_empty_pred_n=int((out.disc_area_pred == 0).sum()),
    )
    prov = dict(
        model=args.model, dataset=args.dataset, checkpoint=ckpt, checkpoint_sha256=sha256(ckpt) if os.path.isfile(ckpt) else None,
        tta=args.tta, generic_tta=args.generic_tta, tta_weights=args.tta_weights, offsets=args.offsets if (args.tta or args.generic_tta) else None, scales=args.scales if (args.tta or args.generic_tta) else None, top_k=args.top_k if args.tta else None,
        shift=args.shift, zoom=args.zoom, gamma_mode=args.gamma_mode, lambda_override=args.lambda_override,
        lambda_c_in_checkpoint=(float(model.fusion.lambda_c.item()) if hasattr(model, 'fusion') else None) if mtype == 'npsnet' and args.lambda_override is None else args.lambda_override, variant=args.variant if args.model == 'npsnet' else None,
        batch_size=args.batch_size, limit=args.limit, tag=args.tag, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), cudnn_deterministic=True, run_at=datetime.datetime.now().isoformat(timespec='seconds'),
        wall_s=round(time.time() - t0, 1), evaluator='corrections_2026-09-12/rev_eval.py',
        metric_version=METRIC_VERSION, saved_masks=args.out + '_masks.npz', **code_provenance(),
    )
    json.dump(dict(aggregate=agg, provenance=prov), open(args.out + '.json', 'w'), indent=2)
    if args.dump_gamma and gam_c:
        np.savez_compressed(args.out + '_gamma.npz', gamma_c=np.stack(gam_c), gamma_d=np.stack(gam_d), raw=out.raw.values)
    print(f"[{args.model} {args.dataset}{' +TTA' if args.tta else ''} shift={args.shift} zoom={args.zoom} gate={args.gamma_mode}] n={agg['n']}")
    print(f"  Cup Dice {agg['cup_dice']:.4f} ± {agg['cup_dice_std']:.4f} | Disc Dice {agg['disc_dice']:.4f} ± {agg['disc_dice_std']:.4f}")
    print(f"  Cup HD95 {agg['cup_hd95']:.2f} | Disc HD95 {agg['disc_hd95']:.2f} | vCDR MAE {agg['vcdr_mae']:.4f} | Rim MAE {agg['rim_mae']:.4f} | Rim corr {agg['rim_corr']:.4f} | viol {agg['nesting_viol_pct']:.1f}%")
    print(f"  wall {prov['wall_s']} s -> {args.out}.csv")


if __name__ == '__main__':
    main()
