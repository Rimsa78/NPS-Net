#!/usr/bin/env python3
"""E8 — MedSAM in its intended setting: official pretrained ViT-B weights
(wanglab/medsam-vit-base, the MedSAM release converted to the HF SAM format),
fine-tuned on the same internal training split as every other method.

Two arms:
  --arm decoder : image encoder and prompt encoder frozen (embeddings cached once),
                  mask decoder fine-tuned. Prompt = a box covering the whole crop
                  (no ground-truth box, so nothing oracle enters at test time).
  --arm full    : image encoder + mask decoder fine-tuned end to end (slower).
The decoder's three multimask channels are supervised as [disc, cup, unused].
Output masks (256x256 low-res) are upsampled to the 512 evaluation frame; metrics
and per-image CSV format are identical to rev_eval.py (same functions imported).
"""
import argparse, os, sys, json, time, math, datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from scipy.stats import pearsonr

COMP = '/home/rojan/Desktop/phoenix/Comparision'
os.chdir(COMP); sys.path.insert(0, COMP)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE, IMAGE_SIZE, N_THETA, SEED, VALID_RATIO, TEST_RATIO  # noqa: E402
from dataset import load_csv, BaselineDataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from inference import (dice_score, iou_score, hausdorff_95, average_surface_distance, compute_vcdr, compute_acdr,  # noqa: E402
                       extract_radial_profile, compute_4sector_rim, nesting_violation_check)
from rev_eval import get_df, make_loader, NUM_WORKERS  # noqa: E402
from transformers import SamModel, SamProcessor  # noqa: E402
from rev_common import HF_SNAPSHOT, code_provenance, sha256, write_json
from rev_metrics import surface_metrics, extract_radial_profile, METRIC_VERSION

HF = 'wanglab/medsam-vit-base'


def splits():
    df = load_csv()
    vt = VALID_RATIO + TEST_RATIO
    train_df, valtest = train_test_split(df, test_size=vt, stratify=df['Type'], random_state=SEED)
    val_df, test_df = train_test_split(valtest, test_size=TEST_RATIO / vt, stratify=valtest['Type'], random_state=SEED)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def to_pixel_values(images, processor):
    """Use the pinned official HF processor, including resize AND 1/255 rescaling.

    The shared loader supplies quantized BGR values divided by 255. Restore uint8
    RGB exactly, then let the processor own all normalization/preprocessing.
    """
    rgb = images[:, [2, 1, 0]].detach().cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
    return processor(images=list(rgb), return_tensors='pt').pixel_values.to(DEVICE)


def full_box(B, device):
    return torch.tensor([[[0.0, 0.0, 1023.0, 1023.0]]], device=device).expand(B, -1, -1)


@torch.no_grad()
def embed(model, loader, processor):
    embs, cups, discs, cdrs = [], [], [], []
    for b in loader:
        pv = to_pixel_values(b['image'].to(DEVICE), processor)
        with autocast('cuda'):
            e = model.get_image_embeddings(pv)
        embs.append(e.half().cpu()); cups.append(b['cup_mask']); discs.append(b['disc_mask']); cdrs.append(b['cdr'])
    return torch.cat(embs), torch.cat(cups), torch.cat(discs), torch.cat(cdrs)


def decode(model, image_embeddings):
    B = image_embeddings.size(0)
    out = model(image_embeddings=image_embeddings, input_boxes=full_box(B, image_embeddings.device), multimask_output=True)
    low = out.pred_masks[:, 0]  # (B, 3, 256, 256)
    return F.interpolate(low.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)


def seg_loss(logits, cup, disc):
    tgt = torch.cat([disc, cup], 1)
    bce = F.binary_cross_entropy_with_logits(logits[:, :2], tgt)
    p = torch.sigmoid(logits[:, :2]); inter = (p * tgt).sum((2, 3)); dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + tgt.sum((2, 3)) + 1)
    return bce + dice.mean()


def train(args, model, processor):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    train_df, val_df, _ = splits()
    # SEEDED PATCH (2026-09-14): the full arm iterates the training images directly, so the
    # training-order generator must be seeded for the run seed to have any effect. The decoder
    # arm already draws a seeded permutation over cached embeddings. Evaluation loaders unchanged.
    g_train = torch.Generator().manual_seed(args.seed)
    tl = torch.utils.data.DataLoader(BaselineDataset(train_df, is_train=False), batch_size=8, shuffle=True,
                                     generator=g_train, num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
    vl = make_loader(val_df, 8)
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.mask_decoder.parameters())
    for p in params:
        p.requires_grad_(True)
    if args.arm == 'full':
        for p in model.vision_encoder.parameters():
            p.requires_grad_(True)
        params += list(model.vision_encoder.parameters())
    opt = torch.optim.AdamW([p for p in params if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler('cuda')
    log = []; best = -1; os.makedirs(args.out_dir, exist_ok=True)
    if args.arm == 'decoder':
        t0 = time.time(); E, C, D, _ = embed(model, tl, processor); Ev, Cv, Dv, _ = embed(model, vl, processor)
        print(f'cached embeddings train {tuple(E.shape)} val {tuple(Ev.shape)} in {time.time()-t0:.0f}s')
        n = E.size(0); g = torch.Generator().manual_seed(args.seed)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * math.ceil(n / 8), pct_start=0.1)
        for ep in range(args.epochs):
            model.mask_decoder.train(); perm = torch.randperm(n, generator=g); tot = 0
            for i in range(0, n, 8):
                idx = perm[i:i + 8]
                e = E[idx].to(DEVICE).float(); cup = C[idx].to(DEVICE); disc = D[idx].to(DEVICE)
                with autocast('cuda'):
                    loss = seg_loss(decode(model, e), cup, disc)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * len(idx)
            model.eval(); vd = []
            with torch.no_grad():
                for i in range(0, Ev.size(0), 8):
                    e = Ev[i:i + 8].to(DEVICE).float(); lg = decode(model, e)
                    cp = (torch.sigmoid(lg[:, 1:2]) > 0.5).float(); vd += [dice_score(cp[j, 0], Cv[i + j, 0].to(DEVICE)).item() for j in range(e.size(0))]
            vcd = float(np.mean(vd)); log.append(dict(epoch=ep, train_loss=tot / n, val_cup_dice=vcd))
            if vcd > best:
                best = vcd; torch.save({'model_state_dict': model.mask_decoder.state_dict(), 'epoch': ep, 'val_cup_dice': vcd, 'arm': args.arm, 'seed': args.seed}, f'{args.out_dir}/best_model.pth')
            print(f'[E{ep+1:02d}/{args.epochs}] loss {tot/n:.4f} val cup Dice {vcd:.4f} (best {best:.4f})')
    else:
        steps = args.epochs * len(tl); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
        for ep in range(args.epochs):
            model.train(); tot = 0
            for b in tl:
                pv = to_pixel_values(b['image'].to(DEVICE), processor); cup = b['cup_mask'].to(DEVICE); disc = b['disc_mask'].to(DEVICE)
                with autocast('cuda'):
                    e = model.get_image_embeddings(pv); loss = seg_loss(decode(model, e), cup, disc)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * pv.size(0)
            model.eval(); vd = []
            with torch.no_grad():
                for b in vl:
                    pv = to_pixel_values(b['image'].to(DEVICE), processor)
                    with autocast('cuda'):
                        lg = decode(model, model.get_image_embeddings(pv))
                    cp = (torch.sigmoid(lg[:, 1:2]) > 0.5).float(); vd += [dice_score(cp[j, 0], b['cup_mask'][j, 0].to(DEVICE)).item() for j in range(pv.size(0))]
            vcd = float(np.mean(vd)); log.append(dict(epoch=ep, train_loss=tot / len(tl.dataset), val_cup_dice=vcd))
            if vcd > best:
                best = vcd; torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'val_cup_dice': vcd, 'arm': args.arm, 'seed': args.seed}, f'{args.out_dir}/best_model.pth')
            print(f'[E{ep+1:02d}/{args.epochs}] loss {tot/len(tl.dataset):.4f} val cup Dice {vcd:.4f} (best {best:.4f})')
    json.dump(dict(log=log, best_val_cup_dice=best, arm=args.arm, seed=args.seed, epochs=args.epochs, lr=args.lr, hf=HF), open(f'{args.out_dir}/train_log.json', 'w'), indent=2)


@torch.no_grad()
def evaluate(args, model, processor):
    ck = torch.load(f'{args.out_dir}/best_model.pth', map_location=DEVICE, weights_only=False)
    (model.mask_decoder if ck['arm'] == 'decoder' else model).load_state_dict(ck['model_state_dict']); model.eval()
    for ds in args.eval_sets.split(','):
        df = get_df(ds); loader = make_loader(df, 8); rows = []; idx = 0
        for b in loader:
            pv = to_pixel_values(b['image'].to(DEVICE), processor)
            with autocast('cuda'):
                lg = decode(model, model.get_image_embeddings(pv))
            disc_pred = (torch.sigmoid(lg[:, 0:1]) > 0.5).float(); cup_pred = (torch.sigmoid(lg[:, 1:2]) > 0.5).float()
            cup_gt, disc_gt = b['cup_mask'].to(DEVICE), b['disc_mask'].to(DEVICE)
            for i in range(pv.size(0)):
                cp, dp, cg, dg = cup_pred[i, 0], disc_pred[i, 0], cup_gt[i, 0], disc_gt[i, 0]
                cp_np, dp_np, cg_np, dg_np = [t.cpu().numpy().astype(np.uint8) for t in (cp, dp, cg, dg)]
                rc_p, rd_p, rc_g, rd_g = [extract_radial_profile(m, N_THETA, IMAGE_SIZE) for m in (cp_np, dp_np, cg_np, dg_np)]
                chd, cassd = surface_metrics(cp_np, cg_np)
                dhd, dassd = surface_metrics(dp_np, dg_np)
                rim_p, rim_g = rd_p - rc_p, rd_g - rc_g
                corr = float(pearsonr(rim_p, rim_g)[0]) if rim_g.std() > 1e-6 and rim_p.std() > 1e-6 else float('nan')
                sp, sg = compute_4sector_rim(rc_p, rd_p, N_THETA), compute_4sector_rim(rc_g, rd_g, N_THETA); hv, vf = nesting_violation_check(cp_np, dp_np)
                rows.append(dict(idx=idx, raw=str(df.iloc[idx]['Raw']), cup_dice=dice_score(cp, cg).item(), disc_dice=dice_score(dp, dg).item(),
                                 cup_iou=iou_score(cp, cg).item(), disc_iou=iou_score(dp, dg).item(), cup_hd95=chd, disc_hd95=dhd,
                                 cup_assd=cassd, disc_assd=dassd,
                                 vcdr_pred=compute_vcdr(cp, dp), vcdr_gt_csv=float(b['cdr'][i].item()), vcdr_gt_mask=compute_vcdr(cg, dg), acdr_pred=compute_acdr(cp, dp), acdr_gt=compute_acdr(cg, dg),
                                 r_c_mae=float(np.abs(rc_p - rc_g).mean()), r_d_mae=float(np.abs(rd_p - rd_g).mean()), rim_mae=float(np.abs(rim_p - rim_g).mean()), rim_corr=corr,
                                 sector_mae=float(np.mean([abs(sp[s] - sg[s]) for s in sp])), nesting_viol=int(bool(hv)), viol_frac=float(vf),
                                 cup_area_pred=int(cp_np.sum()), disc_area_pred=int(dp_np.sum()), cup_area_gt=int(cg_np.sum()), disc_area_gt=int(dg_np.sum()),
                                 gamma_c_mean=float('nan'), gamma_d_mean=float('nan'), best_hyp=''))
                idx += 1
        out = pd.DataFrame(rows); prefix = f'{args.out_dir}/medsam_pretrained_{ck["arm"]}_s{ck["seed"]}_{ds}'; out.to_csv(prefix + '.csv', index=False)
        nm = lambda s: float(s[~s.isna()].mean()) if s.notna().any() else float('nan')
        agg = dict(n=len(out), cup_dice=float(out.cup_dice.mean()), disc_dice=float(out.disc_dice.mean()), cup_dice_std=float(out.cup_dice.std(ddof=0)), disc_dice_std=float(out.disc_dice.std(ddof=0)),
                   cup_hd95=nm(out.cup_hd95), disc_hd95=nm(out.disc_hd95), vcdr_mae=float((out.vcdr_pred - out.vcdr_gt_csv).abs().mean()), rim_mae=float(out.rim_mae.mean()), rim_corr=nm(out.rim_corr),
                   nesting_viol_pct=100.0 * float(out.nesting_viol.mean()),
                   cup_empty_pred_n=int((out.cup_area_pred == 0).sum()), disc_empty_pred_n=int((out.disc_area_pred == 0).sum()),
                   rim_corr_n_defined=int(out.rim_corr.notna().sum()), cup_assd=nm(out.cup_assd), disc_assd=nm(out.disc_assd))
        json.dump(dict(aggregate=agg, provenance=dict(model='medsam_pretrained', hf=HF, arm=ck['arm'], seed=ck['seed'], epoch=ck['epoch'], val_cup_dice=ck['val_cup_dice'], dataset=ds,
                                                      prompt='full-image box (0,0,1023,1023)', run_at=datetime.datetime.now().isoformat(timespec='seconds'),
                                                      checkpoint_sha256=sha256(f'{args.out_dir}/best_model.pth'), hf_revision=HF_SNAPSHOT,
                                                      preprocessing='pinned SamProcessor on uint8 RGB; do_rescale=True', metric_version=METRIC_VERSION,
                                                      **code_provenance())), open(prefix + '.json', 'w'), indent=2)
        print(f"[medsam_pretrained/{ck['arm']} s{ck['seed']} {ds}] n={agg['n']} cup {agg['cup_dice']:.4f} disc {agg['disc_dice']:.4f} cHD {agg['cup_hd95']:.2f} dHD {agg['disc_hd95']:.2f} vCDR {agg['vcdr_mae']:.4f} rim {agg['rim_mae']:.4f} corr {agg['rim_corr']:.4f} viol {agg['nesting_viol_pct']:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'eval', 'both'], default='both')
    ap.add_argument('--arm', choices=['decoder', 'full'], default='decoder')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--eval-sets', default='internal,rim,drishti,refuge,papila')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode in ('train', 'both') and os.path.exists(f'{args.out_dir}/best_model.pth'):
        raise FileExistsError('Refusing to overwrite an existing training arm; use --mode eval or a fresh output directory')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = SamModel.from_pretrained(HF, revision=HF_SNAPSHOT, local_files_only=True).to(DEVICE)
    processor = SamProcessor.from_pretrained(HF, revision=HF_SNAPSHOT, local_files_only=True)
    write_json(f'{args.out_dir}/correction_config.json', dict(hf=HF, hf_revision=HF_SNAPSHOT,
               args=vars(args), preprocessing=processor.image_processor.to_dict(), metric_version=METRIC_VERSION,
               training_note='Same fixed split and no augmentation as legacy E8; disc/cup use multimask channels 0/1; whole-crop prompt',
               **code_provenance()))
    if args.mode in ('train', 'both'):
        train(args, model, processor)
    if args.mode in ('eval', 'both'):
        evaluate(args, model, processor)


if __name__ == '__main__':
    main()
