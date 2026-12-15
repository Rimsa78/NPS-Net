#!/usr/bin/env python3
"""Like-for-like test-time augmentation for NPS-Net and baselines (R2 follow-up, run on spark).

Runs the pinned common evaluator (rev_eval.py, unchanged) with its input-space TTA (--generic-tta), so every model
sees the same 27 (dx, dy, scale) hypotheses, the same input warps and the same inverse warps. Its built-in mode
averages all hypotheses uniformly. This wrapper adds one model-agnostic SELECTION mode, so that the effect of
choosing hypotheses can be compared fairly across models:

  score(h, image) = mean over the model's own output frame of the disc-map certainty 1 - H(p)/ln 2
                    (binary entropy H; computed BEFORE the inverse warp, so zero padding introduced by the
                    warp cannot inflate it), i.e. how decisive the model is about the disc for that hypothesis.
  aggregation     = per image, the top-3 hypotheses by score, averaged with softmax-normalized scores
                    (the same top-3 softmax blending as Polar-TTA).

It needs no ground truth and nothing model specific: NPS-Net is scored on its Cartesian disc map exactly like the
baselines. (Native Polar-TTA instead scores NPS-Net's polar occupancy, disc-prior sharpness and support.)
The top-ranked hypothesis per image is written to <out>_selection.json.

Usage: python fair_tta.py MODE rev_eval-arguments...   with MODE in {uniform, select}
Example: python fair_tta.py select --model nnunet --dataset papila --generic-tta --out /path/nnunet_papila_select
"""
import json, math, sys
from collections import Counter

MODE = sys.argv.pop(1)
assert MODE in ('uniform', 'select'), MODE
import rev_eval as RE  # noqa: E402  (pinned evaluator; its main() is guarded by __name__)
import torch  # noqa: E402
from torch.amp import autocast  # noqa: E402

TOP_K = 3
SELECTED = []        # top-ranked hypothesis per image, in evaluation order


def _disc_certainty(disc_prob):
    p = disc_prob.clamp(1e-6, 1 - 1e-6)
    h = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / math.log(2.0)
    return (1.0 - h).flatten(1).mean(1)          # (B,)


def generic_tta_select(model, mtype, images, hyps):
    cups, discs, scores = [], [], []
    for (dx, dy, s) in hyps:
        xin = RE.perturb(images, -dx / s, -dy / s, 1.0 / s, 'bilinear')
        with autocast('cuda'):
            out = model(xin)
        if mtype == 'npsnet':
            cup, disc = out['Y_c_cart'].float(), out['Y_d_cart'].float()
        else:
            cup, disc = torch.sigmoid(out[:, 0:1].float()), torch.sigmoid(out[:, 1:2].float())
        scores.append(_disc_certainty(disc))                       # score in the model's own frame
        cups.append(RE.perturb(cup, dx, dy, s, 'bilinear'))        # back to the original frame
        discs.append(RE.perturb(disc, dx, dy, s, 'bilinear'))
    S = torch.stack(scores)                                        # (H, B)
    C, D = torch.stack(cups), torch.stack(discs)                   # (H, B, 1, h, w)
    top = S.topk(min(TOP_K, S.size(0)), dim=0)
    w = torch.softmax(top.values, dim=0)                           # (k, B)
    idx = top.indices
    b = torch.arange(S.size(1), device=S.device)
    cup = sum(w[j].view(-1, 1, 1, 1) * C[idx[j], b] for j in range(idx.size(0)))
    disc = sum(w[j].view(-1, 1, 1, 1) * D[idx[j], b] for j in range(idx.size(0)))
    SELECTED.extend(tuple(hyps[i]) for i in idx[0].tolist())
    return cup, disc


if MODE == 'select':
    RE.generic_tta = generic_tta_select
RE.main()
if MODE == 'select':
    out = sys.argv[sys.argv.index('--out') + 1]
    scale = Counter(h[2] for h in SELECTED)
    n = len(SELECTED)
    json.dump(dict(n=n, scale_share={str(k): v / n for k, v in sorted(scale.items())},
                   zero_offset_share=sum(1 for h in SELECTED if h[0] == 0 and h[1] == 0) / n,
                   top_hypotheses=Counter(map(str, SELECTED)).most_common(5),
                   score='mean disc certainty 1-H(p)/ln2 in the model frame', top_k=TOP_K),
              open(out + '_selection.json', 'w'), indent=1)
