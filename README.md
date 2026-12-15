# NPS-Net: Nested Radially Monotone Polar Occupancy Estimation for Optic Disc and Cup Segmentation

**Authors:** Rimsa Goperma, Rojan Basnet, and Liang Zhao  
**Affiliation:** Graduate School of Advanced Integrated Studies in Human Survivability (GSAIS), Kyoto University

NPS-Net represents the optic disc and cup as coupled occupancy fields in polar coordinates around the crop
center. Cumulative-decrement heads make both occupancies non-increasing along every ray, and a multiplicative
cup gate keeps the cup inside the disc, so radial ordering and cup-in-disc containment hold by construction.
An optional confidence-driven polar test-time augmentation (Polar-TTA) adjusts the sampling center and crop
scale at inference. NPS-Net is a crop-conditioned segmentation module: it expects a region-of-interest crop
centered on the optic nerve head.

On crops centered on and scaled to expert disc bounding boxes, plain NPS-Net reaches a five-run mean cup Dice of
0.775 on RIM-ONE (nnU-Net, 0.763) and a rim correlation of 0.506 (0.531 with Polar-TTA; scratch ViT, 0.416).
On PAPILA, Polar-TTA raises rim correlation from 0.248 to 0.503 (scratch ViT, 0.356) at about 29× the plain
inference time.

![NPS-Net pipeline](Utils/NSPNet.png)

---

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=2.0`, `torchvision`, `numpy`, `pandas`, `opencv-python`, `scipy`, `scikit-learn`.

---

## Model weights

The NPS-Net checkpoint is attached to release
[v1.0](https://github.com/Rimsa78/NPS-Net/releases/tag/v1.0):

| File | Model | Place at | SHA-256 |
| --- | --- | --- | --- |
| `nps_net.pth` | NPS-Net (full model, B4) | `checkpoints/nps_net/best_model.pth` | `91598eed10b9…` |

```bash
mkdir -p checkpoints/nps_net
curl -L -o checkpoints/nps_net/best_model.pth \
  https://github.com/Rimsa78/NPS-Net/releases/download/v1.0/nps_net.pth
sha256sum checkpoints/nps_net/best_model.pth   # compare with reproducibility/checkpoints_SHA256SUMS.txt
```

The checkpoints of all other evaluated models are identified by their SHA-256 digests in
`reproducibility/reproducibility_manifest.csv`.

---

## Data

All datasets are public and must be obtained from their providers: RIGA (BinRushed and Messidor), ORIGA and
NETRA ([Figshare](https://doi.org/10.6084/m9.figshare.22817144.v1)) for training, validation and the internal
test set; DRISHTI-GS and REFUGE for the cross-domain benchmark; RIM-ONE r3 and PAPILA for zero-shot evaluation.

Prepare a CSV with columns `image_path`, `cup_mask_path`, `disc_mask_path`, `cdr` and point the training
scripts to it:

```bash
export NPS_NET_DATA_CSV=/path/to/your/train.csv
```

The RIM-ONE r3 image lists used in the paper are in `reproducibility/rimone_r3/`.

---

## Training

### NPS-Net (B4, full model, staged training)

```bash
python training/train_ablation.py --variant b4
```

Staged schedule (handled internally):
- **Stage A** (epochs 1–20): polar encoder + monotone heads
- **Stage B** (epochs 21–30): + shape prior branch
- **Stage C** (epochs 31–80): + consistency loss, full optimization

### Ablation variants

```bash
python training/train_ablation.py --variant b2   # monotone heads only
python training/train_ablation.py --variant b3   # + nesting
python training/train_ablation.py --variant b4   # + shape prior (full)
```

### Baselines

```bash
python training/train.py --model polar_unet
python training/train.py --model transunet
python training/train.py --model dofe
python training/train.py --model mbg_net
python training/train.py --model trila
python training/train.py --model faunet
python training/train.py --model posal
python training/train.py --model cenet
python training/train.py --model medsam     # MedSAM-style ViT trained from scratch ("Scratch ViT")
python training/train.py --model nnunet
```

The pretrained MedSAM arms (decoder-only and full fine-tuning) are trained and evaluated by
`evaluator/surface_v2/rev_medsam_pretrained_seeded.py`.

---

## Evaluation

```bash
python evaluation/inference.py --model npsnet --csv data/rim_one_test.csv
python evaluation/inference.py --model nnunet --csv data/rim_one_test.csv
```

All reported values use the common evaluator in `evaluator/surface_v2/` (metric version
`surface_v2_max_directed_q95_4connected_empty_diagonal`); see its README for the files, their SHA-256 digests
and how to point them at this repository. Polar-TTA evaluates 27 hypotheses, center offsets
{0, +8, +16} px per axis and scale factors {0.85, 1.0, 1.15}, and blends the top three by disc confidence.

---

## Reproducibility material

| Path | Content |
| --- | --- |
| `reproducibility/reproducibility_manifest.csv` | 130 result files (main tables and five-run results) with checkpoint SHA-256, evaluator and metric version, git commit and evaluator digests; 69 checkpoints |
| `reproducibility/Extended_Tables.pdf` | Extended Tables E1–E8 (complete versions of Supplementary Tables S1–S6, with timing details) and Fig. E1 |
| `reproducibility/like_for_like_tta_summary.txt` | Like-for-like test-time transformations for NPS-Net, nnU-Net, the scratch ViT and TransUNet |
| `reproducibility/rimone_r3/` | RIM-ONE r3 image lists: `rimone_r3_test64.txt` (28 normal, 18 glaucoma, 18 suspect), `rimone_r3_remaining95.txt` and `rimone_r3_all159.txt` |
| `reproducibility/checkpoints_SHA256SUMS.txt` | SHA-256 of the released checkpoint |

---

## Key design concepts

| Concept | Description |
|---------|-------------|
| **Polar occupancy** | Disc and cup occupancies along each ray, built by cumulative decrements, so each is non-increasing in radius (star-convex masks) |
| **Nesting** | The cup occupancy is the disc occupancy times a cup gate in (0, 1), so the cup lies inside the disc |
| **Shape prior** | Learned radius distributions fused into the cup gate with confidence Γ_c and a learnable weight λ_c⁺ = max(λ_c, 0) |
| **Polar-TTA** | Optional: 27 center/scale hypotheses, top-3 blending, about 29× the plain cost |

---

## Repository layout

```
NPS-Net/
  models/
    nps_net/          # model_b2.py, model_b3.py, model_b4.py (AblationB4 = full NPS-Net)
    baselines/        # baseline models and their loss functions
  training/           # train.py (baselines), train_ablation.py (NPS-Net), config.py
  datasets/           # data loading
  evaluation/         # inference, Polar-TTA, vCDR and rim profile extraction
  evaluator/surface_v2/   # common evaluator used for all reported values
  reproducibility/    # manifest, extended tables, RIM-ONE lists, checkpoint digests
  analysis/           # additional analysis and plotting scripts
  Utils/              # cropping, data preparation, timing and visualization utilities
  checkpoints/        # not tracked; place downloaded weights here
```

---

## Citation

```bibtex
@article{goperma2026npsnet,
  title  = {Nested Radially Monotone Polar Occupancy Estimation for Optic Disc and Cup Segmentation},
  author = {Goperma, Rimsa and Basnet, Rojan and Zhao, Liang},
  note   = {Manuscript under review},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`).
