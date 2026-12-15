# Common evaluator (surface_v2)

Every value in Tables III–VII of the paper and in the Supplementary Material was computed with this evaluator.
Its metric version, set in `rev_metrics.py`, is

```
surface_v2_max_directed_q95_4connected_empty_diagonal
```

HD95 is the maximum of the two directed 95th-percentile distances between 4-connected mask boundaries; an
empty prediction receives the frame diagonal (and a zero vCDR). Rim correlations that are undefined are
excluded under the complete-pairs rule.

| File | Purpose | SHA-256 (first 12) |
| --- | --- | --- |
| `rev_metrics.py` | Dice, HD95, vCDR and the radial rim profile | `8d650cad747b` |
| `rev_eval.py` | Loads a checkpoint, runs plain or Polar-TTA inference and writes per-image metrics | `2247f09817fc` |
| `rev_common.py` | Provenance helpers (file digests, git commit) | `43a1ed70bf1d` |
| `fair_tta.py` | Like-for-like test-time transformations for NPS-Net and baselines (Supplementary Table S3) | `b51ae68f374d` |
| `rev_medsam_pretrained.py`, `rev_medsam_pretrained_seeded.py` | Fine-tuning and evaluation of the pretrained MedSAM arms (decoder-only and full) | `dc8112714b00`, `04027ce4b0d8` |

The files are published unchanged, so their digests match `../../reproducibility/reproducibility_manifest.csv`,
which records for every reported entry the checkpoint digest and the digests of `rev_eval.py` and
`rev_metrics.py` used. The six entries of the seed-42 decoder-only pretrained MedSAM run were evaluated with an
earlier revision of `rev_eval.py` (`494d695e3417…`) that was not preserved; all other entries use the files here.

The scripts were run inside the original project layout. Before running them, set the constants near the top
(`COMP` and `MAP` in `rev_eval.py`, `COMP` in the MedSAM scripts) to a folder holding the corresponding modules
of this repository (`config.py`, `datasets/dataset.py`, `evaluation/inference.py`,
`evaluation/inference_papila.py`) and to your data lists. The pretrained MedSAM arms start from the public
MedSAM ViT-B weights (`wanglab/medsam-vit-base`).
