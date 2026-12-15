# medsam.py
"""
MedSAM-style baseline — SAM-style ViT image encoder + lightweight mask
decoder, trained from scratch on this dataset for fair head-to-head
comparison with the other baselines.

Architecture mirrors the SAM / MedSAM design pattern:
    1. ViT-style image encoder: 16x16 patch embed + transformer blocks
       with 2D positional encoding (we use a learned posemb).
    2. Neck: 1x1 conv -> 3x3 conv to produce dense image embeddings at
       stride 16 (consistent with SAM).
    3. Mask decoder: a small set of learnable mask tokens (1 per class)
       cross-attended with image tokens, then a 4x upsampling MLP+conv
       trunk produces per-class masks at 1/4 resolution; the masks are
       upsampled bilinearly to the input resolution.
    4. Output: (B, 2, H, W) seg logits — channel 0 = cup, 1 = disc.

Notes:
    - We train from scratch (no SAM pretrained weights) to keep the
      comparison fair against the other baselines, all of which are
      trained from scratch on the same data/protocol.
    - We use a "MedSAM-style" small ViT (depth 6, dim 256) so the model
      fits in the same training budget as the other baselines.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# ViT image encoder
# ==============================================================================

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.mlp(self.norm2(x))


class SAMImageEncoder(nn.Module):
    def __init__(self, in_channels=3, img_size=512, patch_size=16,
                 dim=256, depth=6, heads=8):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size

        self.patch_embed = nn.Conv2d(in_channels, dim, patch_size,
                                     stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(dim, heads=heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # SAM-style neck: 1x1 conv -> 3x3 conv -> embedding dim
        self.neck = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GroupNorm(32, dim),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
        )
        self.dim = dim

    def forward(self, x):
        B, _, H, W = x.shape
        z = self.patch_embed(x)                       # (B, dim, gh, gw)
        gh, gw = z.shape[2], z.shape[3]
        z = z.flatten(2).transpose(1, 2)              # (B, N, dim)
        z = z + self.pos_embed[:, : z.shape[1]]
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        z = z.transpose(1, 2).reshape(B, -1, gh, gw)  # (B, dim, gh, gw)
        return self.neck(z)                           # (B, dim, gh, gw)


# ==============================================================================
# Lightweight mask decoder (token-cross-attended + upsample)
# ==============================================================================

class MaskDecoder(nn.Module):
    def __init__(self, embed_dim=256, num_classes=2, num_layers=2):
        super().__init__()
        self.num_classes = num_classes
        # Learnable mask tokens — one per output class
        self.mask_tokens = nn.Parameter(torch.zeros(num_classes, embed_dim))
        nn.init.trunc_normal_(self.mask_tokens, std=0.02)

        # Token <-> image cross-attention layers
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])

        # Hypernetwork MLP: produces per-class 1x1 conv weights to apply
        # over the upsampled image embedding.
        self.hyper = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Image embedding upsampler: 4x upsample (16-stride -> 4-stride)
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, 2, stride=2),
            nn.GroupNorm(8, embed_dim // 2), nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, 2, stride=2),
            nn.GroupNorm(8, embed_dim // 4), nn.GELU(),
        )
        # Channel projection so hyper-weights can broadcast
        self.embed_proj = nn.Conv2d(embed_dim // 4, embed_dim, 1)

    def forward(self, image_embed):
        """
        image_embed: (B, D, gh, gw)  stride-16 image embedding from encoder
        returns: per-class mask logits at 1/4 resolution (B, K, 4*gh, 4*gw)
        """
        B, D, gh, gw = image_embed.shape
        img_tokens = image_embed.flatten(2).transpose(1, 2)   # (B, gh*gw, D)
        tokens = self.mask_tokens.unsqueeze(0).expand(B, -1, -1)  # (B, K, D)

        # Cross-attention: tokens query image tokens
        for attn, norm in zip(self.layers, self.norms):
            t = norm(tokens)
            updated, _ = attn(t, img_tokens, img_tokens, need_weights=False)
            tokens = tokens + updated

        # Per-class hypernetwork weights (B, K, D)
        hw = self.hyper(tokens)

        # Upsample image embedding 4x and project channels
        feat = self.upsample(image_embed)                     # (B, D/4, 4gh, 4gw)
        feat = self.embed_proj(feat)                          # (B, D, 4gh, 4gw)

        # Apply per-class linear classifier (dot product over channel dim)
        # mask_logits[b,k] = sum_c hw[b,k,c] * feat[b,c]
        masks = torch.einsum('bkc,bchw->bkhw', hw, feat)      # (B, K, 4gh, 4gw)
        return masks


# ==============================================================================
# Full MedSAM
# ==============================================================================

class MedSAM(nn.Module):
    def __init__(self, in_channels=3, out_channels=2,
                 img_size=512, patch_size=16, embed_dim=256,
                 enc_depth=6, enc_heads=8, dec_layers=2):
        super().__init__()
        self.encoder = SAMImageEncoder(
            in_channels=in_channels, img_size=img_size,
            patch_size=patch_size, dim=embed_dim,
            depth=enc_depth, heads=enc_heads)
        self.decoder = MaskDecoder(
            embed_dim=embed_dim, num_classes=out_channels,
            num_layers=dec_layers)
        self.img_size = img_size

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        emb = self.encoder(x)                # (B, D, H/16, W/16)
        masks = self.decoder(emb)            # (B, K, H/4, W/4)
        # Upsample to input resolution
        return F.interpolate(masks, size=(H, W), mode='bilinear',
                             align_corners=True)


if __name__ == "__main__":
    model = MedSAM()
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"MedSAM | {x.shape} -> {out.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
