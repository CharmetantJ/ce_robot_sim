"""CE-LNet: transformer that maps compound-eye images + features (s, s*) to interaction matrices.

Pipeline
--------
1. EyeEncoder       shared CNN, 96x96 circular eye image -> 1 token (+ a small feature map)
2. Transformer      `depth` blocks of Local Selective Self-Attention (k nearest eyes by direction,
                    optional Eye Selection = sparse top-n_e attention), as in Oh et al. 2023
3. FeatureHead      one query per tracked feature (built from s, s*, its eye, a local image patch)
                    cross-attends to the tokens of the k eyes around the feature's eye
                    -> L_i in R^{d x 6}  (free-form, NOT the analytical formula)
If cfg.predict_desired, the same backbone (shared weights) is run on the goal images and the same
head outputs L*_i, the matrix at the desired pose.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .geometry import EyeLayout, circular_mask


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


# ----------------------------------------------------------------------------
# geometry buffers shared by all attention modules
# ----------------------------------------------------------------------------
class EyeGeometry(nn.Module):
    def __init__(self, layout: EyeLayout, k: int):
        super().__init__()
        d = F.normalize(torch.as_tensor(layout.directions, dtype=torch.float32), dim=-1)
        p = torch.as_tensor(layout.positions, dtype=torch.float32)
        p = p / p.abs().max().clamp(min=1e-6)            # normalised lens positions (zeros if unknown)
        n = d.shape[0]
        self.k = min(k, n)
        self.num_eyes = n
        # k eyes with the largest cosine similarity to each eye's direction vector (the eye itself first)
        nbr = (d @ d.t()).topk(self.k, dim=-1).indices   # (N,k)
        if getattr(layout, "rotations", None) is not None:
            R = torch.as_tensor(layout.rotations, dtype=torch.float32)               # (N,3,3) lens -> CE
            jac = torch.zeros(n, 6, 6)
            jac[:, :3, :3] = R.transpose(1, 2)                                      # J_i = blkdiag(R_i^T, R_i^T)
            jac[:, 3:, 3:] = R.transpose(1, 2)
        else:
            jac = torch.eye(6).repeat(n, 1, 1)
        self.register_buffer("directions", d)
        self.register_buffer("pos_feat", torch.cat([d, p], dim=-1))  # (N,6)
        self.register_buffer("neighbors", nbr)
        self.register_buffer("jac", jac)


# ----------------------------------------------------------------------------
# per-eye CNN
# ----------------------------------------------------------------------------
class EyeEncoder(nn.Module):
    """Shared by all eyes (weights shared, one forward over B*N eye images)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.eye_res % 8 == 0, "eye_res must be divisible by 8"
        c = cfg.patch_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), _gn(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), _gn(64), nn.GELU(),
            nn.Conv2d(64, c, 3, 2, 1, bias=False), _gn(c), nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, bias=False), _gn(c), nn.GELU(),
        )
        self.register_buffer("mask", circular_mask(cfg.eye_res, cfg.roi_radius_frac), persistent=False)
        self.proj = nn.Linear(2 * c, cfg.embed_dim)

    def forward(self, x: torch.Tensor):
        x = (x - 0.5) * self.mask                                   # zero outside the circular ROI
        f = self.cnn(x)                                              # (BN, C, h, w)
        m = F.adaptive_avg_pool2d(self.mask, f.shape[-2:])           # fraction of ROI inside each cell
        avg = (f * m).sum((-2, -1)) / m.sum().clamp(min=1e-6)
        mx = f.masked_fill(m < 0.25, -1e4).amax((-2, -1))
        return self.proj(torch.cat([avg, mx], dim=-1)), f


# ----------------------------------------------------------------------------
# Local selective self-attention (+ eye selection)
# ----------------------------------------------------------------------------
class LocalSelectiveAttention(nn.Module):
    def __init__(self, dim: int, heads: int, geo: EyeGeometry, n_select: int, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh, self.geo = heads, dim // heads, geo
        self.n_select = n_select if 0 < n_select < geo.k else 0
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        # learned bias from the relative viewing direction of the neighbour (replaces 2D positional bias)
        self.rel_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, heads))
        if self.n_select:
            # attention coefficients c in [0,1] (input independent). Initialised so that the n_e
            # nearest eyes are selected at the start; selection then evolves during training.
            init = -torch.linspace(0, 1, geo.k).view(1, 1, -1).repeat(geo.num_eyes, heads, 1)
            init = init + 0.05 * torch.randn_like(init)
            self.coeff = nn.Parameter(init)
        else:
            self.register_parameter("coeff", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        nbr = self.geo.neighbors                                    # (N,k)
        qkv = self.qkv(x).view(B, N, 3, self.h, self.dh)
        q, key, val = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]      # (B,N,h,dh)
        kn, vn = key[:, nbr], val[:, nbr]                           # (B,N,k,h,dh)
        dirs = self.geo.directions
        bias = self.rel_mlp(dirs[nbr] - dirs[:, None, :]).permute(0, 2, 1)   # (N,h,k)
        s = torch.einsum("bnhd,bnkhd->bnhk", q, kn) / math.sqrt(self.dh) + bias.to(q.dtype)[None]
        if self.n_select:
            c = torch.sigmoid(self.coeff)                           # (N,h,k)
            idx = c.topk(self.n_select, dim=-1).indices
            mask = torch.zeros_like(c).scatter_(-1, idx, 1.0)
            s = s.masked_fill(mask[None] == 0, float("-inf"))
            a = s.softmax(-1) * c[None].to(s.dtype)
            a = a / (a.sum(-1, keepdim=True) + 1e-6)                # Norm(softmax * c) over selected eyes
        else:
            a = s.softmax(-1)
        o = torch.einsum("bnhk,bnkhd->bnhd", a.to(vn.dtype), vn).reshape(B, N, D)
        return self.drop(self.proj(o))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, geo: EyeGeometry):
        super().__init__()
        D = cfg.embed_dim
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = LocalSelectiveAttention(D, cfg.heads, geo, cfg.n_select, cfg.dropout)
        hid = int(D * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(D, hid), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(hid, D), nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


# ----------------------------------------------------------------------------
# per-feature head
# ----------------------------------------------------------------------------
class CrossLayer(nn.Module):
    """One query token per feature attends to the k neighbour-eye tokens of its eye."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D = cfg.embed_dim
        self.h, self.dh = cfg.heads, D // cfg.heads
        self.nq, self.nk, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.wq, self.wk, self.wv, self.proj = (nn.Linear(D, D) for _ in range(4))
        hid = int(D * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(D, hid), nn.GELU(), nn.Linear(hid, D))

    def forward(self, q, nbr, bias):
        # q (B,M,D)  nbr (B,M,k,D)  bias (B,M,h,k)
        B, M, k, D = nbr.shape
        qh = self.wq(self.nq(q)).view(B, M, self.h, self.dh)
        kn = self.nk(nbr)
        kh = self.wk(kn).view(B, M, k, self.h, self.dh)
        vh = self.wv(kn).view(B, M, k, self.h, self.dh)
        s = torch.einsum("bmhd,bmkhd->bmhk", qh, kh) / math.sqrt(self.dh) + bias.to(qh.dtype)
        a = s.softmax(-1).to(vh.dtype)
        o = torch.einsum("bmhk,bmkhd->bmhd", a, vh).reshape(B, M, D)
        q = q + self.proj(o)
        return q + self.mlp(self.n2(q))


class FeatureHead(nn.Module):
    def __init__(self, cfg: ModelConfig, geo: EyeGeometry):
        super().__init__()
        D, d = cfg.embed_dim, cfg.feat_dim
        self.geo, self.d = geo, d
        # query input: s, s*, s - s*, direction of the feature's eye, local CNN patch at the feature
        self.q_mlp = nn.Sequential(nn.Linear(3 * d + 3 + cfg.patch_dim, D), nn.GELU(), nn.Linear(D, D))
        self.mode_emb = nn.Embedding(2, D)                          # 0: L at current pose, 1: L* at goal
        self.rel_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, cfg.heads))
        self.layers = nn.ModuleList([CrossLayer(cfg) for _ in range(cfg.head_depth)])
        self.out_norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, d * 6)

    def forward(self, tok, fmap, s_own, s_other, eye_idx, uv, mode: int):
        # tok (B,N,D)  fmap (B,N,C,h,w)  s_* (B,M,d)  eye_idx (B,M) long  uv (B,M,2) in [-1,1]
        B, M = eye_idx.shape
        eye_idx = eye_idx.clamp(min=0)
        b = torch.arange(B, device=tok.device)[:, None]
        own = tok[b, eye_idx]                                       # (B,M,D)
        nbr_i = self.geo.neighbors[eye_idx]                         # (B,M,k)
        nbr_tok = tok[b[..., None], nbr_i]                          # (B,M,k,D)
        dir_own = self.geo.directions[eye_idx]                      # (B,M,3)
        rel = self.geo.directions[nbr_i] - dir_own[:, :, None, :]   # (B,M,k,3)
        bias = self.rel_mlp(rel).permute(0, 1, 3, 2)                # (B,M,h,k)

        fm = fmap[b, eye_idx]                                       # (B,M,C,h,w)
        C, h, w = fm.shape[-3:]
        grid = uv.reshape(B * M, 1, 1, 2).to(fm.dtype)
        patch = F.grid_sample(fm.reshape(B * M, C, h, w), grid, mode="bilinear",
                              padding_mode="border", align_corners=False).reshape(B, M, C)

        x = torch.cat([s_own, s_other, s_own - s_other, dir_own, patch.to(s_own.dtype)], dim=-1)
        q = self.q_mlp(x)
        q = q + own.to(q.dtype) + self.mode_emb.weight[mode].to(q.dtype)
        for layer in self.layers:
            q = layer(q, nbr_tok, bias)
        return self.out(self.out_norm(q)).view(B, M, self.d, 6)


# ----------------------------------------------------------------------------
# full network
# ----------------------------------------------------------------------------
class CompoundEyeLNet(nn.Module):
    """Input batch (dict of tensors):
        images        (B,N,3,R,R)  uint8 or float in [0,1]   current compound-eye image
        s, s_star     (B,M,d)                               current / desired features
        eye_idx       (B,M) long                            eye observing each feature (current image)
        uv            (B,M,2)  in [-1,1]                    feature position inside its eye (x right, y down)
        valid         (B,M) bool                            False for padded features
      if cfg.predict_desired also:
        goal_images (B,N,3,R,R), goal_eye_idx (B,M), goal_uv (B,M,2)
    Output dict:  'L' (B,M,d,6)  and, if predict_desired, 'L_star' (B,M,d,6)   [physical scale, compound-eye frame,
    i.e. directly comparable to interactionMatrix(x,y,Z) * Ji of the C++ controller]
    """

    def __init__(self, cfg: ModelConfig, layout: EyeLayout):
        super().__init__()
        self.cfg = cfg
        self.geo = EyeGeometry(layout, cfg.k_neighbors)
        self.encoder = EyeEncoder(cfg)
        self.pos_mlp = nn.Sequential(nn.Linear(6, cfg.embed_dim), nn.GELU(), nn.Linear(cfg.embed_dim, cfg.embed_dim))
        self.blocks = nn.ModuleList([Block(cfg, self.geo) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = FeatureHead(cfg, self.geo)
        # per-column scale of L (translation columns ~ 1/depth, rotation columns ~ 1). Set from the data.
        self.register_buffer("l_scale", torch.ones(6))
        self.apply(self._init)
        nn.init.normal_(self.head.out.weight, std=0.01)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def set_l_scale(self, scale: torch.Tensor) -> None:
        self.l_scale.copy_(scale.to(self.l_scale))

    def _prep(self, images: torch.Tensor) -> torch.Tensor:
        x = images.flatten(0, 1)
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        R = self.cfg.eye_res
        if x.shape[-1] != R or x.shape[-2] != R:
            x = F.interpolate(x, size=(R, R), mode="area")
        return x

    def encode(self, images: torch.Tensor):
        B, N = images.shape[:2]
        assert N == self.geo.num_eyes, f"expected {self.geo.num_eyes} eyes, got {N}"
        tok, fmap = self.encoder(self._prep(images))
        tok = tok.view(B, N, -1) + self.pos_mlp(self.geo.pos_feat)[None].to(tok.dtype)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok), fmap.view(B, N, *fmap.shape[1:])

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        imgs = batch["images"]
        B = imgs.shape[0]
        valid = batch["valid"].to(torch.float32)[..., None, None]
        if self.cfg.predict_desired:
            tok, fmap = self.encode(torch.cat([imgs, batch["goal_images"]], dim=0))  # shared weights
            tok_c, tok_g, fm_c, fm_g = tok[:B], tok[B:], fmap[:B], fmap[B:]
        else:
            tok_c, fm_c = self.encode(imgs)
        s, s_star = batch["s"], batch["s_star"]
        out = {}
        Ln = self.head(tok_c, fm_c, s, s_star, batch["eye_idx"], batch["uv"], mode=0)
        out["L"] = self._to_ce(Ln, batch["eye_idx"]) * valid
        if self.cfg.predict_desired:
            Lg = self.head(tok_g, fm_g, s_star, s, batch["goal_eye_idx"], batch["goal_uv"], mode=1)
            out["L_star"] = self._to_ce(Lg, batch["goal_eye_idx"]) * valid
        return out

    def _to_ce(self, L_lens_norm: torch.Tensor, eye_idx: torch.Tensor) -> torch.Tensor:
        """normalised lens-frame prediction -> physical scale -> compound-eye frame (L_CE = L_lens @ J_i)."""
        L = L_lens_norm.float() * self.l_scale.view(1, 1, 1, 6)
        if self.cfg.lens_frame_output:
            L = torch.matmul(L, self.geo.jac[eye_idx.clamp(min=0)])               # (B,M,d,6)@(B,M,6,6)
        return L


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
