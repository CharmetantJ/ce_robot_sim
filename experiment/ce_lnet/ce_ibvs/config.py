"""Hyper-parameters of the network. Stored inside every checkpoint."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


@dataclass
class ModelConfig:
    # --- problem definition -------------------------------------------------
    feat_dim: int = 2            # d: rows of each per-feature L block (2 = normalised image point, as in your IBVS)
    predict_desired: bool = True  # also output L* (at the goal) using the goal images
    lens_frame_output: bool = True  # head predicts L in the lens frame; the known J_i = blkdiag(R_i^T,R_i^T) maps it to the CE frame

    # --- eye images ---------------------------------------------------------
    eye_res: int = 96            # every eye image is resized to eye_res x eye_res (must be divisible by 8)
    roi_radius_frac: float = 0.5  # circular ROI radius / image side (48 / 96 = 0.5)

    # --- transformer backbone ----------------------------------------------
    embed_dim: int = 128
    patch_dim: int = 64          # channels of the per-eye CNN feature map (also used for local feature patches)
    depth: int = 4               # number of local-selective transformer blocks
    heads: int = 4
    k_neighbors: int = 7         # k of the "local selective self-attention" (7 = a lens + its 6 hex neighbours)
    n_select: int = 4            # n_e of the "eye selection" module (0 disables it)
    mlp_ratio: float = 2.0
    dropout: float = 0.0

    # --- feature head -------------------------------------------------------
    head_depth: int = 2          # cross-attention layers of the per-feature head

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(ModelConfig)}
        return ModelConfig(**{k: v for k, v in d.items() if k in known})
