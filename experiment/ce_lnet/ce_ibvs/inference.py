"""Use a trained checkpoint from your own code / ROS node.

    est = LEstimator("runs/exp1/best.pt")
    est.set_goal_images(goal_eyes)                       # (19,3,96,96) uint8, from the desired composite
    feats = parse_features_json(json.loads(msg.data), intr)      # s, s_star, eye_idx, uv, goal_uv ...
    out = est.estimate(eyes, feats)                      # out["L"], out["L_star"]  (M,2,6) in the CE frame
    v = ibvs_velocity(out, feats["s"] - feats["s_star"], lam=0.1, damping=0.01)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .config import ModelConfig
from .features import ibvs_velocity, parse_features_json  # noqa: F401  (re-exported)
from .geometry import EyeLayout
from .model import CompoundEyeLNet


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                         # old torch without weights_only
        return torch.load(path, map_location="cpu")


class LEstimator:
    def __init__(self, checkpoint: str, device: Optional[str] = None):
        ck = _load(checkpoint)
        self.cfg = ModelConfig.from_dict(ck["config"])
        self.layout = EyeLayout.from_dict(ck["layout"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CompoundEyeLNet(self.cfg, self.layout)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.goal_images = None

    def _t(self, a, dtype):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)[None]

    def set_goal_images(self, goal_images: np.ndarray) -> None:
        """(N,3,R,R) uint8 eye images of the desired pose (same channel order as during training)."""
        self.goal_images = self._t(goal_images, torch.uint8)

    @torch.no_grad()
    def estimate(self, images: np.ndarray, feats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """images (N,3,R,R) uint8; feats = output of parse_features_json (any number of features M >= 1)."""
        s = self._t(feats["s"], torch.float32)
        batch = dict(images=self._t(images, torch.uint8), s=s, s_star=self._t(feats["s_star"], torch.float32),
                     eye_idx=self._t(feats["eye_idx"], torch.long), uv=self._t(feats["uv"], torch.float32),
                     valid=torch.ones(s.shape[:2], dtype=torch.bool, device=self.device))
        if self.cfg.predict_desired:
            assert self.goal_images is not None, "call set_goal_images() first"
            batch.update(goal_images=self.goal_images, goal_eye_idx=self._t(feats["goal_eye_idx"], torch.long),
                         goal_uv=self._t(feats["goal_uv"], torch.float32))
        out = self.model(batch)
        return {k: v[0].cpu().numpy() for k, v in out.items()}
