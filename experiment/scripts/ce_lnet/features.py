"""Glue to the existing IBVS pipeline (NumPy only).

parse_features_json : /compound_eye/features JSON  ->  arrays in the network's input format
ibvs_velocity       : the controller's damped least-squares law  v = -lambda (L^T L + d^2 I)^-1 L^T e
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .geometry import DEFAULT_INTRINSICS, pixel_to_feature, pixel_to_uv


def parse_features_json(root: Dict, intr=DEFAULT_INTRINSICS, mirror: bool = True) -> Dict[str, np.ndarray]:
    """Same feature selection and ORDER as buildIBVSSystem(): lenses in message order, features k ascending,
    only `valid` ones with finite coordinates.  Returned arrays (M = number of kept features):
        s, s_star      (M,2)  controller-convention coordinates (mirror correction applied)
        eye_idx        (M,)   lens of the feature (current frame);  goal_eye_idx is identical (per-lens tracking)
        uv, goal_uv    (M,2)  position inside the received sub-image, in [-1,1]
        quality        (M,)   features_quality (1.0 if missing)
    """
    cur, des, eye, quality = [], [], [], []
    for lf in root.get("lenses", []):
        li = int(lf["lens_idx"])
        valid = lf.get("valid", [])
        fq = lf.get("features_quality", None)
        for k, ok in enumerate(valid):
            if not ok:
                continue
            u, v = lf["features_current"][k]
            us, vs = lf["features_desired"][k]
            if not np.all(np.isfinite([u, v, us, vs])):
                continue
            q = 1.0
            if fq is not None and k < len(fq) and fq[k] is not None and np.isfinite(fq[k]) and fq[k] > 0:
                q = float(fq[k])
            cur.append((u, v)); des.append((us, vs)); eye.append(li); quality.append(q)
    cur = np.asarray(cur, dtype=np.float64).reshape(-1, 2)
    des = np.asarray(des, dtype=np.float64).reshape(-1, 2)
    eye = np.asarray(eye, dtype=np.int64)
    return dict(
        s=pixel_to_feature(cur[:, 0], cur[:, 1], intr, mirror),
        s_star=pixel_to_feature(des[:, 0], des[:, 1], intr, mirror),
        eye_idx=eye, goal_eye_idx=eye.copy(),
        uv=pixel_to_uv(cur[:, 0], cur[:, 1], intr), goal_uv=pixel_to_uv(des[:, 0], des[:, 1], intr),
        quality=np.asarray(quality, dtype=np.float32),
    )


def ibvs_velocity(L: Dict[str, np.ndarray], e: np.ndarray, lam: float = 0.1, mode: str = "current",
                  damping: float = 0.01, quality: Optional[np.ndarray] = None) -> np.ndarray:
    """v_CE = -lam * (A^T A + damping^2 I)^-1 A^T b, A = stacked (M,2,6) blocks, b = stacked errors (M,2).
    mode: 'current' (L), 'desired' (L*) or 'mean' ((L+L*)/2).
    quality: optional (M,) quality; the controller multiplies L and e by sqrt(q / q_max)."""
    if mode == "current":
        Lm = L["L"]
    elif mode == "desired":
        Lm = L["L_star"]
    elif mode == "mean":
        Lm = 0.5 * (L["L"] + L["L_star"])
    else:
        raise ValueError(mode)
    Lm, e = np.asarray(Lm, np.float64), np.asarray(e, np.float64)
    if quality is not None:
        w = np.sqrt(np.asarray(quality, np.float64) / max(float(np.max(quality)), 1e-12))
        Lm, e = Lm * w[:, None, None], e * w[:, None]
    A, b = Lm.reshape(-1, 6), e.reshape(-1)
    return -lam * np.linalg.solve(A.T @ A + damping ** 2 * np.eye(6), A.T @ b)


# ----------------------------------------------------------------------------
# feature SLOTS: the same physical feature = the same index in every sample (needed to triangulate it)
# ----------------------------------------------------------------------------
def parse_reply(root: Dict) -> Dict[int, Dict]:
    """/compound_eye/features JSON -> {lens_idx: dict(valid=list[bool], cur=(n,2), des=(n,2), quality=(n,) or None)}"""
    out = {}
    for lf in root.get("lenses", []):
        q = lf.get("features_quality", None)
        out[int(lf["lens_idx"])] = dict(
            valid=[bool(v) for v in lf.get("valid", [])],
            cur=np.asarray(lf.get("features_current", []), dtype=np.float64).reshape(-1, 2),
            des=np.asarray(lf.get("features_desired", []), dtype=np.float64).reshape(-1, 2),
            quality=None if q is None else np.asarray([np.nan if x is None else x for x in q], dtype=np.float64))
    return out


class FeatureSlots:
    """Slot j = (lens, k): feature k of a lens in the detector's desired configuration. The slots are defined once
    (from the first reply, whose `features_desired` are the target points) and every later reply is mapped onto them."""

    def __init__(self, lens, k, goal_uv, goal_quality=None):
        self.lens, self.k = np.asarray(lens, dtype=np.int64), np.asarray(k, dtype=np.int64)
        self.goal_uv = np.asarray(goal_uv, dtype=np.float64).reshape(-1, 2)
        self.goal_quality = np.ones(len(self.lens)) if goal_quality is None else np.asarray(goal_quality, np.float64)

    @property
    def M(self) -> int:
        return len(self.lens)

    @staticmethod
    def from_reply(rep: Dict[int, Dict], max_features: Optional[int] = None) -> "FeatureSlots":
        lens, k, goal = [], [], []
        for li in sorted(rep):
            r = rep[li]
            for kk in range(len(r["valid"])):
                lens.append(li); k.append(kk)
                goal.append(r["des"][kk] if kk < len(r["des"]) else [np.nan, np.nan])
        if max_features is not None:
            lens, k, goal = lens[:max_features], k[:max_features], goal[:max_features]
        return FeatureSlots(lens, k, goal)

    def fill(self, rep: Dict[int, Dict]):
        """-> uv (M,2) float32 (NaN where not tracked), valid (M,) bool, quality (M,) float32."""
        uv = np.full((self.M, 2), np.nan, dtype=np.float32)
        valid = np.zeros(self.M, dtype=bool)
        quality = np.ones(self.M, dtype=np.float32)
        for j in range(self.M):
            r = rep.get(int(self.lens[j]))
            kk = int(self.k[j])
            if r is None or kk >= len(r["valid"]) or kk >= len(r["cur"]):
                continue
            if r["valid"][kk] and np.all(np.isfinite(r["cur"][kk])):
                uv[j], valid[j] = r["cur"][kk], True
                q = r["quality"]
                if q is not None and kk < len(q) and np.isfinite(q[kk]) and q[kk] > 0:
                    quality[j] = q[kk]
        return uv, valid, quality
