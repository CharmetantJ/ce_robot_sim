"""raw.h5 (written by scripts/collect_dataset.py) -> train.h5 (training format of dataset.py).  h5py + NumPy only.

Labels come from the POSITION DIFFERENCE of each sample and the target (see labels.py):
  * per sample :  delta (current -> target), delta_goal (target -> current), the minimum-norm secant matrices `L_secant`
                  (stored for reference), feature errors through s / s*;  NO per-sample L is stored as a regression target
  * per goal   :  goal_L = L fitted from ALL the (delta, e) pairs of each feature (model-free least squares) = the optimal
                  full-rank L of the target neighbourhood.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np

from .geometry import EyeLayout
from .h5io import H5Writer
from .labels import compute_labels_displacement


def load_raw(path: str) -> Dict[str, np.ndarray]:
    import h5py
    keys = ["pose_ce", "goal_pose_ce", "feat_uv", "feat_valid", "feat_lens", "goal_uv"]
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in keys}


def build(raw_path: str, out_path: str, layout: EyeLayout, min_labelled_features: int = 4,
          report_path: Optional[str] = None, **label_kwargs) -> Dict:
    import h5py
    raw = load_raw(raw_path)
    lab = compute_labels_displacement(raw, layout, **label_kwargs)
    valid, rep = lab["valid"], lab["report"]
    keep = np.where(valid.sum(1) >= min_labelled_features)[0]
    rep["samples_kept"], rep["samples_dropped"] = int(len(keep)), int(len(valid) - len(keep))
    rep["keep_indices"] = keep.tolist()

    M = valid.shape[1]
    with h5py.File(raw_path, "r") as f:
        N, R = f["images"].shape[1], f["images"].shape[-1]
        w = H5Writer(out_path, N, R, M, 2)
        z = ~lab["goal_valid"]                                              # zero the unused slots (cosmetic)
        gs, gu, gL = lab["s_star"][0].copy(), lab["goal_uv"].copy(), lab["L_fit"].copy()
        gs[z], gu[z], gL[z] = 0, 0, 0
        gid = w.add_goal(f["goal_images"][0], gs, lab["goal_eye_idx"], gu, gL, valid=lab["goal_valid"],
                         pose_ce=raw["goal_pose_ce"])
        for t in keep:
            inv = ~valid[t]
            s, uv = lab["s"][t].copy(), lab["uv"][t].copy()
            s[inv], uv[inv] = 0, 0
            w.add_sample(f["images"][t], s, lab["eye_idx"][t], uv, None, gid, valid=valid[t], delta=lab["delta"][t],
                         delta_goal=lab["delta_goal"][t], L_secant=lab["L_secant"][t], pose_ce=raw["pose_ce"][t])
        w.a.f.attrs["l_scale_hint"] = lab["l_scale_hint"]
        w.close()
    if report_path:
        with open(report_path, "w") as fh:
            json.dump(rep, fh, indent=2, default=float)
    return rep
