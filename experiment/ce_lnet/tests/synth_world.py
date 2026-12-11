"""Synthetic world shared by the label tests: random 3D points seen by the 19 lenses from random CE poses around a target."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from ce_ibvs.geometry import layout_from_extrinsics_yaml, lens_world_poses, project
from ce_ibvs.rotations import random_rotation, rot_to_quat, rpy_to_rot

LAYOUT = layout_from_extrinsics_yaml(os.path.join(ROOT, "configs", "compound_eye_extrinsics.yaml"))
FX, FY, CX, CY = LAYOUT.intrinsics


def pose7(p, R):
    return np.r_[p, rot_to_quat(R)]


def make_raw(T=160, M=40, noise_px=0.3, outlier_frac=0.03, seed=0, min_tr=0.03, max_tr=0.2, max_rot_deg=12):
    """Returns raw dict (as written by collect_dataset.py), the true 3D points, the true depths (T,M) and the true Z at the goal."""
    rng = np.random.default_rng(seed)
    Rt, pt = rpy_to_rot(3 * np.pi / 4, 0, np.pi), np.array([-0.1, 0.9, 1.2])
    poses = [pose7(pt, Rt)]
    for _ in range(T - 1):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        poses.append(pose7(pt + d * min_tr * (max_tr / min_tr) ** rng.uniform(), Rt @ random_rotation(rng, 1.0, max_rot_deg)))
    poses = np.array(poses)
    R_wl, O = lens_world_poses(poses, LAYOUT)
    lens = rng.integers(0, 19, M)
    xy = rng.uniform(-0.2, 0.2, (M, 2))
    Z0 = rng.uniform(1.0, 2.5, M)
    Pw = np.stack([O[0, lens[j]] + R_wl[0, lens[j]] @ (Z0[j] * np.array([1, xy[j, 0], xy[j, 1]])) for j in range(M)])
    uv = np.full((T, M, 2), np.nan)
    valid = np.zeros((T, M), bool)
    Ztrue = np.zeros((T, M))
    for t in range(T):
        for j in range(M):
            f, z = project(Pw[j], R_wl[t, lens[j]], O[t, lens[j]])
            if z > 0.1 and np.hypot(*f) < 0.29:
                uv[t, j] = [CX - FX * f[0], CY - FY * f[1]] + noise_px * rng.normal(size=2)
                valid[t, j], Ztrue[t, j] = True, z
                if rng.uniform() < outlier_frac:
                    uv[t, j] += rng.uniform(10, 30, 2)
    raw = dict(pose_ce=poses, goal_pose_ce=poses[0], feat_uv=uv, feat_valid=valid, feat_lens=lens, goal_uv=uv[0].copy())
    return raw, Pw, Ztrue
