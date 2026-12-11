"""Datasets.

HDF5 file format (T = number of samples, G = number of goals, N = eyes, R = stored eye resolution,
M = max features, d = feature dim = 2 for your IBVS). One *goal* = one desired pose: its images, s*, and L* are stored
once and referenced by `goal_index`, which saves a lot of disk space.

  images       (T,N,3,R,R) uint8     current compound-eye image
  s            (T,M,d)     float32   current features
  eye_idx      (T,M)       int32     eye that observes each feature (index in the layout order)
  uv           (T,M,2)     float32   feature position inside that eye, in [-1,1] (x right, y down)
  valid        (T,M)       bool      False = padding / feature lost
  L            (T,M,d,6)   float32   ground-truth interaction matrix block of each feature (current pose)
  goal_index   (T,)        int32     goal used by this sample
  goal_images  (G,N,3,R,R) uint8
  goal_s       (G,M,d)     float32   s*
  goal_eye_idx (G,M)       int32
  goal_uv      (G,M,2)     float32
  goal_L       (G,M,d,6)   float32   ground-truth L* (at the desired pose)

Feature i must be the SAME physical feature in s and in goal_s (same index = correspondence).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import (DEFAULT_INTRINSICS, EyeLayout, interaction_matrix_point, lens_velocity_jacobian)


def group_rms(L: torch.Tensor) -> torch.Tensor:
    """(K,d,6) valid L blocks -> 6-vector: RMS of the translation columns (x3) and rotation columns (x3).
    Group-wise (not column-wise) so the scale does not depend on the orientation of the frame."""
    t = (L[..., :3] ** 2).mean().sqrt().clamp(min=1e-6)
    w = (L[..., 3:] ** 2).mean().sqrt().clamp(min=1e-6)
    return torch.stack([t, t, t, w, w, w]).float()


from .h5io import H5Writer  # noqa: E402,F401  (moved to h5io.py so that ROS scripts don't need PyTorch)


# ----------------------------------------------------------------------------
class CompoundH5Dataset(Dataset):
    """Reads the training format. `L` (per-sample matrix labels) and `goal_L` are OPTIONAL: datasets built by
    build_labels.py have no per-sample L (labels come from `delta` / `delta_goal`, see losses.py) and a fitted `goal_L`."""

    def __init__(self, path: str, indices: Optional[np.ndarray] = None, need_goal: bool = True):
        import h5py
        self.path, self.need_goal, self._f = path, need_goal, None
        with h5py.File(path, "r") as f:
            self.T = f["images"].shape[0]
            self.has_L, self.has_delta = "L" in f, "delta" in f
            self.goal_index = f["goal_index"][:]
            self.goal_s, self.goal_eye_idx, self.goal_uv = f["goal_s"][:], f["goal_eye_idx"][:], f["goal_uv"][:]
            self.goal_L = f["goal_L"][:] if "goal_L" in f else None
            self.l_scale_hint = np.asarray(f.attrs["l_scale_hint"], dtype=np.float32) if "l_scale_hint" in f.attrs else None
        self.indices = np.arange(self.T) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def _file(self):
        if self._f is None:                      # opened lazily so that DataLoader workers get their own handle
            import h5py
            self._f = h5py.File(self.path, "r")
        return self._f

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        t = int(self.indices[i])
        g = int(self.goal_index[t])
        f = self._file()
        item = dict(
            images=torch.from_numpy(f["images"][t]),
            s=torch.from_numpy(f["s"][t]),
            eye_idx=torch.from_numpy(f["eye_idx"][t]).long(),
            uv=torch.from_numpy(f["uv"][t]),
            valid=torch.from_numpy(f["valid"][t]).bool(),
            s_star=torch.from_numpy(self.goal_s[g]),
        )
        if self.has_L:
            item["L"] = torch.from_numpy(f["L"][t])
        if self.has_delta:                        # displacement current -> goal (and goal -> current), controller math frame
            item["delta"] = torch.from_numpy(f["delta"][t])
            item["delta_goal"] = torch.from_numpy(f["delta_goal"][t])
        if self.need_goal:
            item.update(goal_images=torch.from_numpy(f["goal_images"][g]),
                        goal_eye_idx=torch.from_numpy(self.goal_eye_idx[g]).long(),
                        goal_uv=torch.from_numpy(self.goal_uv[g]))
            if self.goal_L is not None:
                item["L_star"] = torch.from_numpy(self.goal_L[g])
        return item

    def column_rms(self, max_samples: int = 5000) -> torch.Tensor:
        """Scale of L (translation / rotation group) used to normalise the network output and the matrix loss."""
        if self.has_L:
            import h5py
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(self.indices, min(max_samples, len(self.indices)), replace=False))
            with h5py.File(self.path, "r") as f:
                L, v = f["L"][idx], f["valid"][idx]
            return group_rms(torch.from_numpy(L[v]))
        if self.l_scale_hint is not None:         # from build_labels.py: translation columns ~ 1/(median depth), rotation ~ 1
            return torch.from_numpy(self.l_scale_hint)
        return torch.ones(6)


# ----------------------------------------------------------------------------
class MultiGoalH5Dataset(Dataset):
    """PyTorch view of the multi-goal files (see multigoal.py): one example = one (goal, sample) PAIR.
    Items have the same keys as CompoundH5Dataset (displacement supervision: delta, delta_goal, and L_star = fitted goal L).
    `paths`: one or several files (= scenes). `runs`: keep only pairs whose goal AND sample belong to these runs."""

    def __init__(self, paths, **kwargs):
        from .multigoal import MultiGoalStore
        self.store = MultiGoalStore(paths, **kwargs)

    def __len__(self):
        return self.store.n_pairs

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in self.store.get(int(i)).items()}

    def column_rms(self) -> torch.Tensor:
        sc = self.store.l_scale()
        return torch.ones(6) if sc is None else torch.from_numpy(sc.astype(np.float32))


# ----------------------------------------------------------------------------
class SyntheticCompoundDataset(Dataset):
    """Toy problem to test the pipeline without Gazebo, built with the SAME conventions as your controller:
    pinhole lenses (intrinsics of the layout), features = normalised image points (d = 2), per-lens tracking
    (goal feature in the same lens), received sub-images mirrored, L_CE = L_lens(x,y,Z) @ J_i.

    Every eye image is a gray level that encodes the depth Z of the scene along each pixel ray (smooth random
    depth field expressed in the CE frame + noise), so the network can only solve the task by reading the
    depth from the images. Requires a layout with `rotations` (use the YAML layout).
    """

    def __init__(self, layout: EyeLayout, num_samples: int = 1000, res: int = 32,
                 max_features: int = 12, seed: int = 0, feat_dim: int = 2):
        assert feat_dim == 2, "synthetic data follows the 2D image-point convention of the controller"
        assert layout.rotations is not None, "synthetic data needs lens rotations (use layout_from_extrinsics_yaml)"
        self.R = layout.rotations.astype(np.float64)
        self.J = lens_velocity_jacobian(self.R)
        intr = layout.intrinsics if layout.intrinsics is not None else DEFAULT_INTRINSICS
        self.half = float(intr[2] / intr[0])                   # tan(half FOV) = cx / fx
        self.N, self.n, self.res, self.M, self.seed = layout.num_eyes, num_samples, res, max_features, seed
        g = np.linspace(-self.half, self.half, res)
        gx, gy = np.meshgrid(g, g)                             # physical (post-mirror) normalised coordinates
        rays = np.stack([gx, gy, np.ones_like(gx)], -1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        self.rays_ce = np.einsum("nij,hwj->nhwi", self.R, rays)          # (N,res,res,3) in the CE frame

    def __len__(self):
        return self.n

    @staticmethod
    def _field(rng):
        a, b = rng.normal(size=3), rng.uniform(0, 2 * np.pi)
        return lambda dirs: 1.5 + 0.8 * np.sin(2.0 * dirs @ a + b)        # depth 0.7 .. 2.3 m

    def _render(self, field, rng):
        Z = field(self.rays_ce)                                           # (N,res,res)
        img = ((Z - 0.5) / 2.0)[:, None] * np.ones((1, 3, 1, 1)) + 0.02 * rng.normal(size=(self.N, 3, self.res, self.res))
        img = img[:, :, ::-1, ::-1]                                       # received sub-images are mirrored
        return torch.from_numpy((np.clip(img, 0, 1) * 255).astype(np.uint8).copy())

    def _L(self, field, eye, x, y):
        ray = np.stack([x, y, np.ones_like(x)], -1)
        dirs = np.einsum("mij,mj->mi", self.R[eye], ray / np.linalg.norm(ray, axis=-1, keepdims=True))
        Z = field(dirs)
        return np.matmul(interaction_matrix_point(x, y, Z), self.J[eye]).astype(np.float32)   # (M,2,6) in the CE frame

    def _uv(self, x, y):                                                  # mirrored: u - cx = -x * fx
        return np.stack([-x / self.half, -y / self.half], -1).astype(np.float32)

    def column_rms(self, max_samples: int = 100) -> torch.Tensor:
        Ls = []
        for i in range(min(max_samples, self.n)):
            it = self[i]
            Ls.append(it["L"][it["valid"]])
        return group_rms(torch.cat(Ls))

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        f, fg = self._field(rng), self._field(rng)
        eye = rng.integers(0, self.N, self.M)
        x, y = (rng.uniform(-0.8, 0.8, size=(2, self.M)) * self.half)
        xg = np.clip(x + 0.05 * rng.normal(size=self.M), -0.95 * self.half, 0.95 * self.half)
        yg = np.clip(y + 0.05 * rng.normal(size=self.M), -0.95 * self.half, 0.95 * self.half)
        valid = np.zeros(self.M, bool)
        valid[: rng.integers(4, self.M + 1)] = True
        return dict(
            images=self._render(f, rng), goal_images=self._render(fg, rng),
            s=torch.from_numpy(np.stack([x, y], -1).astype(np.float32)),
            s_star=torch.from_numpy(np.stack([xg, yg], -1).astype(np.float32)),
            eye_idx=torch.from_numpy(eye).long(), goal_eye_idx=torch.from_numpy(eye).long(),
            uv=torch.from_numpy(self._uv(x, y)), goal_uv=torch.from_numpy(self._uv(xg, yg)),
            valid=torch.from_numpy(valid),
            L=torch.from_numpy(self._L(f, eye, x, y)), L_star=torch.from_numpy(self._L(fg, eye, xg, yg)),
        )
