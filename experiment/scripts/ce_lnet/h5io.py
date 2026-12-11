"""HDF5 writers (h5py + NumPy only, no PyTorch): used by the ROS collector and by build_labels.py."""
from __future__ import annotations

from typing import Optional

import numpy as np


class H5Appender:
    """Grow-by-one datasets: datasets are created on first append with shape (0,)+value.shape."""

    def __init__(self, path: str, mode: str = "a"):
        import h5py
        self.f = h5py.File(path, mode)

    def append(self, name: str, value, compress: bool = False) -> None:
        v = np.asarray(value)
        if name not in self.f:
            self.f.create_dataset(name, (0,) + v.shape, maxshape=(None,) + v.shape, dtype=v.dtype,
                                  chunks=(1,) + v.shape, compression="lzf" if compress else None)
        ds = self.f[name]
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[-1] = v

    def set(self, name: str, value) -> None:
        if name in self.f:
            del self.f[name]
        self.f.create_dataset(name, data=np.asarray(value))

    def n(self, name: str) -> int:
        return int(self.f[name].shape[0]) if name in self.f else 0

    def flush(self) -> None:
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class H5Writer:
    """Training-format writer (format documented in dataset.py).

    Two ways to add a sample:
      * packed  : arrays of the m valid features (padded to max_features, valid = first m);
      * aligned : pass `valid` (M,) and arrays already of length M (feature slot j = same physical feature
                  in every sample and in the goal) -- what build_labels.py does.
    Extra per-sample arrays can be given as keyword arguments (e.g. delta=..., Z=...).
    """

    def __init__(self, path: str, num_eyes: int, res: int, max_features: int, feat_dim: int,
                 compression: Optional[str] = "lzf"):
        self.a = H5Appender(path, "w")
        self.M, self.d, self.N, self.R, self.comp = max_features, feat_dim, num_eyes, res, compression is not None
        self.a.f.attrs.update(num_eyes=num_eyes, res=res, max_features=max_features, feat_dim=feat_dim)

    def _pad(self, arr, dtype):
        arr = np.asarray(arr, dtype=dtype)
        out = np.zeros((self.M,) + arr.shape[1:], dtype=dtype)
        m = min(len(arr), self.M)
        out[:m] = arr[:m]
        return out, m

    def add_goal(self, images, s_star, eye_idx, uv, L_star=None, valid=None, **extras) -> int:
        """images (N,3,R,R) uint8; s_star (m,d); eye_idx (m,); uv (m,2); L_star (m,d,6) (zeros if unused)."""
        P = (lambda x, t: (np.asarray(x, t), None)) if valid is not None else self._pad
        self.a.append("goal_images", np.asarray(images, np.uint8), compress=self.comp)
        self.a.append("goal_s", P(s_star, np.float32)[0])
        self.a.append("goal_eye_idx", P(eye_idx, np.int32)[0])
        self.a.append("goal_uv", P(uv, np.float32)[0])
        if L_star is not None:                                       # optional: labels may be given by the pair equation only
            self.a.append("goal_L", P(L_star, np.float32)[0])
        if valid is not None:
            self.a.append("goal_valid", np.asarray(valid, bool))
        for k, v in extras.items():
            self.a.append("goal_" + k, np.asarray(v))
        return self.a.n("goal_images") - 1

    def add_sample(self, images, s, eye_idx, uv, L, goal_id: int, valid=None, **extras) -> None:   # L may be None
        if valid is None:                                            # packed mode
            s_p, m = self._pad(s, np.float32)
            valid = np.zeros(self.M, bool)
            valid[:m] = True
            eye_p, uv_p = (self._pad(x, t)[0] for x, t in ((eye_idx, np.int32), (uv, np.float32)))
            L_p = None if L is None else self._pad(L, np.float32)[0]
        else:                                                        # aligned mode
            s_p, eye_p, uv_p = (np.asarray(x, t) for x, t in ((s, np.float32), (eye_idx, np.int32), (uv, np.float32)))
            L_p = None if L is None else np.asarray(L, np.float32)
            assert len(s_p) == self.M and len(valid) == self.M, "aligned mode needs arrays of length max_features"
        self.a.append("images", np.asarray(images, np.uint8), compress=self.comp)
        self.a.append("s", s_p)
        self.a.append("eye_idx", eye_p)
        self.a.append("uv", uv_p)
        self.a.append("valid", np.asarray(valid, bool))
        if L_p is not None:
            self.a.append("L", L_p)
        self.a.append("goal_index", np.int32(goal_id))
        for k, v in extras.items():
            self.a.append(k, np.asarray(v))

    def close(self):
        self.a.close()
