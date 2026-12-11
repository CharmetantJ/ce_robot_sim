"""Reader of the multi-goal files written by build_labels_multi*.py  (h5py + NumPy only, no PyTorch).

One file = one scene. N pooled samples (the runs of the scene), G goals, CAP feature slots:

  shared   : images (N,19,3,96,96) u1 | pose_ce, pose_ee (N,7) | run_of (N,) | goal_spec (G,) "run:orig" / "run:sample:i"
  per pair : delta, delta_goal (G,N,6) | s, uv (G,N,CAP,2) | valid (G,N,CAP) | eye_idx (G,N,CAP) | [L_secant]
  per goal : goal_images (G,19,3,96,96) | goal_uv (G,CAP,2) | goal_valid, goal_eye_idx (G,CAP) | goal_s (G,CAP,2) | goal_L (G,CAP,2,6)

A TRAINING EXAMPLE is a PAIR (goal g, sample n): the image of sample n labelled against goal g. Only pairs with enough
valid features and a usable displacement are kept. The small per-pair arrays are loaded in RAM (only the selected
pairs, ~0.1-0.2 GB per scene); the images are read lazily from disk.

Leakage: a goal is itself a sample, so every image appears under many goals. A train/validation split must therefore be
made by SCENE (one file per scene) or by RUN inside a file (`runs=`: goal AND sample must belong to the selected runs);
never by goal.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import hashlib

def peek(path: str) -> Dict:
    """Cheap description of a file: which format, and for the multi-goal one G, N, CAP and the run indices."""
    import h5py
    with h5py.File(path, "r") as f:
        multi = "delta" in f and len(f["delta"].shape) == 3
        info = {"multi": bool(multi)}
        if multi:
            G, N, CAP = f["valid"].shape
            runs = sorted({int(r) for r in np.unique(f["run_of"][:])}) if "run_of" in f else []
            info.update(G=int(G), N=int(N), CAP=int(CAP), runs=runs)
        return info


def _decode(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)

def _image_key(image: np.ndarray) -> bytes:
    """Stable identity for an image, including images repeated across HDF5 files."""
    image = np.ascontiguousarray(image)
    return hashlib.blake2b(memoryview(image), digest_size=16).digest()

class MultiGoalStore:
    """All the logic of the multi-goal dataset, returning NumPy arrays. `MultiGoalH5Dataset` (dataset.py) wraps it for PyTorch."""

    def __init__(self, paths: Iterable[str], intrinsics=None, min_valid: int = 4, min_disp: float = 1e-3,
                 max_trans: float = 0.0, max_rot_deg: float = 0.0, runs: Optional[Iterable[int]] = None,
                 pad_to: Optional[int] = None, need_goal: bool = True, verbose: bool = True,
                 split: Optional[str] = None, val_frac: float = 0.15, seed: int = 0):
        import h5py
        self.paths: List[str] = [str(p) for p in paths]
        self.need_goal, self._h = need_goal, {}
        infos = [peek(p) for p in self.paths]
        if not all(i["multi"] for i in infos):
            raise ValueError("not a multi-goal file: " + ", ".join(p for p, i in zip(self.paths, infos) if not i["multi"]))
        self.cap = max([i["CAP"] for i in infos] + ([int(pad_to)] if pad_to else []))
        runs = None if runs is None else {int(r) for r in runs}

        # Assign unique image identities to train/validation before constructing pairs.
        image_splits = None
        if split is not None:
            if split not in ("train", "val"):
                raise ValueError("split must be None, 'train', or 'val'")
            if not 0.0 < val_frac < 1.0:
                raise ValueError("val_frac must be between 0 and 1")

            keys_per_file = []
            all_keys = set()

            print("[multigoal] hashing sample and goal images for leakage-free split...")
            for path in self.paths:
                with h5py.File(path, "r") as f:
                    sample_keys = [_image_key(f["images"][n]) for n in range(f["images"].shape[0])]
                    goal_keys = [_image_key(f["goal_images"][g]) for g in range(f["goal_images"].shape[0])]

                keys_per_file.append((sample_keys, goal_keys))
                all_keys.update(sample_keys)
                all_keys.update(goal_keys)

            unique_keys = sorted(all_keys)
            if len(unique_keys) < 2:
                raise ValueError("Not enough unique images to create a train/validation split")

            rng = np.random.default_rng(seed)
            order = rng.permutation(len(unique_keys))
            n_val = int(round(len(unique_keys) * val_frac))
            n_val = min(max(n_val, 1), len(unique_keys) - 1)
            val_keys = {unique_keys[i] for i in order[:n_val]}

            image_splits = []
            for sample_keys, goal_keys in keys_per_file:
                sample_val = np.asarray([k in val_keys for k in sample_keys], dtype=bool)
                goal_val = np.asarray([k in val_keys for k in goal_keys], dtype=bool)
                image_splits.append((sample_val, goal_val))

            print(f"[multigoal] image split: {len(unique_keys) - n_val} train identities, "
                  f"{n_val} validation identities (seed={seed})")

        P = {k: [] for k in ("file", "n", "goal", "s", "uv", "eye", "valid", "delta", "delta_goal")}
        G_ = {k: [] for k in ("images", "uv", "eye", "valid", "s", "L")}
        goal_off, have_L = 0, True
        for fi, path in enumerate(self.paths):
            with h5py.File(path, "r") as f:
                self._check(f, path)
                G, N, CAP = f["valid"].shape
                valid = f["valid"][:]
                delta, dgoal = np.asarray(f["delta"][:], np.float32), np.asarray(f["delta_goal"][:], np.float32)
                d_t, d_r = np.linalg.norm(delta[..., :3], axis=-1), np.linalg.norm(delta[..., 3:], axis=-1)
                mask = valid.sum(-1) >= min_valid
                mask &= (d_t ** 2 + d_r ** 2) > min_disp ** 2                 # drops the goal's own sample (delta = 0)
                if max_trans > 0:
                    mask &= d_t <= max_trans
                if max_rot_deg > 0:
                    mask &= d_r <= np.deg2rad(max_rot_deg)

                if image_splits is not None:
                    sample_val, goal_val = image_splits[fi]
                    want_val = split == "val"
                    mask &= (goal_val[:, None] == want_val)
                    mask &= (sample_val[None, :] == want_val)
                
                if runs is not None:
                    if "run_of" not in f:
                        raise ValueError(f"{path}: no run_of dataset, cannot split by run")
                    mask &= np.isin(f["run_of"][:], list(runs))[None, :] & np.isin(self._goal_runs(f, G), list(runs))[:, None]
                gi, ni = np.nonzero(mask)                                       # ordered by goal, then sample
                for g in np.unique(gi):
                    rows = ni[gi == g]
                    for key, name in (("s", "s"), ("uv", "uv"), ("eye", "eye_idx")):
                        P[key].append(self._pad(np.asarray(f[name][int(g)])[rows]))
                P["valid"].append(self._pad(valid[gi, ni]))
                P["delta"].append(delta[gi, ni])
                P["delta_goal"].append(dgoal[gi, ni])
                P["file"].append(np.full(len(gi), fi, np.int32))
                P["n"].append(ni.astype(np.int64))
                P["goal"].append(goal_off + gi)
                G_["images"].append(np.asarray(f["goal_images"][:]))
                G_["uv"].append(self._pad(np.asarray(f["goal_uv"][:], np.float32)))
                G_["eye"].append(self._pad(np.asarray(f["goal_eye_idx"][:])))
                G_["valid"].append(self._pad(np.asarray(f["goal_valid"][:], bool)))
                G_["s"].append(self._goal_s(f, G_["uv"][-1], intrinsics, path))
                if "goal_L" in f and f["goal_L"].shape[0] == G:
                    G_["L"].append(self._pad(np.asarray(f["goal_L"][:], np.float32)))
                else:
                    have_L = False
                goal_off += G
                if verbose:
                    print(f"[multigoal] {path}: {G} goals x {N} samples, CAP={CAP}, "f"{len(gi)} pairs kept (>= {min_valid} valid features)"
                          + (f", split={split}" if split else "") + (f", runs {sorted(runs)}" if runs else ""))
        if sum(len(x) for x in P["n"]) == 0:
            raise ValueError("no (goal, sample) pair left: relax --min-valid-features / --max-pair-trans / --max-pair-rot-deg "
                             "or check the run selection")
        cat = np.concatenate
        self.pair_file, self.pair_n, self.pair_goal = cat(P["file"]), cat(P["n"]), cat(P["goal"])
        self.s, self.uv, self.eye, self.valid = cat(P["s"]), cat(P["uv"]), cat(P["eye"]).astype(np.int16), cat(P["valid"])
        self.delta, self.delta_goal = cat(P["delta"]), cat(P["delta_goal"])
        self.goal_images, self.goal_uv = cat(G_["images"]), cat(G_["uv"])
        self.goal_eye, self.goal_valid, self.goal_s = cat(G_["eye"]).astype(np.int16), cat(G_["valid"]), cat(G_["s"])
        self.goal_L = cat(G_["L"]) if have_L and G_["L"] else None
        self._check_images()
        if verbose:
            print(f"[multigoal] total {self.n_pairs} pairs, {len(self.goal_images)} goals, "
                  f"{self.valid.sum(1).mean():.0f} valid features per pair on average")

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def n_pairs(self) -> int:
        return int(len(self.pair_n))

    def _pad(self, a: np.ndarray) -> np.ndarray:
        """Pad axis 1 (the feature-slot axis) with zeros up to the common capacity."""
        if a.shape[1] >= self.cap:
            return a
        pad = [(0, 0)] * a.ndim
        pad[1] = (0, self.cap - a.shape[1])
        return np.pad(a, pad)

    @staticmethod
    def _check(f, path):
        need = ["images", "valid", "delta", "delta_goal", "s", "uv", "eye_idx", "goal_images", "goal_uv", "goal_eye_idx", "goal_valid"]
        miss = [k for k in need if k not in f]
        if miss:
            raise ValueError(f"{path}: missing datasets {miss}")
        G = f["valid"].shape[0]
        empty = [k for k in need if k.startswith("goal_") and f[k].shape[0] != G]
        if empty:
            raise ValueError(f"{path}: the goal datasets {empty} are EMPTY (their first axis is not G={G}). The file was built "
                             "with the original build_labels_multi.py, which never wrote them: rebuild it with "
                             "build_labels_multi_fixed.py")

    @staticmethod
    def _goal_runs(f, G) -> np.ndarray:
        if "goal_spec" not in f:
            raise ValueError("no goal_spec dataset, cannot tell the run of each goal")
        return np.array([int(_decode(x).split(":")[0]) for x in f["goal_spec"][:]], dtype=np.int64)[:G]

    @staticmethod
    def _goal_s(f, goal_uv_padded, intrinsics, path) -> np.ndarray:
        """s* of every goal. Written by build_labels_multi_fixed.py; otherwise derived from the normalised goal_uv:
        s = -uv * c/f  (mirrored sub-images, exactly pixel_to_feature o pixel_to_uv inverse)."""
        G = f["valid"].shape[0]
        if "goal_s" in f and f["goal_s"].shape[0] == G:
            s = np.asarray(f["goal_s"][:], np.float32)
            if s.shape[1] < goal_uv_padded.shape[1]:
                s = np.pad(s, [(0, 0), (0, goal_uv_padded.shape[1] - s.shape[1]), (0, 0)])
            return s
        if intrinsics is None:
            raise ValueError(f"{path}: no goal_s dataset and no intrinsics given to derive it")
        fx, fy, cx, cy = [float(x) for x in intrinsics]
        print(f"[multigoal] {path}: goal_s absent -> derived from goal_uv (mirror convention)")
        return (-goal_uv_padded * np.array([cx / fx, cy / fy], np.float32)).astype(np.float32)

    def _file(self, fi: int):
        import h5py
        if fi not in self._h:                       # opened lazily, so each DataLoader worker has its own handle
            self._h[fi] = h5py.File(self.paths[fi], "r")
        return self._h[fi]

    def __getstate__(self):                         # no open file handles when pickled (Windows worker processes)
        d = dict(self.__dict__)
        d["_h"] = {}
        return d

    def _check_images(self, n_check: int = 16):
        """A virtual `images` dataset whose raw.h5 sources are missing reads as ZEROS without any error."""
        rng = np.random.default_rng(0)
        idx = rng.choice(self.n_pairs, min(n_check, self.n_pairs), replace=False)
        if all(not np.any(self._file(int(self.pair_file[i]))["images"][int(self.pair_n[i])]) for i in idx):
            raise ValueError("the images of this file read as all zeros: 'images' is probably a virtual dataset whose raw.h5 "
                             "sources are missing. Run scripts/materialize_images.py on the machine that has them.")

    # ------------------------------------------------------------------------------------------ access
    def get(self, i: int) -> Dict[str, np.ndarray]:
        gg = int(self.pair_goal[i])
        d = dict(images=self._file(int(self.pair_file[i]))["images"][int(self.pair_n[i])],
                 s=self.s[i], uv=self.uv[i], valid=self.valid[i], eye_idx=self.eye[i].astype(np.int64),
                 s_star=self.goal_s[gg], delta=self.delta[i], delta_goal=self.delta_goal[i])
        if self.need_goal:
            d.update(goal_images=self.goal_images[gg], goal_eye_idx=self.goal_eye[gg].astype(np.int64), goal_uv=self.goal_uv[gg])
            if self.goal_L is not None:
                d["L_star"] = self.goal_L[gg]
        return d

    def l_scale(self) -> Optional[np.ndarray]:
        """Scale of L (translation / rotation groups) from the fitted goal matrices; None if there are none."""
        if self.goal_L is None or not self.goal_valid.any():
            return None
        L = self.goal_L[self.goal_valid]
        t, w = np.sqrt((L[..., :3] ** 2).mean()), np.sqrt((L[..., 3:] ** 2).mean())
        return np.maximum(np.array([t, t, t, w, w, w], np.float32), 1e-6)
