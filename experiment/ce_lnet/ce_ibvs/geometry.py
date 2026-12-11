"""Compound-eye geometry shared by the model, the datasets and the ROS node (NumPy only, except the mask).

Conventions copied from compound_eye_controller.cpp
---------------------------------------------------
* Lens i has rotation R_phys_i (lens -> compound-eye base frame, "physical" axes: x forward).
  The controller converts it to R_i = P3 R_phys P3^T with P3 mapping (x,y,z)_phys -> (y,z,x), so that
  the lens optical axis is the z axis of the lens frame. We store R_i in `EyeLayout.rotations`.
* Feature = normalised image point (x, y) = ((u-cx)/fx, (v-cy)/fy). Because the sub-images arrive
  mirrored (MIRROR_LENS_IMAGE = true) the controller negates x and y before building L. We call the
  result the *controller convention* and use it for `s` and `s*` everywhere.
* L_lens = [[-1/Z, 0, x/Z, xy, -(1+x^2), y], [0, -1/Z, y/Z, 1+y^2, -xy, -x]]   (2x6)
  L_CE   = L_lens @ J_i,   J_i = blkdiag(R_i^T, R_i^T)
* Lens order = order of `extrinsics` in the YAML = hex grid loop (q outer, r inner), q,r in [-2,2].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

# (x,y,z)_phys -> (y,z,x)_ros  (same matrix as in the controller)
P3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
DEFAULT_INTRINSICS = np.array([151.4349323711668, 151.4349323711668, 48.0, 48.0])  # fx, fy, cx, cy


def _opt(a):
    if a is None:
        return None
    a = np.asarray(a)
    return a if a.size > 0 else None


@dataclass
class EyeLayout:
    directions: np.ndarray                  # (N,3) optical axis of each lens in the CE frame (unit)
    positions: np.ndarray                   # (N,3) lens centre in the CE frame (all zeros for your eye)
    grid_rc: Optional[np.ndarray] = None    # (N,2) cell in a square (2l-1)x(2l-1) mosaic (paper layout only)
    num_layers: Optional[int] = None
    rotations: Optional[np.ndarray] = None  # (N,3,3) R_i: lens frame -> CE frame (controller convention)
    hex_qr: Optional[np.ndarray] = None     # (N,2) axial hex coordinates (q, r) of each lens
    intrinsics: Optional[np.ndarray] = None  # (4,) fx, fy, cx, cy

    def __post_init__(self):
        d = np.asarray(self.directions, dtype=np.float32)
        self.directions = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.positions = np.asarray(self.positions, dtype=np.float32)
        assert self.positions.shape == self.directions.shape, "positions and directions must both be (N,3)"
        self.grid_rc = _opt(self.grid_rc)
        self.rotations = _opt(self.rotations)
        self.hex_qr = _opt(self.hex_qr)
        self.intrinsics = _opt(self.intrinsics)
        if self.rotations is not None:
            self.rotations = np.asarray(self.rotations, dtype=np.float64)
            assert self.rotations.shape == (self.num_eyes, 3, 3)

    @property
    def num_eyes(self) -> int:
        return int(self.directions.shape[0])

    def _arrays(self) -> Dict:
        z = lambda a, shape: a if a is not None else np.zeros(shape)  # noqa: E731
        return dict(directions=self.directions, positions=self.positions,
                    grid_rc=z(self.grid_rc, (0, 2)), rotations=z(self.rotations, (0, 3, 3)),
                    hex_qr=z(self.hex_qr, (0, 2)), intrinsics=z(self.intrinsics, (0,)),
                    num_layers=-1 if self.num_layers is None else self.num_layers)

    def save(self, path: str) -> None:
        np.savez(path, **self._arrays())

    @staticmethod
    def load(path: str) -> "EyeLayout":
        z = np.load(path)
        g = lambda k: z[k] if k in z.files else None  # noqa: E731
        nl = int(z["num_layers"]) if "num_layers" in z.files else -1
        pos = g("positions") if g("positions") is not None else np.zeros_like(z["directions"])
        return EyeLayout(z["directions"], pos, g("grid_rc"), None if nl < 0 else nl,
                         g("rotations"), g("hex_qr"), g("intrinsics"))

    def to_dict(self) -> Dict:
        return dict(directions=self.directions, positions=self.positions, grid_rc=self.grid_rc,
                    num_layers=self.num_layers, rotations=self.rotations, hex_qr=self.hex_qr,
                    intrinsics=self.intrinsics)

    @staticmethod
    def from_dict(d: Dict) -> "EyeLayout":
        return EyeLayout(d["directions"], d["positions"], d.get("grid_rc"), d.get("num_layers"),
                         d.get("rotations"), d.get("hex_qr"), d.get("intrinsics"))


# ----------------------------------------------------------------------------
# YOUR 19-lens hexagonal eye
# ----------------------------------------------------------------------------
def layout_from_extrinsics_yaml(path: str) -> EyeLayout:
    """Build the layout from compound_eye_extrinsics.yaml (same data the controller loads)."""
    import yaml
    with open(path, "r") as f:
        d = yaml.safe_load(f)
    ex = sorted(d["extrinsics"], key=lambda e: e["idx"])
    R_phys = np.array([e["rotation_matrix"] for e in ex], dtype=np.float64)
    R = P3 @ R_phys @ P3.T                                        # controller convention (R_i_ros)
    t = np.array([e.get("translation", [0, 0, 0]) for e in ex], dtype=np.float64) @ P3.T
    K = d["intrinsics"]
    intr = np.array([K["fx"], K["fy"], K["cx"], K["cy"]], dtype=np.float64)
    qr = np.array([[e["q"], e["r"]] for e in ex], dtype=np.int64)
    return EyeLayout(R[:, :, 2], t, None, None, R, qr, intr)


def physical_rotations(layout: EyeLayout) -> np.ndarray:
    """R_phys_i (lens -> CE, TF/physical axes: x forward) recovered from the controller-convention rotations."""
    return P3.T @ layout.rotations @ P3


def physical_translations(layout: EyeLayout) -> np.ndarray:
    """Lens centres in the physical CE frame (zeros for your eye)."""
    return layout.positions.astype(np.float64) @ P3


def lenses_seeing_point(R_w_ce, p_w_ce, point_w, layout: EyeLayout, margin: float = 0.85):
    """Indices of the lenses whose circular ROI contains `point_w` (world frame) for a CE pose in the world.
    margin < 1 keeps the point away from the border of the ROI. Also returns the point's distance to the CE."""
    intr = layout.intrinsics if layout.intrinsics is not None else DEFAULT_INTRINSICS
    half_tan = float(intr[2] / intr[0])
    Rp, tp = physical_rotations(layout), physical_translations(layout)
    d_ce = np.asarray(R_w_ce).T @ (np.asarray(point_w) - np.asarray(p_w_ce))          # point in the CE frame
    d_l = np.einsum("nji,nj->ni", Rp, d_ce[None] - tp)                               # R_i^T (d - t_i), (N,3)
    X = d_l[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.hypot(d_l[:, 1], d_l[:, 2]) / X
    ok = (X > 1e-6) & (r < margin * half_tan)
    return np.where(ok)[0], float(np.linalg.norm(d_ce))


def active_lens_fraction(eyes: np.ndarray, thr: float = 2.0) -> float:
    """Same test as activeLensFraction() in the controller on (N,3,S,S) BGR eyes: mean gray >= thr."""
    gray = eyes[:, 0] * 0.114 + eyes[:, 1] * 0.587 + eyes[:, 2] * 0.299
    return float((gray.reshape(len(eyes), -1).mean(axis=1) >= thr).mean())


def lens_world_poses(pose_ce: np.ndarray, layout: EyeLayout):
    """pose_ce (T,7) [x,y,z,qx,qy,qz,qw] of the CE frame in the world -> R_wl (T,N,3,3) and origins (T,N,3)
    of every lens (physical lens frames, x forward)."""
    from .rotations import quat_to_rot
    pose_ce = np.asarray(pose_ce, dtype=np.float64).reshape(-1, 7)
    R_ce, p_ce = quat_to_rot(pose_ce[:, 3:]), pose_ce[:, :3]
    R_wl = np.einsum("tij,njk->tnik", R_ce, physical_rotations(layout))
    origins = p_ce[:, None, :] + np.einsum("tij,nj->tni", R_ce, physical_translations(layout))
    return R_wl, origins


def project(P_w: np.ndarray, R_wl: np.ndarray, origin: np.ndarray):
    """World point -> controller-convention feature (x, y) = (Y/X, Z/X) and depth Z = X in the physical lens frame."""
    P_l = R_wl.T @ (P_w - origin)
    return np.array([P_l[1] / P_l[0], P_l[2] / P_l[0]]), P_l[0]


def lens_velocity_jacobian(R: np.ndarray) -> np.ndarray:
    """J_i = blkdiag(R_i^T, R_i^T) for R (N,3,3) -> (N,6,6)  (== lensVelocityJacobian in the controller)."""
    R = np.asarray(R, dtype=np.float64)
    J = np.zeros((R.shape[0], 6, 6))
    J[:, :3, :3] = R.transpose(0, 2, 1)
    J[:, 3:, 3:] = R.transpose(0, 2, 1)
    return J


def interaction_matrix_point(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """(M,) x, y (normalised, controller convention), Z -> (M,2,6) lens-frame matrices (== interactionMatrix())."""
    x, y, Z = (np.asarray(a, dtype=np.float64) for a in (x, y, Z))
    iz = 1.0 / Z
    L = np.zeros(x.shape + (2, 6))
    L[..., 0, 0], L[..., 0, 2], L[..., 0, 3], L[..., 0, 4], L[..., 0, 5] = -iz, x * iz, x * y, -(1 + x * x), y
    L[..., 1, 1], L[..., 1, 2], L[..., 1, 3], L[..., 1, 4], L[..., 1, 5] = -iz, y * iz, 1 + y * y, -x * y, -x
    return L.astype(np.float32)


def pixel_to_feature(u, v, intr=DEFAULT_INTRINSICS, mirror: bool = True) -> np.ndarray:
    """Pixel (u,v) in the received sub-image -> feature s=(x,y) in the controller convention."""
    fx, fy, cx, cy = intr
    sign = -1.0 if mirror else 1.0
    return np.stack([sign * (np.asarray(u) - cx) / fx, sign * (np.asarray(v) - cy) / fy], axis=-1).astype(np.float32)


def pixel_to_uv(u, v, intr=DEFAULT_INTRINSICS) -> np.ndarray:
    """Pixel (u,v) in the received sub-image -> position in [-1,1]^2 used to sample the eye feature map."""
    fx, fy, cx, cy = intr
    return np.stack([(np.asarray(u) - cx) / cx, (np.asarray(v) - cy) / cy], axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------
# hex composite image  <->  eye tensor   (same arithmetic as hexToPixel / cropAndUndistort)
# ----------------------------------------------------------------------------
def hex_pixel_centres(hex_qr: np.ndarray, rows: int, cols: int, pitch: int = 129) -> np.ndarray:
    q, r = hex_qr[:, 0].astype(np.float64), hex_qr[:, 1].astype(np.float64)
    cx = pitch * (q + r * 0.5) + cols / 2.0
    cy = pitch * (r * np.sqrt(3.0) / 2.0) + rows / 2.0
    return np.stack([np.floor(cx + 0.5), np.floor(cy + 0.5)], axis=1).astype(np.int64)   # (N,2) x,y


def hex_mosaic_to_eyes(composite: np.ndarray, layout: EyeLayout, cell: int = 96, pitch: int = 129) -> np.ndarray:
    """Composite canvas (H,W,3) -> (N,3,cell,cell). Channel order is kept as given (BGR from cv_bridge BGR8)."""
    assert layout.hex_qr is not None, "layout has no hex_qr (use layout_from_extrinsics_yaml)"
    H, W = composite.shape[:2]
    c = hex_pixel_centres(layout.hex_qr, H, W, pitch)
    out = np.zeros((layout.num_eyes, 3, cell, cell), dtype=composite.dtype)
    for i, (cx, cy) in enumerate(c):
        x0, y0 = int(cx) - cell // 2, int(cy) - cell // 2
        if x0 < 0 or y0 < 0 or x0 + cell > W or y0 + cell > H:
            raise ValueError("lens %d falls outside the composite (%dx%d): check pitch/cell size" % (i, W, H))
        out[i] = composite[y0:y0 + cell, x0:x0 + cell].transpose(2, 0, 1)
    return out


# ----------------------------------------------------------------------------
# paper layout (square mosaic) -- kept for completeness / experiments with other eyes
# ----------------------------------------------------------------------------
def default_layout(num_layers: int = 11, max_polar_deg: float = 80.0, sphere_radius: float = 0.0) -> EyeLayout:
    """Layout of the paper: 1 eye in the centre and 8n-8 eyes in layer n (n = 2..l)."""
    c = num_layers - 1
    dtheta = np.deg2rad(max_polar_deg) / max(num_layers - 1, 1)
    dirs, rc = [], []
    for r in range(num_layers):
        if r == 0:
            cells = [(0, 0)]
        else:
            cells = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if max(abs(i), abs(j)) == r]
            cells.sort(key=lambda ij: np.arctan2(ij[0], ij[1]) % (2 * np.pi))
        theta = r * dtheta
        for n, (i, j) in enumerate(cells):
            phi = 2 * np.pi * n / len(cells)
            dirs.append([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
            rc.append((c + i, c + j))
    dirs = np.asarray(dirs, dtype=np.float32)
    return EyeLayout(dirs, dirs * sphere_radius, np.asarray(rc), num_layers)


def mosaic_to_eyes(mosaic: np.ndarray, layout: EyeLayout, eye_size: int = 96) -> np.ndarray:
    """Square (G*S, G*S, 3) mosaic -> (N,3,S,S) for the paper layout."""
    assert layout.grid_rc is not None, "layout has no grid_rc: cannot split a square mosaic"
    S = eye_size
    G = mosaic.shape[0] // S
    t = mosaic.reshape(G, S, G, S, 3).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(t[layout.grid_rc[:, 0], layout.grid_rc[:, 1]])


def circular_mask(size: int, radius_frac: float = 0.5):
    """(1,1,size,size) float tensor, 1 inside the circular ROI (radius = radius_frac*size)."""
    import torch
    ys = torch.arange(size, dtype=torch.float32).view(-1, 1)
    xs = torch.arange(size, dtype=torch.float32).view(1, -1)
    c = (size - 1) / 2.0
    m = ((xs - c) ** 2 + (ys - c) ** 2) <= (radius_frac * size) ** 2
    return m.float()[None, None]


def sphere_interaction_matrix(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Bearing-vector (unit sphere) interaction matrix (M,3,6). Not used by the 19-lens system (d = 2)."""
    s = np.asarray(s, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    P = np.eye(3)[None] - s[:, :, None] * s[:, None, :]
    L = np.zeros((s.shape[0], 3, 6))
    L[:, :, :3] = -P / r[:, None, None]
    sk = np.zeros((s.shape[0], 3, 3))
    sk[:, 0, 1], sk[:, 0, 2] = -s[:, 2], s[:, 1]
    sk[:, 1, 0], sk[:, 1, 2] = s[:, 2], -s[:, 0]
    sk[:, 2, 0], sk[:, 2, 1] = -s[:, 1], s[:, 0]
    L[:, :, 3:] = sk
    return L.astype(np.float32)
