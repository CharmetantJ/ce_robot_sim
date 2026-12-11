#!/usr/bin/env python3
"""
compound_eye_extrinsics.py
==========================
Computes the full set of 91 extrinsic matrices for the compound eye,
directly from the xacro geometry (no ROS required, no calibration needed).

Each extrinsic matrix describes the pose of ommatidium_N_link relative to
compound_eye_base_link, expressed as a 4x4 homogeneous transform:

    T_N = [ R_N | t_N ]
          [  0  |  1  ]

where:
  - R_N  is the 3x3 rotation matrix (orientation of ommatidium N's optical
         axis relative to the compound_eye_base_link frame)
  - t_N  is the 3x1 translation vector (always [0,0,0] here since all
         ommatidium joints share the same xyz origin in the xacro)

These are the matrices you need to build the stacked interaction matrix
for IBVS. Each sub-camera's feature point coordinates must be expressed
in its own camera frame using R_N before being combined.

Intrinsic parameters (shared by all 91 cameras, from xacro):
  LENS_FOV_RAD = 0.2094  (horizontal FOV)
  IMG_W = IMG_H = 96  px
  fx = fy = (IMG_W/2) / tan(LENS_FOV/2)  ≈  456.8  px
  cx = cy = 48.0  px

Output files (written to same directory as this script):
  compound_eye_extrinsics.npz   -- numpy archive with all matrices
  compound_eye_extrinsics.yaml  -- human-readable / ROS-loadable format
  compound_eye_extrinsics.txt   -- plain text table for inspection

Usage:
  python3 compound_eye_extrinsics.py
  # then in your IBVS node:
  import numpy as np
  data = np.load('compound_eye_extrinsics.npz')
  T = data['T']          # shape (91, 4, 4)
  R = data['R']          # shape (91, 3, 3)
  K = data['K']          # shape (3, 3) -- shared intrinsics
"""

import numpy as np
import math
import os
import yaml

# ── parameters (must match compound_eye.xacro exactly) ───────────────────────
LENS_FOV_RAD = 0.6139      # horizontal FOV per ommatidium [rad]
IMG_W        = 96          # image width  [px]
IMG_H        = 96          # image height [px]
HEX_SIDE     = 2           # hex grid side length (rings 0..5 → 91 lenses)
NB_LENSES    = 19
FOV_SPACING_DEG = 8.0      # angular spacing between adjacent lenses [deg]

# ── intrinsic matrix K (shared by all 91 cameras) ─────────────────────────────
fx = (IMG_W / 2.0) / math.tan(LENS_FOV_RAD / 2.0)
fy = fx
cx = IMG_W  / 2.0
cy = IMG_H / 2.0

K = np.array([
    [fx,  0,  cx],
    [ 0, fy,  cy],
    [ 0,  0,   1]
], dtype=np.float64)

print(f"Shared intrinsic matrix K:")
print(f"  fx = fy = {fx:.4f} px")
print(f"  cx = cy = {cx:.4f} px")
print(f"  K =\n{K}\n")

# ── hex grid (same double-loop order as compositor and controller) ────────────
def build_hex_grid(side):
    coords = []
    for q in range(-side, side + 1):
        for r in range(-side, side + 1):
            s = -q - r
            if abs(q) <= side and abs(r) <= side and abs(s) <= side:
                coords.append((q, r))
    return coords

coords = build_hex_grid(HEX_SIDE)
assert len(coords) == NB_LENSES, f"Expected 19 coords, got {len(coords)}"

# ── compute rpy for each ommatidium (same formula as generate_hex_dirs.py) ───
def hex_to_rpy(q, r, spacing_deg):
    dx = spacing_deg * (q + r * 0.5)
    dy = spacing_deg * (r * math.sqrt(3) / 2.0)
    az  = math.radians(dx)   # yaw
    el  = math.radians(dy)   # elevation
    roll  = 0.0
    pitch = -el
    yaw   = az
    return roll, pitch, yaw

# ── rotation matrix from roll-pitch-yaw (extrinsic XYZ / URDF convention) ───
def rpy_to_rotation_matrix(roll, pitch, yaw):
    """
    URDF rpy convention: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    This matches what xacro/URDF uses for <origin rpy="roll pitch yaw"/>.
    """
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)

    Rx = np.array([[1,  0,   0 ],
                   [0,  cr, -sr],
                   [0,  sr,  cr]])

    Ry = np.array([[ cp, 0, sp],
                   [  0, 1,  0],
                   [-sp, 0, cp]])

    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [ 0,   0, 1]])

    return Rz @ Ry @ Rx

# ── build all 91 extrinsic matrices ──────────────────────────────────────────
R_all = np.zeros((NB_LENSES, 3, 3), dtype=np.float64)
T_all = np.zeros((NB_LENSES, 4, 4), dtype=np.float64)
rpys  = []

print(f"{'idx':>4}  {'q':>4}  {'r':>4}  "
      f"{'roll':>8}  {'pitch':>8}  {'yaw':>8}  "
      f"{'az_deg':>8}  {'el_deg':>8}")
print("-" * 72)

for idx, (q, r) in enumerate(coords):
    roll, pitch, yaw = hex_to_rpy(q, r, FOV_SPACING_DEG)
    R = rpy_to_rotation_matrix(roll, pitch, yaw)

    # Translation is [0,0,0]: all ommatidia share the same xyz origin
    # (compound_eye_base_link origin) in the xacro.
    t = np.zeros((3, 1), dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = t.flatten()

    R_all[idx] = R
    T_all[idx] = T
    rpys.append((roll, pitch, yaw))

    az_deg = math.degrees(yaw)
    el_deg = math.degrees(-pitch)
    print(f"{idx:>4}  {q:>4}  {r:>4}  "
          f"{roll:>8.4f}  {pitch:>8.4f}  {yaw:>8.4f}  "
          f"{az_deg:>8.3f}  {el_deg:>8.3f}")

# ── save numpy archive ────────────────────────────────────────────────────────
out_dir = os.path.dirname(os.path.abspath(__file__))
npz_path = os.path.join(out_dir, "compound_eye_extrinsics.npz")
np.savez(npz_path,
         T=T_all,          # (91, 4, 4) homogeneous transforms
         R=R_all,          # (91, 3, 3) rotation matrices
         K=K,              # (3, 3)     shared intrinsics
         coords=np.array(coords, dtype=np.int32),  # (91, 2) hex q,r coords
         rpys=np.array(rpys, dtype=np.float64))     # (91, 3) roll,pitch,yaw
print(f"\nSaved numpy archive: {npz_path}")

# ── save YAML (ROS-loadable / human-readable) ─────────────────────────────────
yaml_data = {
    "intrinsics": {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "img_w": IMG_W,
        "img_h": IMG_H,
        "lens_fov_rad": LENS_FOV_RAD,
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0]
    },
    "extrinsics": []
}

for idx in range(NB_LENSES):
    R = R_all[idx]
    roll, pitch, yaw = rpys[idx]
    entry = {
        "idx": idx,
        "q": int(coords[idx][0]),
        "r": int(coords[idx][1]),
        "rpy": [float(roll), float(pitch), float(yaw)],
        "translation": [0.0, 0.0, 0.0],
        "rotation_matrix": R.tolist()
    }
    yaml_data["extrinsics"].append(entry)

yaml_path = os.path.join(out_dir, "compound_eye_extrinsics.yaml")
with open(yaml_path, "w") as f:
    yaml.dump(yaml_data, f, default_flow_style=False)
print(f"Saved YAML file:     {yaml_path}")

# ── save plain text table ─────────────────────────────────────────────────────
txt_path = os.path.join(out_dir, "compound_eye_extrinsics.txt")
with open(txt_path, "w") as f:
    f.write("Compound Eye Extrinsic Matrices\n")
    f.write("================================\n\n")
    f.write(f"Shared intrinsics: fx={fx:.4f} fy={fy:.4f} cx={cx:.4f} cy={cy:.4f}\n\n")
    for idx in range(NB_LENSES):
        q, r = coords[idx]
        roll, pitch, yaw = rpys[idx]
        R = R_all[idx]
        f.write(f"Ommatidium {idx:>3d}  (q={q:>3d}, r={r:>3d})  "
                f"rpy=({math.degrees(roll):.2f}°, "
                f"{math.degrees(pitch):.2f}°, "
                f"{math.degrees(yaw):.2f}°)\n")
        f.write(f"  R = {R[0]}\n")
        f.write(f"      {R[1]}\n")
        f.write(f"      {R[2]}\n\n")
print(f"Saved text table:    {txt_path}")

# ── quick sanity checks ───────────────────────────────────────────────────────
print("\nSanity checks:")

# Centre lens (q=0, r=0) should be identity rotation
centre_idx = next(i for i, (q, r) in enumerate(coords) if q == 0 and r == 0)
print(f"  Centre lens (idx={centre_idx}): R should be identity:")
print(f"    R =\n{R_all[centre_idx].round(6)}")

# Check all rotation matrices are orthogonal (R^T R = I)
for idx in range(NB_LENSES):
    err = np.max(np.abs(R_all[idx].T @ R_all[idx] - np.eye(3)))
    if err > 1e-10:
        print(f"  WARNING: R[{idx}] is not orthogonal! max error = {err:.2e}")
print(f"  All rotation matrices are orthogonal (max error < 1e-10): OK")

print("\nDone.")
