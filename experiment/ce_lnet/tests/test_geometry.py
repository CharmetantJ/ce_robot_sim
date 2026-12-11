"""NumPy-only tests (no PyTorch needed):  python tests/test_geometry.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from ce_ibvs.features import ibvs_velocity, parse_features_json
from ce_ibvs.geometry import (EyeLayout, hex_mosaic_to_eyes, hex_pixel_centres, interaction_matrix_point,
                              layout_from_extrinsics_yaml, lens_velocity_jacobian, pixel_to_feature, pixel_to_uv)

YAML = os.path.join(ROOT, "configs", "compound_eye_extrinsics.yaml")


def layout():
    return layout_from_extrinsics_yaml(YAML)


def test_layout_19():
    lay = layout()
    assert lay.num_eyes == 19 and lay.rotations.shape == (19, 3, 3)
    assert np.allclose(np.linalg.norm(lay.directions, axis=1), 1, atol=1e-5)
    for R in lay.rotations:
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
    assert np.allclose(lay.rotations[9], np.eye(3))                       # centre lens (q=0, r=0)
    assert np.allclose(lay.intrinsics[:2], 48.0 / np.tan(0.6139 / 2), rtol=1e-6)   # fx from the xacro FOV


def test_hex_neighbours_are_the_k_nearest():
    lay = layout()
    d = lay.directions
    nbr = np.argsort(-(d @ d.T), axis=1)[:, :7]                           # self + 6 nearest (what the model uses)
    qr = lay.hex_qr
    for i in range(19):
        for j in nbr[i]:
            dq, dr = qr[j] - qr[i]
            assert max(abs(dq), abs(dr), abs(dq + dr)) <= 1 or i != 9, (i, j)   # centre lens: exactly its 6 hex neighbours
    assert set(nbr[9]) == {i for i in range(19) if max(abs(qr[i][0]), abs(qr[i][1]), abs(qr[i][0] + qr[i][1])) <= 1}


def test_L_ce_matches_finite_differences():
    """A 3D point in the CE frame, seen by lens i; the CE moves with (v, w).  The feature velocity must equal
    L_ce @ [v; w]  with  L_ce = L_lens(x,y,Z) @ J_i   (the controller's formula)."""
    lay = layout()
    J = lens_velocity_jacobian(lay.rotations)
    rng = np.random.default_rng(0)
    v, w, dt = np.array([.05, -.03, .08]), np.array([.02, .03, -.04]), 1e-6
    for i in range(19):
        R = lay.rotations[i]
        P_l = np.array([rng.uniform(-.3, .3), rng.uniform(-.3, .3), 1.0]) * rng.uniform(.8, 2.5)   # lens frame
        P = R @ P_l                                                                  # CE frame
        P2 = P + dt * (-v - np.cross(w, P))                                          # CE moves with (v, w)
        P2_l = R.T @ P2
        xy, xy2 = P_l[:2] / P_l[2], P2_l[:2] / P2_l[2]
        L = interaction_matrix_point(np.array([xy[0]]), np.array([xy[1]]), np.array([P_l[2]]))[0] @ J[i]
        assert np.allclose((xy2 - xy) / dt, L @ np.r_[v, w], atol=2e-3), i


def test_hex_mosaic_round_trip():
    lay = layout()
    H = W = 129 * 5 + 96
    canvas = np.zeros((H, W, 3), np.uint8)
    cen = hex_pixel_centres(lay.hex_qr, H, W, 129)
    for i, (cx, cy) in enumerate(cen):                                    # paste lens i as a constant block (i+1)
        canvas[cy - 48:cy + 48, cx - 48:cx + 48] = i + 1
    eyes = hex_mosaic_to_eyes(canvas, lay)
    assert eyes.shape == (19, 3, 96, 96)
    assert all((eyes[i] == i + 1).all() for i in range(19))


def test_feature_conversion_and_json():
    intr = layout().intrinsics
    s = pixel_to_feature(60.0, 30.0, intr, mirror=True)
    assert np.allclose(s, [-(60 - 48) / intr[0], -(30 - 48) / intr[1]])
    assert np.allclose(pixel_to_uv(60.0, 30.0, intr), [0.25, -0.375])
    msg = {"stamp": 1.0, "lenses": [
        {"lens_idx": 3, "features_current": [[50, 50], [10, 20], [70, 40]], "features_desired": [[52, 49], [11, 21], [68, 41]],
         "valid": [True, False, True], "features_quality": [0.5, 1.0, 2.0]},
        {"lens_idx": 9, "features_current": [[48, 48]], "features_desired": [[40, 44]], "valid": [True]}]}
    f = parse_features_json(msg, intr)
    assert f["s"].shape == (3, 2) and list(f["eye_idx"]) == [3, 3, 9] and np.allclose(f["quality"], [.5, 2., 1.])
    assert np.allclose(f["s"][2], 0) and np.allclose(f["uv"][2], 0)


def test_ibvs_velocity_recovers_a_known_motion():
    lay = layout()
    J = lens_velocity_jacobian(lay.rotations)
    rng = np.random.default_rng(1)
    eye = rng.integers(0, 19, 30)
    x, y, Z = rng.uniform(-.25, .25, 30), rng.uniform(-.25, .25, 30), rng.uniform(.8, 2, 30)
    L = np.matmul(interaction_matrix_point(x, y, Z), J[eye])
    vtrue = np.array([.02, -.01, .03, .01, .02, -.015])
    e = L @ vtrue                                                          # e = L v  ->  command = -lam * v
    v = ibvs_velocity({"L": L}, e, lam=1.0, damping=1e-6)
    assert np.allclose(-v, vtrue, atol=1e-5)


def test_layout_save_load():
    import tempfile
    lay = layout()
    p = os.path.join(tempfile.mkdtemp(), "l.npz")
    lay.save(p)
    l2 = EyeLayout.load(p)
    assert np.allclose(l2.rotations, lay.rotations) and np.array_equal(l2.hex_qr, lay.hex_qr) and l2.grid_rc is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
