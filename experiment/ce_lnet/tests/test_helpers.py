"""Helpers used by the collector and the labels (rotations, scene visibility, active lenses, displacement convention):
python tests/test_helpers.py   (NumPy only)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from ce_ibvs.geometry import active_lens_fraction, lenses_seeing_point
from ce_ibvs.labels import displacement
from ce_ibvs.rotations import quat_to_rot, rot_from_rotvec, rot_to_quat, rotvec_from_rot, rpy_to_rot
from synth_world import LAYOUT, pose7


def test_rotation_helpers():
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = rot_from_rotvec(rng.normal(size=3))
        assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-9)
        assert np.allclose(rot_from_rotvec(rotvec_from_rot(R)), R, atol=1e-9)
    R = rot_from_rotvec(np.array([0, 0, np.pi - 1e-6]))
    assert np.allclose(rot_from_rotvec(rotvec_from_rot(R)), R, atol=1e-5)


def test_visibility():
    R = rpy_to_rot(0.3, -0.2, 1.0)
    p = np.array([1.0, 2.0, 0.5])
    ahead = p + R @ np.array([1.5, 0, 0])                           # straight along the CE x axis
    idx, dist = lenses_seeing_point(R, p, ahead, LAYOUT)
    assert 9 in idx and abs(dist - 1.5) < 1e-9
    idx, _ = lenses_seeing_point(R, p, p - R @ np.array([1.5, 0, 0]), LAYOUT)                   # behind
    assert len(idx) == 0
    off = p + R @ (1.5 * np.array([np.cos(np.deg2rad(8)), -np.sin(np.deg2rad(8)), 0]))           # 8 deg away: lens 4 looks there
    assert 4 in lenses_seeing_point(R, p, off, LAYOUT)[0]
    far = p + R @ (1.5 * np.array([np.cos(np.deg2rad(60)), np.sin(np.deg2rad(60)), 0]))          # outside the eye
    assert len(lenses_seeing_point(R, p, far, LAYOUT)[0]) == 0


def test_active_fraction():
    eyes = np.zeros((19, 3, 96, 96), np.uint8)
    eyes[:12] = 50
    assert abs(active_lens_fraction(eyes) - 12 / 19) < 1e-9


def test_displacement_convention():
    Rt, pt = rpy_to_rot(0.4, 0.1, 2.0), np.array([0.3, 0.2, 1.0])
    c = pose7(pt - Rt @ np.array([0.1, 0, 0]), Rt)                  # target is 0.1 m ahead along the CE x axis
    phys, math = displacement(c, pose7(pt, Rt))
    assert np.allclose(phys[0], [0.1, 0, 0, 0, 0, 0], atol=1e-9)
    assert np.allclose(math[0], [0, 0, 0.1, 0, 0, 0], atol=1e-9)    # math z = physical x (controller permutation)
    c2 = pose7(pt, Rt @ rot_from_rotvec([0, 0, 0.2]))               # current is rotated 0.2 rad about its z: target needs -0.2
    phys, _ = displacement(c2, pose7(pt, Rt))
    assert np.allclose(phys[0], [0, 0, 0, 0, 0, -0.2], atol=1e-9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
