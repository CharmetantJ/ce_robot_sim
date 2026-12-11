"""Displacement-based labels (the default pipeline), NumPy only:  python tests/test_labels.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_world import LAYOUT, make_raw  # noqa: E402

import numpy as np

from ce_ibvs.geometry import interaction_matrix_point, lens_velocity_jacobian
from ce_ibvs.labels import (compute_labels_displacement, fit_secant_per_feature, qa_structure, relative_motion,
                            secant_matrices)

SMALL = dict(min_tr=0.02, max_tr=0.10, max_rot_deg=6, T=300)       # first-order regime, 300 poses


def test_secant_matrix_is_exact_and_reproduces_the_displacement():
    raw, _, _ = make_raw(seed=1, **SMALL)
    lab = compute_labels_displacement(raw, LAYOUT)
    e = lab["s"] - lab["s_star"]
    t = 17
    v = lab["valid"][t]
    assert v.sum() >= 4
    L = lab["L_secant"][t][v].astype(np.float64)                      # (m,2,6)
    d = lab["delta"][t].astype(np.float64)
    assert np.allclose(L @ d, -e[t][v], atol=1e-6)                    # L delta = -e  (the pair equation)
    A = L.reshape(-1, 6)
    assert np.allclose(-np.linalg.pinv(A, rcond=1e-6) @ e[t][v].reshape(-1), d, atol=1e-5)    # -L^+ e = delta exactly
    assert np.linalg.matrix_rank(A, tol=1e-6 * np.linalg.norm(A, 2)) == 1                              # ... but it is rank one (hence not used as a regression target)


def test_regression_from_pose_pairs_recovers_the_true_jacobian():
    """Model-free fit of L_j from the (delta, e) pairs vs the analytic L with the TRUE depth (known in the synthetic world)."""
    raw, _, Ztrue = make_raw(seed=2, noise_px=0.2, outlier_frac=0.0, **SMALL)
    lab = compute_labels_displacement(raw, LAYOUT)
    J = lens_velocity_jacobian(LAYOUT.rotations)
    errs = []
    for j in np.where(lab["goal_valid"])[0]:
        i = raw["feat_lens"][j]
        Lt = interaction_matrix_point(lab["s_star"][0, j, 0:1], lab["s_star"][0, j, 1:2], Ztrue[0, j:j + 1])[0] @ J[i]
        errs.append(np.linalg.norm(lab["L_fit"][j] - Lt) / np.linalg.norm(Lt))
    print("   fitted L vs true L: median rel. error %.3f  (%d features)" % (np.median(errs), len(errs)))
    assert len(errs) >= 20 and np.median(errs) < 0.12


def test_structure_check_passes_with_correct_conventions_and_fails_with_wrong_frames():
    raw, _, Ztrue = make_raw(seed=3, noise_px=0.2, outlier_frac=0.0, **SMALL)
    lab = compute_labels_displacement(raw, LAYOUT)
    qa = lab["report"]["structure_check"]
    print("   structure check:", {k: round(v, 3) for k, v in qa.items()})
    assert qa["rot_rel_err_median"] < 0.15 and qa["fraction_positive_depth"] > 0.95
    zs = np.median(Ztrue[0][lab["goal_valid"]])
    assert abs(qa["implied_depth_median_m"] - zs) / zs < 0.2
    # the same data with the displacement left in the PHYSICAL frame (missing P3 permutation) must be flagged
    d_phys, _ = relative_motion(raw["pose_ce"], raw["goal_pose_ce"])
    tracked = raw["feat_valid"] & np.isfinite(raw["feat_uv"]).all(-1)
    fit = fit_secant_per_feature(lab["s"], lab["s_star"][0], d_phys, tracked)
    ok = fit["n"] >= 40
    bad = qa_structure(fit["L"], ok, lab["s_star"][0], raw["feat_lens"], LAYOUT)
    print("   wrong frame:", {k: round(v, 3) for k, v in bad.items()})
    assert bad["rot_rel_err_median"] > 0.5


def test_outlier_tracks_and_wrong_goal_points_are_removed():
    raw, _, _ = make_raw(seed=4, outlier_frac=0.04, **SMALL)
    raw["goal_uv"] = raw["goal_uv"].copy()
    raw["goal_uv"][5] += np.array([20.0, -15.0])                       # a wrong desired point for slot 5
    lab = compute_labels_displacement(raw, LAYOUT)
    rep = lab["report"]
    print("   report:", {k: v for k, v in rep.items() if k != "structure_check"})
    assert not lab["goal_valid"][5] and not lab["valid"][:, 5].any()   # intercept test drops the feature
    assert rep["outlier_obs_removed"] > 0
    e = lab["s"] - lab["s_star"]
    res = np.linalg.norm(-e - (np.einsum("mdk,tk->tmd", lab["L_fit"], lab["delta"]) + lab["fit_intercept"][None]), axis=-1)
    assert np.percentile(res[lab["valid"]], 99) < 0.05                 # what survives follows the pair equation


def test_goal_side_equation():
    """e = +L* delta_goal : with the goal -> current motion the relation has the opposite sign."""
    raw, _, _ = make_raw(seed=6, noise_px=0.0, outlier_frac=0.0, **SMALL)
    lab = compute_labels_displacement(raw, LAYOUT)
    e = lab["s"] - lab["s_star"]
    Ls = secant_matrices(-e, lab["delta_goal"], lab["valid"])          # min-norm solution of L* dg = +e
    t = 9
    v = lab["valid"][t]
    assert np.allclose(Ls[t][v].astype(np.float64) @ lab["delta_goal"][t].astype(np.float64), e[t][v], atol=1e-6)
    # first order: delta_goal ~ -delta (same displacement, opposite direction, expressed in the other frame)
    assert np.linalg.norm(lab["delta_goal"][t, :3] + lab["delta"][t, :3]) < 0.2 * np.linalg.norm(lab["delta"][t, :3]) + 0.02


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
