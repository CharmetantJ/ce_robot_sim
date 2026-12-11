"""Labels from the POSITION DIFFERENCE between each sample and the target (NumPy only).

For a sample at pose `c` and the target at pose `g`, let  delta = (t, w)  be the motion that brings the CE from `c` to
`g`, expressed in the current CE frame (controller "math" frame, see below), and e_i = s_i - s*_i the error of feature i.
To first order the camera motion explains the feature change:

        s*_i - s_i = L_i delta     <=>     L_i delta = -e_i                      (secant equation, 2 equations)

The "optimal L from the two positions" is the minimum-norm solution of this equation (Frobenius norm):

        L_i = -e_i delta^T / |delta|^2             (2x6, rank 1)

and the stacked matrix reproduces the displacement exactly:  v = -L^+ e = delta.  Because that matrix is rank 1 (it is
about 1/6 of the true Jacobian for isotropic displacements) the TRAINING uses the equation itself as loss
(losses.secant_loss / ctrl_loss) rather than regressing onto the matrix; the matrix is stored as `L_secant` for reference.

At the goal the same relation holds with the motion goal -> current:  e = +L*_i delta_goal.

No 3D point and no depth is used. Without depth the conventions (frames, signs, mirror) cannot be checked directly, so
`qa_structure` fits L per feature from ALL the pose pairs (model-free regression of e on delta) and compares its
depth-independent ROTATION columns with the analytic ones: a wrong frame/sign convention shows up immediately.

Frames: TF/physical axes have x forward; the controller's "math" frame is P3 @ physical ((x,y,z)->(y,z,x)).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .geometry import (DEFAULT_INTRINSICS, P3, EyeLayout, interaction_matrix_point, lens_velocity_jacobian,
                       pixel_to_feature, pixel_to_uv)
from .rotations import quat_to_rot, rotvec_from_rot


def relative_motion(pose_from: np.ndarray, pose_to: np.ndarray):
    """Motion that brings frame `from` onto frame `to`, expressed in the `from` frame:
    t = R_a^T (p_b - p_a),  w = rotvec(R_a^T R_b).  Poses are (T,7) or (7,) [x,y,z,qx,qy,qz,qw] (broadcast).
    Returns (physical (T,6), controller math frame (T,6))."""
    a = np.atleast_2d(np.asarray(pose_from, dtype=np.float64))
    b = np.atleast_2d(np.asarray(pose_to, dtype=np.float64))
    T = max(len(a), len(b))
    a, b = np.broadcast_to(a, (T, 7)), np.broadcast_to(b, (T, 7))
    Ra, Rb = quat_to_rot(a[:, 3:]), quat_to_rot(b[:, 3:])
    t = np.einsum("tji,tj->ti", Ra, b[:, :3] - a[:, :3])
    w = np.stack([rotvec_from_rot(Ra[k].T @ Rb[k]) for k in range(T)])
    return np.concatenate([t, w], axis=1), np.concatenate([t @ P3.T, w @ P3.T], axis=1)


def displacement(pose_ce: np.ndarray, goal_pose_ce: np.ndarray):
    """Motion current -> goal in the current CE frame: (physical (T,6), math (T,6))."""
    return relative_motion(pose_ce, goal_pose_ce)


def secant_matrices(e: np.ndarray, delta: np.ndarray, valid: np.ndarray, min_disp: float = 1e-3) -> np.ndarray:
    """Minimum-norm solution of  L delta = -e :  L = -e delta^T / |delta|^2.   e (T,M,2), delta (T,6) -> (T,M,2,6)."""
    n2 = (delta ** 2).sum(1)
    ok = (n2 > min_disp ** 2)[:, None] & valid
    L = -e[..., :, None] * delta[:, None, None, :] / np.maximum(n2, 1e-12)[:, None, None, None]
    return np.where(ok[..., None, None], L, 0.0).astype(np.float32)


# ----------------------------------------------------------------------------
# model-free regression of L per feature from all the (delta, e) pairs
# ----------------------------------------------------------------------------
def fit_secant_per_feature(s: np.ndarray, s_star: np.ndarray, delta: np.ndarray, tracked: np.ndarray,
                           max_trans: float = 0.12, max_rot_rad: float = 0.21, min_samples: int = 40) -> Dict:
    """For every feature slot j: least squares  -e_t = L_j delta_t + b_j  over the samples with a small displacement
    (first-order regime), after one round of MAD outlier trimming. The intercept b_j absorbs a constant error such as a
    wrong desired point; |b_j| is reported. Shapes: s (T,M,2), s_star (M,2), delta (T,6), tracked (T,M)."""
    T, M = tracked.shape
    L, icpt, n = np.zeros((M, 2, 6)), np.zeros((M, 2)), np.zeros(M, dtype=int)
    rel = np.full(M, np.inf)
    small = (np.linalg.norm(delta[:, :3], axis=1) <= max_trans) & (np.linalg.norm(delta[:, 3:], axis=1) <= max_rot_rad)
    for j in range(M):
        idx = np.where(tracked[:, j] & small)[0]
        if len(idx) < min_samples:
            continue
        D = np.concatenate([delta[idx], np.ones((len(idx), 1))], axis=1)
        E = -(s[idx, j] - s_star[j])
        X = np.linalg.lstsq(D, E, rcond=None)[0]
        r = np.linalg.norm(E - D @ X, axis=1)
        keep = r <= max(4.0 * 1.4826 * np.median(r), 1e-3)
        if keep.sum() >= min_samples:
            X = np.linalg.lstsq(D[keep], E[keep], rcond=None)[0]
            r = np.linalg.norm(E - D @ X, axis=1)
        else:
            keep = np.ones(len(idx), dtype=bool)
        L[j], icpt[j], n[j] = X[:6].T, X[6], int(keep.sum())
        rel[j] = float(np.median(r[keep] / (np.linalg.norm(E[keep], axis=1) + 1e-3)))
    return dict(L=L, icpt=icpt, n=n, rel_res=rel)


def qa_structure(L_fit: np.ndarray, ok: np.ndarray, s_star: np.ndarray, lens: np.ndarray, layout: EyeLayout) -> Dict:
    """Compare the regressed L_j with the analytic structure at the target feature position.
    Rotation columns do NOT depend on depth -> their relative error checks frames/signs/mirror.
    Translation columns are proportional to 1/Z -> fit rho = 1/Z and report the residual and the implied depth."""
    J = lens_velocity_jacobian(layout.rotations)
    rot, trn, depth = [], [], []
    for j in np.where(ok)[0]:
        A = interaction_matrix_point(s_star[j, 0:1], s_star[j, 1:2], np.array([1.0]))[0].astype(np.float64) @ J[lens[j]]
        Lr, Ar, Lt, At = L_fit[j][:, 3:], A[:, 3:], L_fit[j][:, :3], A[:, :3]
        rot.append(np.linalg.norm(Lr - Ar) / np.linalg.norm(Ar))
        rho = float((Lt * At).sum() / (At * At).sum())
        trn.append(np.linalg.norm(Lt - rho * At) / (np.linalg.norm(Lt) + 1e-12))
        depth.append(1.0 / rho if rho > 1e-6 else np.inf)
    if not rot:
        return {"n_features": 0}
    depth = np.asarray(depth)
    pos = np.isfinite(depth)
    return dict(n_features=len(rot), rot_rel_err_median=float(np.median(rot)), rot_rel_err_p90=float(np.percentile(rot, 90)),
                trans_rel_err_median=float(np.median(trn)), implied_depth_median_m=float(np.median(depth[pos])) if pos.any() else None,
                fraction_positive_depth=float(pos.mean()))


# ----------------------------------------------------------------------------
# labels
# ----------------------------------------------------------------------------
def compute_labels_displacement(raw: Dict, layout: EyeLayout, mirror: bool = True, max_trans: float = 0.12,
                                max_rot_deg: float = 12.0, min_samples: int = 40, max_fit_rel_res: float = 0.5,
                                max_intercept: float = 0.02, outlier_rel: float = 0.6, outlier_abs: float = 0.03,
                                min_disp: float = 1e-3) -> Dict:
    """raw (T samples, M feature slots; sample 0 = target):
         pose_ce (T,7), goal_pose_ce (7,), feat_uv (T,M,2) px (NaN if not tracked), feat_valid (T,M),
         feat_lens (M,), goal_uv (M,2) px
       Returns arrays aligned like the raw ones, plus `report`."""
    intr = layout.intrinsics if layout.intrinsics is not None else DEFAULT_INTRINSICS
    uv, goal_uv = raw["feat_uv"], raw["goal_uv"]
    lens = raw["feat_lens"].astype(int)
    T, M = raw["feat_valid"].shape
    z = lambda a: np.nan_to_num(a)  # noqa: E731
    s = pixel_to_feature(z(uv[..., 0]), z(uv[..., 1]), intr, mirror)                                  # (T,M,2)
    s_star = pixel_to_feature(z(goal_uv[:, 0]), z(goal_uv[:, 1]), intr, mirror)                       # (M,2)
    e = s - s_star[None]
    tracked = raw["feat_valid"] & np.isfinite(uv).all(-1) & np.isfinite(goal_uv).all(-1)[None]

    _, delta = relative_motion(raw["pose_ce"], raw["goal_pose_ce"])                                    # current -> goal
    _, delta_goal = relative_motion(raw["goal_pose_ce"], raw["pose_ce"])                               # goal -> current

    fit = fit_secant_per_feature(s, s_star, delta, tracked, max_trans, np.deg2rad(max_rot_deg), min_samples)
    feat_ok = (fit["n"] >= min_samples) & (fit["rel_res"] <= max_fit_rel_res) & (np.linalg.norm(fit["icpt"], axis=1) <= max_intercept)
    # per-observation outliers = observations that disagree with the feature's own fit (wrong match, jump...)
    resid = np.linalg.norm(-e - (np.einsum("mdk,tk->tmd", fit["L"], delta) + fit["icpt"][None]), axis=-1)
    inlier = resid <= np.maximum(outlier_abs, outlier_rel * np.linalg.norm(e, axis=-1))
    valid = tracked & feat_ok[None] & inlier

    out = dict(s=s.astype(np.float32), s_star=np.broadcast_to(s_star, (T, M, 2)).astype(np.float32),
               eye_idx=np.broadcast_to(lens, (T, M)).astype(np.int32), goal_eye_idx=lens.astype(np.int32),
               uv=pixel_to_uv(z(uv[..., 0]), z(uv[..., 1]), intr), goal_uv=pixel_to_uv(z(goal_uv[:, 0]), z(goal_uv[:, 1]), intr),
               valid=valid, goal_valid=feat_ok, delta=delta.astype(np.float32), delta_goal=delta_goal.astype(np.float32),
               L_secant=secant_matrices(e, delta, valid, min_disp), L_fit=fit["L"].astype(np.float32), fit_intercept=fit["icpt"])
    qa = qa_structure(fit["L"], feat_ok, s_star, lens, layout)
    rho_hint = 1.0
    if qa.get("implied_depth_median_m"):
        rho_hint = float(np.clip(1.0 / qa["implied_depth_median_m"], 0.2, 5.0))
    out["l_scale_hint"] = np.array([rho_hint] * 3 + [1.0] * 3, dtype=np.float32)
    out["report"] = dict(num_samples=int(T), num_feature_slots=int(M), tracked_obs=int(tracked.sum()),
                         features_kept=int(feat_ok.sum()), labelled_obs=int(valid.sum()),
                         outlier_obs_removed=int((tracked & feat_ok[None] & ~inlier).sum()),
                         structure_check=qa, l_scale_hint=out["l_scale_hint"].tolist(),
                         median_fit_rel_residual=float(np.median(fit["rel_res"][feat_ok])) if feat_ok.any() else None)
    return out
