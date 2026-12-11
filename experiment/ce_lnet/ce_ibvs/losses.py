"""Losses for interaction-matrix learning. Supervision can come from the POSITION DIFFERENCE and/or from matrices.

Pair equation (current side)  L_i delta = -e_i ,   delta = motion current -> target (controller math frame),
                              e_i = s_i - s*_i.      Goal side: L*_i delta_goal = +e_i   (delta_goal = target -> current).
  secant_loss : residual of the pair equation, relative to the feature error of the sample      [no matrix label needed]
  ctrl_loss   : the damped least-squares velocity of the stacked prediction must equal the displacement,  -L^+ e = delta
                (for the goal side:  +L*^+ e = delta_goal); direction (1 - cos) + magnitude (|log ratio|)
  matrix_loss : smooth-L1 between predicted and given matrices, columns normalised by the L scale (optional: only used
                when the batch has `L` / `L_star`, e.g. the fitted goal_L of build_labels.py or the synthetic data)
Why not regress onto the minimum-norm matrix -e delta^T/|delta|^2 ? It is rank one and ~1/6 of the true Jacobian for
isotropic displacements, so a network trained on it would shrink its output; the equation itself has no such bias.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def ls_velocity(L: torch.Tensor, e: torch.Tensor, valid: torch.Tensor, damping: float) -> torch.Tensor:
    """Damped least squares  v = (A^T A + damping I)^-1 A^T e  with A = stacked valid L blocks.
    L (B,M,d,6), e (B,M,d), valid (B,M) -> (B,6).  The IBVS command is -lambda * v."""
    B, M, d, _ = L.shape
    w = valid.to(L.dtype)
    A = (L * w[..., None, None]).reshape(B, M * d, 6)
    r = (e * w[..., None]).reshape(B, M * d, 1)
    At = A.transpose(1, 2)
    eye = torch.eye(6, device=L.device, dtype=L.dtype)
    return torch.linalg.solve(At @ A + damping * eye, At @ r).squeeze(-1)


def matrix_loss(pred, target, valid, l_scale) -> Tuple[torch.Tensor, torch.Tensor]:
    w = valid.float()[..., None, None]
    n = w.sum().clamp(min=1.0) * pred.shape[2] * 6
    sc = l_scale.view(1, 1, 1, 6).float()
    mat = (F.smooth_l1_loss(pred / sc, target / sc, reduction="none") * w).sum() / n
    with torch.no_grad():
        rel = torch.sqrt((((pred - target) ** 2) * w).sum() / ((target ** 2) * w).sum().clamp(min=1e-12))
    return mat, rel


def secant_loss(pred: torch.Tensor, e: torch.Tensor, delta: torch.Tensor, valid: torch.Tensor, sign: float,
                e_floor: float = 0.005) -> torch.Tensor:
    """Residual of  L delta + sign*e = 0   (sign=+1: current side with delta=current->goal; sign=-1: goal side with
    delta_goal). Normalised by the RMS feature error of each sample (floor e_floor ~ 0.75 px) so that samples close to the
    target, with small errors and displacements, weigh as much as far ones. Samples without displacement are ignored."""
    B, M, d, _ = pred.shape
    r = torch.einsum("bmdk,bk->bmd", pred, delta) + sign * e
    w = valid.float()
    cnt = (w.sum(1) * d).clamp(min=1.0)
    rms_e = torch.sqrt(((e ** 2).sum(-1) * w).sum(1) / cnt).clamp(min=e_floor)
    per = (F.smooth_l1_loss(r / rms_e[:, None, None], torch.zeros_like(r), reduction="none") * w[..., None]).sum((1, 2)) / cnt
    has = (delta.norm(dim=-1) > 1e-3).float()
    return (per * has).sum() / has.sum().clamp(min=1.0)


def ctrl_loss(pred: torch.Tensor, e: torch.Tensor, valid: torch.Tensor, v_target: torch.Tensor, damping: float,
              sign: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The motion implied by the stacked prediction, -sign * DLS(pred, e), must equal v_target."""
    vp = -sign * ls_velocity(pred, e, valid, damping)
    cos = F.cosine_similarity(vp, v_target, dim=-1, eps=1e-8)
    mag = (torch.log(vp.norm(dim=-1) + 1e-6) - torch.log(v_target.norm(dim=-1) + 1e-6)).abs()
    has = ((v_target.norm(dim=-1) > 1e-3) & valid.any(dim=1)).float()
    loss = (((1 - cos) + 0.1 * mag) * has).sum() / has.sum().clamp(min=1.0)
    return loss, (cos.detach() * has).sum() / has.sum().clamp(min=1.0)


def total_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], l_scale: torch.Tensor,
               vel_weight: float = 0.5, damping: float = 1e-3, secant_weight: float = 1.0,
               matrix_weight: float = 1.0):
    """Uses whatever supervision the batch provides: `L`/`L_star` -> matrix + velocity-from-matrix terms;
    `delta`/`delta_goal` -> pair equation + displacement terms."""
    e = (batch["s"] - batch["s_star"]).float()
    valid = batch["valid"]
    sides = [("", out["L"], batch.get("L"), batch.get("delta"), 1.0)]
    if "L_star" in out:
        sides.append(("_star", out["L_star"], batch.get("L_star"), batch.get("delta_goal"), -1.0))
    total, m, used = 0.0, {}, 0
    for tag, pred, Lt, delta, sign in sides:
        pred, loss, vcos = pred.float(), 0.0, None
        if Lt is not None:
            Lt = Lt.float()
            mat, rel = matrix_loss(pred, Lt, valid, l_scale)
            c, vcos = ctrl_loss(pred, e, valid, -sign * ls_velocity(Lt, e, valid, damping), damping, sign)
            loss = loss + matrix_weight * mat + vel_weight * c
            m["mat" + tag], m["rel_err" + tag] = mat.detach(), rel
        if delta is not None:
            delta = delta.float()
            if secant_weight > 0:
                sec = secant_loss(pred, e, delta, valid, sign)
                loss = loss + secant_weight * sec
                m["secant" + tag] = sec.detach()
            c, vcos = ctrl_loss(pred, e, valid, delta, damping, sign)
            loss = loss + vel_weight * c
        if Lt is None and delta is None:
            continue
        total, used = total + loss, used + 1
        if vcos is not None:
            m["vel_cos" + tag] = vcos
    if used == 0:
        raise ValueError("the batch has no labels: expected `L`/`L_star` and/or `delta`/`delta_goal`")
    total = total / used
    m["loss"] = total.detach()
    return total, m
