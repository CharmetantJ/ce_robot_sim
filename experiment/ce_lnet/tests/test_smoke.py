"""PyTorch tests:  python tests/test_smoke.py     (or: pytest tests)
Small model + 32x32 eyes so it runs in seconds on CPU. Run tests/test_geometry.py first."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
from torch.utils.data import DataLoader

from ce_ibvs.config import ModelConfig
from ce_ibvs.dataset import SyntheticCompoundDataset
from ce_ibvs.geometry import layout_from_extrinsics_yaml
from ce_ibvs.losses import ctrl_loss, ls_velocity, secant_loss, total_loss
from ce_ibvs.model import CompoundEyeLNet

LAYOUT = layout_from_extrinsics_yaml(os.path.join(ROOT, "configs", "compound_eye_extrinsics.yaml"))


def build(predict_desired=True, lens_frame=True):
    cfg = ModelConfig(eye_res=32, embed_dim=64, patch_dim=32, depth=2, heads=4, k_neighbors=7, n_select=4,
                      head_depth=1, predict_desired=predict_desired, lens_frame_output=lens_frame)
    return cfg, CompoundEyeLNet(cfg, LAYOUT)


def batch_of(n=4, res=32):
    return next(iter(DataLoader(SyntheticCompoundDataset(LAYOUT, n, res=res), n)))


def test_shapes_and_backward():
    for pd in (True, False):
        cfg, model = build(pd)
        b = batch_of()
        out = model(b)
        assert out["L"].shape == (4, 12, 2, 6) and (("L_star" in out) == pd)
        loss, _ = total_loss(out, b, model.l_scale)
        loss.backward()
        assert torch.isfinite(loss)


def test_96px_input_is_resized():
    cfg, model = build()
    assert model(batch_of(2, res=96))["L"].shape == (2, 12, 2, 6)


def test_feature_permutation_equivariance_and_padding():
    cfg, model = build()
    model.eval()
    b = batch_of(2)
    perm = torch.randperm(12)
    b2 = dict(b)
    for k in ("s", "s_star", "eye_idx", "uv", "valid", "goal_eye_idx", "goal_uv"):
        b2[k] = b[k][:, perm]
    with torch.no_grad():
        o1, o2 = model(b), model(b2)
    assert torch.allclose(o1["L"][:, perm], o2["L"], atol=1e-4)
    assert (o1["L"][~b["valid"]] == 0).all()


def test_lens_frame_output_applies_J():
    """L_CE (lens_frame_output=True) must equal L_lens (=False, same weights) @ J_i."""
    cfg, m_ce = build(lens_frame=True)
    _, m_lens = build(lens_frame=False)
    m_lens.load_state_dict(m_ce.state_dict())
    m_ce.eval(); m_lens.eval()
    b = batch_of(2)
    with torch.no_grad():
        L_ce, L_lens = m_ce(b)["L"], m_lens(b)["L"]
        J = m_ce.geo.jac[b["eye_idx"]]
    assert torch.allclose(L_ce, torch.matmul(L_lens, J), atol=1e-5)


def test_learns_synthetic_task():
    torch.manual_seed(0)
    cfg, model = build()
    ds = SyntheticCompoundDataset(LAYOUT, 256, res=32)
    model.set_l_scale(ds.column_rms())
    dl = DataLoader(ds, 16, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    first = last = None
    for ep in range(8):
        tot = 0.0
        for b in dl:
            loss, m = total_loss(model(b), b, model.l_scale)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        first = tot if first is None else first
        last = tot
    print("epoch-sum loss: first %.3f -> last %.3f   (rel_err %.3f)" % (first, last, float(m["rel_err"])))
    assert last < 0.8 * first


def displacement_batch(b, seed=0, scale=0.05):
    """Turn a synthetic batch into one with ONLY displacement supervision: delta random, s* = s + L delta (so that the pair
    equation L delta = -e holds exactly with the true L); the matrix labels are removed."""
    g = torch.Generator().manual_seed(seed)
    B = b["s"].shape[0]
    delta = scale * torch.randn(B, 6, generator=g)
    b = dict(b)
    b["s_star"] = b["s"] + torch.einsum("bmdk,bk->bmd", b["L"], delta)
    b["delta"] = delta
    for k in ("L", "L_star"):
        b.pop(k, None)
    return b


def test_pair_equation_losses_vanish_for_the_true_L():
    cfg, model = build()
    b = displacement_batch(batch_of(4))
    L = batch_of(4)["L"]
    e = b["s"] - b["s_star"]
    assert float(secant_loss(L, e, b["delta"], b["valid"], +1.0)) < 1e-9
    loss, cos = ctrl_loss(L, e, b["valid"], b["delta"], 1e-6, +1.0)  # -L^+ e = delta for the true (full-rank) stacked L
    assert float(cos) > 0.9 and float(loss) < 0.15


def test_learns_from_displacement_supervision_only():
    torch.manual_seed(0)
    cfg, model = build(predict_desired=False)
    ds = SyntheticCompoundDataset(LAYOUT, 256, res=32)
    model.set_l_scale(ds.column_rms())
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    first = last = None
    for ep in range(8):
        tot = 0.0
        for k, b in enumerate(DataLoader(ds, 16, shuffle=True)):
            b = displacement_batch(b, seed=ep * 100 + k)
            loss, m = total_loss(model(b), b, model.l_scale)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        first = tot if first is None else first
        last = tot
    print("pair-equation-only training: first %.3f -> last %.3f  (vel_cos %.3f)" % (first, last, float(m["vel_cos"])))
    assert last < 0.85 * first


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
