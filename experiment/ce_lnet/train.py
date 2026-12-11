#!/usr/bin/env python3
"""Train CE-LNet.

Smoke test without data:   python train.py --synthetic --eye-res 32 --epochs 5 --batch-size 16 --workers 0
Real data:                 python train.py --data data/train.h5 --out runs/exp1      (defaults = your 19-lens hex eye)
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ce_ibvs.config import ModelConfig
from ce_ibvs.dataset import CompoundH5Dataset, MultiGoalH5Dataset, SyntheticCompoundDataset
from ce_ibvs.multigoal import peek
from ce_ibvs.geometry import EyeLayout, default_layout, layout_from_extrinsics_yaml
from ce_ibvs.losses import total_loss
from ce_ibvs.model import CompoundEyeLNet, count_parameters


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", help="train .h5 file(s). Single-goal file (collect_dataset.py) or multi-goal file(s) "
                                              "(build_labels_multi*.py, ONE FILE PER SCENE)")
    ap.add_argument("--val-data", nargs="*", help="optional separate validation file(s)")
    ap.add_argument("--val-frac", type=float, default=0.15, help="multi-goal: fraction of unique image identities assigned to validation")
    ap.add_argument("--val-scenes", type=int, nargs="*", help="multi-goal, several --data files: indices (0-based) of the files "
                                                              "held out for validation (default: the last one)")
    ap.add_argument("--val-runs", type=int, nargs="*", help="multi-goal, ONE --data file: run indices held out for validation "
                                                            "(default: the last run); goals and samples both stay inside their split")
    ap.add_argument("--min-valid-features", type=int, default=4, help="multi-goal: min valid features of a (goal, sample) pair")
    ap.add_argument("--max-pair-trans", type=float, default=0.0, help="multi-goal: drop pairs with |t| above this (m); 0 = off")
    ap.add_argument("--max-pair-rot-deg", type=float, default=0.0, help="multi-goal: drop pairs with |w| above this (deg); 0 = off")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--layout-yaml", default="configs/compound_eye_extrinsics.yaml",
                    help="compound_eye_extrinsics.yaml of your eye (default: the 19-lens file in configs/)")
    ap.add_argument("--layout", help="alternative: a layout .npz (overrides --layout-yaml)")
    ap.add_argument("--paper-layout", action="store_true", help="use the paper's square 441-eye layout instead")
    ap.add_argument("--num-layers", type=int, default=11)
    ap.add_argument("--max-polar-deg", type=float, default=80.0)
    ap.add_argument("--feat-dim", type=int, default=2)
    ap.add_argument("--eye-res", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--n-select", type=int, default=4)
    ap.add_argument("--no-desired", action="store_true", help="do not use goal images / do not predict L*")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--vel-weight", type=float, default=0.5, help="weight of the displacement/velocity term")
    ap.add_argument("--secant-weight", type=float, default=1.0, help="weight of the pair equation  L delta = -e")
    ap.add_argument("--matrix-weight", type=float, default=1.0, help="weight of the matrix loss (if the data has matrices)")
    ap.add_argument("--damping", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="mixed precision (GPU)")
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_checkpoint(path):
    """torch >= 2.6 defaults to weights_only=True, which refuses non-tensor objects; older torch has no such argument."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def portable(d):
    """NumPy arrays -> lists, so the checkpoint loads under any NumPy version (a NumPy 2 pickle cannot be read by NumPy 1.x,
    e.g. Colab -> your Python 3.8 VM)."""
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def split_by_goal(path, val_frac, seed):
    import h5py
    with h5py.File(path, "r") as f:
        gi = f["goal_index"][:]
    goals = np.unique(gi)
    rng = np.random.default_rng(seed)
    if len(goals) >= 2:
        rng.shuffle(goals)
        nv = max(1, int(round(len(goals) * val_frac)))
        val_mask = np.isin(gi, goals[:nv])
    else:
        print("WARNING: only one goal in the file -> random split by frame (optimistic validation!)")
        val_mask = rng.random(len(gi)) < val_frac
    return np.where(~val_mask)[0], np.where(val_mask)[0]


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def run_epoch(model, loader, device, args, opt=None, sched=None, scaler=None):
    train = opt is not None
    model.train(train)
    sums, n = {}, 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                out = model(batch)
            loss, m = total_loss(out, batch, model.l_scale, args.vel_weight, args.damping, args.secant_weight, args.matrix_weight)   # fp32
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            new_scale = scaler.get_scale()
            
            # Advance scheduler only if optimizer.step() was not skipped
            if new_scale>=old_scale:
                sched.step()
            
        bs = batch["images"].shape[0]
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + float(v) * bs
        n += bs
    return {k: v / max(n, 1) for k, v in sums.items()}


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.paper_layout:
        layout = default_layout(args.num_layers, args.max_polar_deg)
    elif args.layout:
        layout = EyeLayout.load(args.layout)
    else:
        layout = layout_from_extrinsics_yaml(args.layout_yaml)
    cfg = ModelConfig(feat_dim=args.feat_dim, eye_res=args.eye_res, embed_dim=args.embed_dim, depth=args.depth,
                      heads=args.heads, k_neighbors=args.k, n_select=args.n_select,
                      predict_desired=not args.no_desired)

    if args.synthetic:
        train_ds = SyntheticCompoundDataset(layout, 1500, res=cfg.eye_res, seed=1)
        val_ds = SyntheticCompoundDataset(layout, 200, res=cfg.eye_res, seed=2)
    else:
        assert args.data, "give --data file.h5 or --synthetic"
        if not peek(args.data[0])["multi"]:                                   # ---- single-goal file (collect_dataset.py)
            assert len(args.data) == 1, "several files are only supported for multi-goal (one file per scene) datasets"
            if args.val_data:
                train_ds = CompoundH5Dataset(args.data[0], need_goal=cfg.predict_desired)
                val_ds = CompoundH5Dataset(args.val_data[0], need_goal=cfg.predict_desired)
            else:
                tr, va = split_by_goal(args.data[0], args.val_frac, args.seed)
                train_ds = CompoundH5Dataset(args.data[0], tr, cfg.predict_desired)
                val_ds = CompoundH5Dataset(args.data[0], va, cfg.predict_desired)
        else:  # ---- multi-goal files
            files = list(args.data)

            kw = dict(
                intrinsics=layout.intrinsics,
                min_valid=args.min_valid_features,
                max_trans=args.max_pair_trans,
                max_rot_deg=args.max_pair_rot_deg,
                need_goal=cfg.predict_desired,
                pad_to=max(peek(f)["CAP"] for f in files + list(args.val_data or [])),
            )

            if args.val_data:
                # Explicit, separate validation files: retain the existing behavior.
                train_ds = MultiGoalH5Dataset(files, **kw)
                val_ds = MultiGoalH5Dataset(args.val_data, **kw)
            else:
                # Random split by unique image identity, shared across all files.
                train_ds = MultiGoalH5Dataset(
                    files,
                    split="train",
                    val_frac=args.val_frac,
                    seed=args.seed,
                    **kw,
                )
                val_ds = MultiGoalH5Dataset(
                    files,
                    split="val",
                    val_frac=args.val_frac,
                    seed=args.seed,
                    **kw,
                )
    print(f"train examples: {len(train_ds)}  val examples: {len(val_ds)}  eyes: {layout.num_eyes}")

    model = CompoundEyeLNet(cfg, layout).to(device)
    model.set_l_scale(train_ds.column_rms())
    print("L column scale:", model.l_scale.cpu().numpy().round(3), " parameters: %.2fM" % (count_parameters(model) / 1e6))

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, **kw)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_dl)
    warm = min(500, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start, best = 0, float("inf")
    if args.resume:
        ck = load_checkpoint(args.resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["epoch"] + 1, ck.get("best", best)
        sched.last_epoch = start * len(train_dl)

    log_path = os.path.join(args.out, "log.csv")
    for ep in range(start, args.epochs):
        t0 = time.time()
        tr = run_epoch(model, train_dl, device, args, opt, sched, scaler)
        va = run_epoch(model, val_dl, device, args)
        print(f"[{ep + 1:3d}/{args.epochs}] {time.time() - t0:5.0f}s  train loss {tr['loss']:.4f}  "
              f"val loss {va['loss']:.4f}  val secant {va.get('secant', float('nan')):.3f}  val vel_cos {va.get('vel_cos', float('nan')):.3f}  "
              f"val rel_err {va.get('rel_err_star', va.get('rel_err', float('nan'))):.3f}")
        row = {"epoch": ep + 1, **{"train_" + k: v for k, v in tr.items()}, **{"val_" + k: v for k, v in va.items()}}
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, best=min(best, va["loss"]),
                     config=cfg.to_dict(), layout=portable(layout.to_dict()), args=vars(args))
        torch.save(state, os.path.join(args.out, "last.pt"))
        if va["loss"] < best:
            best = va["loss"]
            torch.save(state, os.path.join(args.out, "best.pt"))
    print("done. best val loss:", best)


if __name__ == "__main__":
    main()
