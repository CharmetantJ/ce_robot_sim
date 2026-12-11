#!/usr/bin/env python3
"""Multi-goal B1 labeling: re-tracks every sample against every goal."""
import argparse
import copy
import json
import os
import sys
import tempfile
import shutil

import cv2
import h5py
import numpy as np

import mpi4py
mpi4py.rc.finalize = False       # prevents HDF5-vs-MPI teardown segfault

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ce_ibvs.build_dataset import build
from ce_ibvs.geometry import layout_from_extrinsics_yaml
from ce_ibvs.tracking import (
    detect_features, compute_descriptors, preprocess_gray,
    track_goal_to_sample,
)


N_LENSES = 19

def detect_goal_features(goal):
    """Detect features and compute descriptors on every lens of the goal image.
    Returns a list of 19 dicts, each with keys: pts, desc, kept, quality, M."""
    per_lens = []
    for lens in range(N_LENSES):
        bgr = goal["images"][lens].transpose(1, 2, 0)
        gray = preprocess_gray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        pts = detect_features(gray)
        _, desc, kept, quality = compute_descriptors(gray, pts)
        per_lens.append({
            "bgr":   bgr,
            "pts":   pts,           # (M, 1, 2) float32
            "desc":  desc,          # (K, 32) uint8 or None
            "kept":  kept,          # (K,) int32
            "quality": quality,     # (K,) float32
            "M":     len(pts),
        })
    return per_lens


def build_goal_raw_multi(raw_paths, goal, goal_feats, out_path,
                          cross=False, cap=600):
    """
    Build a per-goal temp raw.h5 with:
      - images / pose_ce / pose_ee / scene_center: virtual datasets pooling
        all runs (transparently fetched from the source files)
      - feat_uv / feat_valid: computed by tracking goal -> every pooled sample
    If cross=False, tracking is restricted to samples of the goal's own run.
    """
    goal_run = goal["run_idx"]
    per_run_N, per_run_pose_ce, per_run_pose_ee = [], [], []
    for p in raw_paths:
        with h5py.File(p, "r") as f:
            per_run_N.append(f["images"].shape[0])
            per_run_pose_ce.append(np.asarray(f["pose_ce"][:]))
            per_run_pose_ee.append(np.asarray(f["pose_ee"][:])
                                   if "pose_ee" in f else
                                   np.zeros((f["images"].shape[0], 7)))
    N_total = sum(per_run_N)
    run_of = np.concatenate([np.full(n, r, dtype=np.int32)
                              for r, n in enumerate(per_run_N)])
    idx_in_run = np.concatenate([np.arange(n, dtype=np.int32)
                                  for n in per_run_N])
    pose_ce = np.concatenate(per_run_pose_ce, axis=0)
    pose_ee = np.concatenate(per_run_pose_ee, axis=0)

    # Per-slot goal arrays -- same as before
    goal_uv = np.zeros((cap, 2), dtype=np.float32)
    goal_lens = np.full(cap, -1, dtype=np.int32)
    goal_k = np.full(cap, -1, dtype=np.int32)
    goal_quality = np.zeros(cap, dtype=np.float32)
    
    slot = 0
    truncated_at = None
    for lens in range(N_LENSES):
        g = goal_feats[lens]
        # Precompute kept -> row mapping once per lens instead of rebuilding
        # set(g["kept"].tolist()) and np.where(...) inside the per-feature loop.
        if len(g["kept"]) > 0:
            kept_to_row = {int(k): r for r, k in enumerate(g["kept"].tolist())}
        else:
            kept_to_row = {}
        for i in range(g["M"]):
            if slot >= cap:
                truncated_at = (lens, i)
                break
            goal_uv[slot] = g["pts"][i, 0, :]
            goal_lens[slot] = lens
            goal_k[slot] = i
            if i in kept_to_row:
                goal_quality[slot] = g["quality"][kept_to_row[i]]
            slot += 1
        if truncated_at is not None:
            break
    if truncated_at is not None:
        lens, i = truncated_at
        print(f"[multi] WARNING: goal '{goal.get('source', '?')}' hit cap={cap} "
              f"at lens {lens} feature {i} ({slot} slots used). Features beyond "
              f"this point are dropped. Re-run with --cap {cap + 100} to keep them.")
    
    
    '''
    slot = 0
    for lens in range(N_LENSES):
        g = goal_feats[lens]
        for i in range(g["M"]):
            if slot >= cap: break
            goal_uv[slot] = g["pts"][i, 0, :]
            goal_lens[slot] = lens
            goal_k[slot] = i
            if len(g["kept"]) > 0 and i in set(g["kept"].tolist()):
                row = int(np.where(g["kept"] == i)[0][0])
                goal_quality[slot] = g["quality"][row]
            slot += 1
    '''        

    # Track: goal -> each pooled sample
    feat_uv = np.zeros((N_total, cap, 2), dtype=np.float32)
    feat_valid = np.zeros((N_total, cap), dtype=bool)

    handles = {}                                      # one open handle per run (was: re-opened for every sample)
    try:
        for s in range(N_total):
            if not cross and run_of[s] != goal_run:
                continue                              # skip: not this goal's run
            r = int(run_of[s])
            i = int(idx_in_run[s])
            if r not in handles:
                handles[r] = h5py.File(raw_paths[r], "r")
            sample_imgs = handles[r]["images"][i]     # (19,3,96,96): read + decompress ONCE per sample
                                                      # (was: once per lens, i.e. 19x more I/O)
            for lens in range(N_LENSES):
                g = goal_feats[lens]
                if g["M"] == 0:
                    continue
                slots = np.where(goal_lens[:slot] == lens)[0]
                if len(slots) == 0:
                    continue
                # Indices of this lens's slot-assigned points into the FULL g["pts"].
                slot_pts_indices = np.array([goal_k[sl] for sl in slots], dtype=np.int32)
                sample_bgr = np.ascontiguousarray(sample_imgs[lens].transpose(1, 2, 0))

                # Track ALL detected goal points (not just slot-assigned ones).
                uv_full, valid_full = track_goal_to_sample(
                    g["bgr"], g["pts"], g["desc"], g["kept"], sample_bgr)

                # Now select only the slot-assigned entries, in slot order.
                feat_uv[s, slots] = uv_full[slot_pts_indices]
                feat_valid[s, slots] = valid_full[slot_pts_indices]
    finally:
        for h in handles.values():
            h.close()

    # Write temp file with virtual image dataset
    with h5py.File(out_path, "w") as f:
        lay = h5py.VirtualLayout(shape=(N_total, N_LENSES, 3, 96, 96),
                                  dtype=np.uint8)
        offset = 0
        for r, (p, n) in enumerate(zip(raw_paths, per_run_N)):
            vs = h5py.VirtualSource(p, "images",
                                     shape=(n, N_LENSES, 3, 96, 96))
            lay[offset:offset + n] = vs
            offset += n
        f.create_virtual_dataset("images", lay)

        f["pose_ce"] = pose_ce
        f["pose_ee"] = pose_ee
        f["run_of"] = run_of
        f["idx_in_run"] = idx_in_run

        f["goal_images"] = goal["images"][None]
        f["goal_pose_ce"] = goal["pose_ce"]
        f["goal_pose_ee"] = goal["pose_ee"]
        f["goal_uv"] = goal_uv
        f["feat_uv"] = feat_uv
        f["feat_valid"] = feat_valid
        f["feat_quality"] = np.tile(goal_quality, (N_total, 1))
        f["feat_lens"] = goal_lens
        f["feat_k"] = goal_k

def resolve_goal_spec(spec, raws_info):
    """
    spec is a list of strings, one per goal, of the form:
        "R:orig"     -> use run R's own goal (goal_images/goal_pose_ce)
        "R:sample:I" -> use sample I of run R as a goal
    where R is the index into the --raws argument (0-based).

    Returns a list of dicts with keys:
        run_idx, sample_in_run (-1 for orig), is_orig
    """
    goals = []
    for s in spec:
        parts = s.split(":")
        if len(parts) == 2 and parts[1] == "orig":
            r = int(parts[0])
            goals.append({"run_idx": r, "sample_in_run": -1, "is_orig": True})
        elif len(parts) == 3 and parts[1] == "sample":
            r, i = int(parts[0]), int(parts[2])
            goals.append({"run_idx": r, "sample_in_run": i, "is_orig": False})
        else:
            raise ValueError(f"bad goal spec '{s}'; use 'R:orig' or 'R:sample:I'")
    return goals


def load_goal_from_run(goal_spec, raw_paths):
    """Load goal image and pose from the indicated run/sample."""
    r = goal_spec["run_idx"]
    with h5py.File(raw_paths[r], "r") as f:
        if goal_spec["is_orig"]:
            return {
                "images":  np.asarray(f["goal_images"][0]),
                "pose_ce": np.asarray(f["goal_pose_ce"][:]),
                "pose_ee": (np.asarray(f["goal_pose_ee"][:])
                            if "goal_pose_ee" in f else np.zeros(7)),
                "source":  f"run{r}:orig",
            }
        s = goal_spec["sample_in_run"]
        n = f["images"].shape[0]
        if not (0 <= s < n):
            raise IndexError(f"run{r} has {n} samples; requested {s}")
        return {
            "images":  np.asarray(f["images"][s]),
            "pose_ce": np.asarray(f["pose_ce"][s]),
            "pose_ee": (np.asarray(f["pose_ee"][s])
                        if "pose_ee" in f else np.zeros(7)),
            "source":  f"run{r}:sample{s}",
        }


GOAL_NAMES = ("goal_images", "goal_pose_ce", "goal_uv", "goal_valid", "goal_eye_idx", "goal_s", "goal_L")


def append_goal(out_f, tmp_train, keep_idx, N_total, per_sample_names, goal,
                max_pair_trans=0.0, max_pair_rot_deg=0.0):
    """Append ONE goal to the pooled output file.

    Every per-sample dataset of `out_f` has shape (G, N_total, ...): axis 0 = goal, axis 1 = pooled sample.
    So the block of ONE goal is ds.shape[1:]  (it ALREADY contains N_total).  The original code allocated
    (N_total,) + ds.shape[1:]  =  (N_total, N_total, ...)  -> 65 GB for L_secant.
    Samples dropped by build() for this goal stay at zero with valid = False.
    Returns the number of (goal, sample) pairs that have at least one valid feature."""
    blocks = {}
    with h5py.File(tmp_train, "r") as ft:
        for name in per_sample_names:
            shape = out_f[name].shape[1:]
            assert shape[0] == N_total, (name, shape)
            block = np.zeros(shape, dtype=out_f[name].dtype)
            if name in ft:
                data = np.asarray(ft[name][:])                    # (n_kept, ...)
                if data.shape[0] != keep_idx.size:
                    raise RuntimeError(f"{name}: {data.shape[0]} rows in {tmp_train} but "
                                       f"{keep_idx.size} keep_indices in report")
                block[keep_idx] = data
            else:                                                 # build() kept 0 samples
                print(f"[multi] {name} absent (0 samples kept) - padding zeros")
            blocks[name] = block
        meta = {n: np.asarray(ft[n][0]) for n in GOAL_NAMES if n in ft}   # build() stores them with a leading axis of 1

    # optional: drop pairs whose displacement is too large for the first-order pair equation
    if (max_pair_trans > 0 or max_pair_rot_deg > 0) and "delta" in blocks:
        d = blocks["delta"]
        far = np.zeros(N_total, dtype=bool)
        if max_pair_trans > 0:
            far |= np.linalg.norm(d[:, :3], axis=1) > max_pair_trans
        if max_pair_rot_deg > 0:
            far |= np.linalg.norm(d[:, 3:], axis=1) > np.deg2rad(max_pair_rot_deg)
        blocks["valid"][far] = False

    for name, block in blocks.items():
        ds = out_f[name]
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[ds.shape[0] - 1] = block

    # per-goal metadata (this part was commented out in the original: goal_images / goal_uv / ... stayed EMPTY)
    fallback = {"goal_pose_ee": np.asarray(goal.get("pose_ee", np.zeros(7)), dtype=np.float64)}
    for name in GOAL_NAMES + ("goal_pose_ee",):
        ds = out_f[name]
        if name in meta:
            src_arr = meta[name]
        elif name in fallback:
            src_arr = fallback[name]
        else:
            print(f"[multi] WARNING: {name} missing in {tmp_train}: writing zeros")
            src_arr = np.zeros(ds.shape[1:], dtype=ds.dtype)
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[ds.shape[0] - 1] = np.asarray(src_arr, dtype=ds.dtype).reshape(ds.shape[1:])
    return int(blocks["valid"].any(axis=1).sum()) if "valid" in blocks else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raws", required=True, nargs="+",
                    help="one or more raw.h5 files (all the same scene)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--goal-spec", nargs="+", required=True,
                    help="list of 'R:orig' or 'R:sample:I' (see --raws order)")
    ap.add_argument("--cross", action="store_true",
                    help="label samples against goals of other runs too")
    ap.add_argument("--extrinsics", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "configs", "compound_eye_extrinsics.yaml"))
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--min-labelled-features", type=int, default=4)
    ap.add_argument("--max-trans", type=float, default=0.12)
    ap.add_argument("--max-rot-deg", type=float, default=12.0)
    ap.add_argument("--min-samples", type=int, default=40)
    ap.add_argument("--max-fit-rel-res", type=float, default=0.5)
    ap.add_argument("--max-intercept", type=float, default=0.02)
    ap.add_argument("--outlier-rel", type=float, default=0.6)
    ap.add_argument("--outlier-abs", type=float, default=0.03)
    ap.add_argument("--cap", type=int, default=600, help="max feature slots per goal (default 600). Raise if you see '[multi] WARNING: ...cap=' messages.")
    ap.add_argument("--compress", action="store_true", default=True, help="gzip-compress the large label tensors")
    ap.add_argument("--no-compress", dest="compress", action="store_false")
    ap.add_argument("--store-secant", action="store_true",
                    help="also store L_secant (1.3 GB per scene). NOT needed for training: it is recomputable "
                         "from s, s* and delta and no loss reads it")
    ap.add_argument("--max-pair-trans", type=float, default=0.0,
                    help="if > 0: mark (goal, sample) pairs with |t| above this (m) invalid: the pair equation is first order")
    ap.add_argument("--max-pair-rot-deg", type=float, default=0.0,
                    help="if > 0: same for the rotation (deg)")
    ap.add_argument("--materialize-images", action="store_true",
                    help="COPY the images into the output file instead of a virtual dataset that points to the raw.h5 "
                         "files (needed if you move train_*.h5 to another machine / folder)")
    a = ap.parse_args()
    
    CAP = a.cap

    layout = layout_from_extrinsics_yaml(a.extrinsics)

    # Parse goal spec
    goals_spec = resolve_goal_spec(a.goal_spec, a.raws)
    G = len(goals_spec)
    print(f"[multi] {G} goals across {len(a.raws)} run(s):")
    for g, spec in enumerate(goals_spec):
        print(f"  goal {g}: run {spec['run_idx']} "
              f"{'orig' if spec['is_orig'] else 'sample ' + str(spec['sample_in_run'])}")

    tmpdir = tempfile.mkdtemp(prefix="multigoal_")
    tmp_base = tmpdir      # the loop uses tmp_base; alias it

    # ── Stream the merge: create the output, then per goal: build → append → delete
    out_path = a.out
    if os.path.exists(out_path):
        os.remove(out_path)
    out_f = h5py.File(out_path, "w")

    # Shared (identical across goals): images (virtual), pose_ce, pose_ee, run_of
    with h5py.File(a.raws[0], "r") as f0:
        pose_ce_arr = np.concatenate([np.asarray(h5py.File(p, "r")["pose_ce"][:])
                                        for p in a.raws], axis=0)
        # Build virtual images dataset using the run/index arrays from build_goal_raw_multi;
        # we'll re-derive them here from per-run image counts.
        per_run_N = []
        for p in a.raws:
            with h5py.File(p, "r") as fr:
                per_run_N.append(fr["images"].shape[0])
    N_total = sum(per_run_N)

    if a.materialize_images:
        dset = out_f.create_dataset("images", shape=(N_total, N_LENSES, 3, 96, 96), dtype=np.uint8,
                                    chunks=(1, N_LENSES, 3, 96, 96), compression="lzf")
        offset = 0
        for p, n in zip(a.raws, per_run_N):
            with h5py.File(p, "r") as fr:
                for a0 in range(0, n, 64):
                    b0 = min(n, a0 + 64)
                    dset[offset + a0: offset + b0] = fr["images"][a0:b0]
            offset += n
    else:
        lay = h5py.VirtualLayout(shape=(N_total, N_LENSES, 3, 96, 96), dtype=np.uint8)
        offset = 0
        for r, (p, n) in enumerate(zip(a.raws, per_run_N)):
            vs = h5py.VirtualSource(p, "images", shape=(n, N_LENSES, 3, 96, 96))
            lay[offset:offset + n] = vs
            offset += n
        out_f.create_virtual_dataset("images", lay)
        print("[multi] NOTE: 'images' is a VIRTUAL dataset pointing to the raw.h5 files: they must stay at the same "
              "paths (a missing source is read as ZEROS, silently). Use --materialize-images to make the file standalone.")
    out_f["pose_ce"] = pose_ce_arr

    # Extensible tensors; will be appended one goal at a time
    def make_ext(name, item_shape, dtype, compress):
        kw = dict(shape=(0,) + item_shape, maxshape=(None,) + item_shape,
                  dtype=dtype, chunks=True)
        if compress:
            kw["compression"] = "gzip"
            kw["compression_opts"] = 4
        out_f.create_dataset(name, **kw)

    # Per-goal tensors
    per_sample = [
        ("L_secant", (N_total, CAP, 2, 6), np.float32),
        ("delta",    (N_total, 6),         np.float32),
        ("delta_goal", (N_total, 6),       np.float32),
        ("s",        (N_total, CAP, 2),    np.float32),
        ("uv",       (N_total, CAP, 2),    np.float32),
        ("valid",    (N_total, CAP),       np.bool_),
        ("eye_idx",  (N_total, CAP),       np.int32),
    ]
    if not a.store_secant:
        per_sample = [t for t in per_sample if t[0] != "L_secant"]
    per_sample_names = [t[0] for t in per_sample]
    for name, shape, dtype in per_sample:
        make_ext(name, shape, dtype, a.compress)

    # Shared metadata that does not vary with the goal index
    out_f.create_dataset("pose_ee",
        data=np.concatenate([np.asarray(h5py.File(p, "r")["pose_ee"][:])
                             for p in a.raws], axis=0))
    run_of = np.concatenate([np.full(n, r, dtype=np.int32)
                              for r, n in enumerate(per_run_N)])
    out_f["run_of"] = run_of

    # Per-goal metadata
    make_ext("goal_images", (N_LENSES, 3, 96, 96), np.uint8, True)  # small
    make_ext("goal_pose_ce", (7,),  np.float64, False)
    make_ext("goal_pose_ee", (7,),  np.float64, False)
    make_ext("goal_uv",     (CAP, 2), np.float32, False)
    make_ext("goal_valid",  (CAP,),   np.bool_,   False)
    make_ext("goal_eye_idx",(CAP,),   np.int32,   False)
    make_ext("goal_s",      (CAP, 2), np.float32, False)      # s*  (desired features)
    make_ext("goal_L",      (CAP, 2, 6), np.float32, a.compress)   # fitted L* = matrix label of the goal side

    # ── Per-goal loop: build, extract, delete
    all_reports = []
    for g, spec in enumerate(goals_spec):
        print(f"\n[multi] ===== goal {g}/{G} =====")
        tmp_raw   = os.path.join(tmp_base, f"raw_g{g:02d}.h5")
        tmp_train = os.path.join(tmp_base, f"train_g{g:02d}.h5")

        try:
            goal = load_goal_from_run(spec, a.raws)
            goal["run_idx"] = spec["run_idx"]
            goal_feats = detect_goal_features(goal)
            build_goal_raw_multi(a.raws, goal, goal_feats, tmp_raw,
                                  cross=a.cross, cap=CAP)

            with h5py.File(tmp_raw, "r") as _f:
                _valid  = np.asarray(_f["feat_valid"][:])     # (N_total, cap) bool
                _run_of = np.asarray(_f["run_of"][:])
                _slot   = np.asarray(_f["feat_lens"][:])       # -1 where unassigned
                _n_slot = int((_slot >= 0).sum())
            for r in range(len(a.raws)):
                m = (_run_of == r)
                if m.any():
                    frac = _valid[m].sum() / max(1, _valid[m].size)
                    print(f"[multi] goal {g}: run {r}  valid_fraction={frac:.4f}  "
                          f"(N={int(m.sum())}, slots={_n_slot})")

            rep = build(tmp_raw, tmp_train, layout,
                         a.min_labelled_features,
                         report_path=tmp_train + ".report.json",
                         mirror=not a.no_mirror,
                         max_trans=a.max_trans, max_rot_deg=a.max_rot_deg,
                         min_samples=a.min_samples,
                         max_fit_rel_res=a.max_fit_rel_res,
                         max_intercept=a.max_intercept,
                         outlier_rel=a.outlier_rel, outlier_abs=a.outlier_abs)
            all_reports.append({"goal": g, "samples_kept": rep.get("samples_kept"), **rep.get("structure_check", {})})
            sc = rep.get("structure_check", {})
            if g == 0:
                print(f"[multi] goal {g} full report:\n"
                      f"{json.dumps(rep, indent=2, default=float)}")
            print(f"[multi] goal {g}: "
                  f"n_features={sc.get('n_features')}  "
                  f"rot_rel_err_median={sc.get('rot_rel_err_median', float('nan')):.4f}  "
                  f"trans_rel_err_median={sc.get('trans_rel_err_median', float('nan')):.4f}  "
                  f"implied_depth_m={sc.get('implied_depth_median_m', float('nan')):.3f}  "
                  f"frac_pos_depth={sc.get('fraction_positive_depth', float('nan')):.2f}  "
                  f"samples_kept={rep.get('samples_kept')}/{rep.get('num_samples')}")
                  
            keep_idx = np.asarray(rep["keep_indices"], dtype=np.int64)

            n_pairs = append_goal(out_f, tmp_train, keep_idx, N_total, per_sample_names, goal,
                                  a.max_pair_trans, a.max_pair_rot_deg)
            all_reports[-1]["pairs_with_labels"] = n_pairs
            print(f"[multi] goal {g}: {n_pairs} (goal, sample) pairs have >= 1 valid feature")

        finally:
            # Delete the per-goal temp files immediately. This is the crucial
            # change: peak usage is now one temp file, not 30.
            for p in (tmp_raw, tmp_train, tmp_train + ".report.json"):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError as e:
                        print(f"[multi] warning: could not delete {p}: {e}")
            out_f.flush()

    out_f.create_dataset("goal_spec", data=np.array(
        [f"{s['run_idx']}:{'orig' if s['is_orig'] else 'sample:' + str(s['sample_in_run'])}" for s in goals_spec],
        dtype=h5py.string_dtype()))
    out_f.close()
    with open(a.out + ".reports.json", "w") as fh:
        json.dump(all_reports, fh, indent=2, default=float)
    shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"\n[multi] wrote {a.out}")

    with h5py.File(a.out, "r") as f:
        for k in sorted(f.keys()):
            try:
                print(f"  {k:<20s} {f[k].shape}")
            except Exception:
                print(f"  {k:<20s} <error>")


if __name__ == "__main__":
    main()
