#!/usr/bin/env python3
"""Stage 2: raw.h5 -> train.h5 (labels from the POSITION DIFFERENCE of each sample and the target).  No ROS, no PyTorch.

    python scripts/build_labels.py --raw ~/ce_dataset/run1/raw.h5 --out ~/ce_dataset/run1/train.h5

Prints a QA report; READ IT before training. The key block is `structure_check`: L is regressed per feature from all the
(displacement, feature-error) pairs and compared with the analytic form. Its ROTATION columns do not depend on depth, so
  rot_rel_err_median  ~ 0.0x  -> frames / signs / mirror conventions are consistent   (a wrong frame gives > 0.5)
  implied_depth_median_m      -> plausible scene depth;  fraction_positive_depth ~ 1
Also: features_kept / labelled_obs / outlier_obs_removed (wrong matches are removed with the per-feature fit).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ce_ibvs.build_dataset import build  # noqa: E402
from ce_ibvs.geometry import layout_from_extrinsics_yaml  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extrinsics", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs",
                                                         "compound_eye_extrinsics.yaml"))
    ap.add_argument("--no-mirror", action="store_true", help="set if MIRROR_LENS_IMAGE is false in your controller")
    ap.add_argument("--max-trans", type=float, default=0.12, help="first-order regime for the per-feature fit: |t| <= (m)")
    ap.add_argument("--max-rot-deg", type=float, default=12.0, help="... and |w| <= (deg)")
    ap.add_argument("--min-samples", type=int, default=40, help="min samples to fit a feature")
    ap.add_argument("--max-fit-rel-res", type=float, default=0.5, help="drop features whose fit residual (relative to e) is larger")
    ap.add_argument("--max-intercept", type=float, default=0.02, help="drop features with a constant error larger than this (wrong desired point)")
    ap.add_argument("--outlier-rel", type=float, default=0.6)
    ap.add_argument("--outlier-abs", type=float, default=0.03)
    ap.add_argument("--min-labelled-features", type=int, default=4, help="drop samples with fewer labelled features")
    a = ap.parse_args()
    rep = build(a.raw, a.out, layout_from_extrinsics_yaml(a.extrinsics), a.min_labelled_features, a.out + ".report.json",
                mirror=not a.no_mirror, max_trans=a.max_trans, max_rot_deg=a.max_rot_deg, min_samples=a.min_samples,
                max_fit_rel_res=a.max_fit_rel_res, max_intercept=a.max_intercept, outlier_rel=a.outlier_rel,
                outlier_abs=a.outlier_abs)
    print(json.dumps(rep, indent=2, default=float))
