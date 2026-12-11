# CE-LNet for the 19-lens hexagonal compound eye

Network input: 19 eye images (96x96, circular ROI), current features `s`, desired features `s*`, the lens
(`eye_idx`) and position (`uv`) of every feature, + the desired images.
Output: one free-form 2x6 interaction block per feature, in the **compound-eye frame**, i.e. a drop-in
replacement for `interactionMatrix(x,y,Z) * Ji` in `compound_eye_controller.cpp` (no depth needed).

Design: the head predicts L in each lens's own frame; the known `J_i = blkdiag(R_i^T, R_i^T)` of that
lens (from the YAML) maps it to the CE frame, exactly as the controller does. The network therefore never
has to learn lens orientations.

## Files
| file | role |
|---|---|
| `configs/compound_eye_extrinsics.yaml`, `layout_19.npz` | your lens extrinsics / intrinsics (copy of your YAML) and its `.npz` version |
| `ce_ibvs/geometry.py` | layout from the YAML, hex composite -> 19 eye tensor, `interactionMatrix`, `J_i`, pixel -> feature conversions (same maths as the C++) |
| `ce_ibvs/features.py` | parser of `/compound_eye/features` JSON + the controller's damped least-squares law (NumPy only) |
| `ce_ibvs/model.py`, `losses.py`, `config.py` | network, losses, hyper-parameters |
| `ce_ibvs/dataset.py` | HDF5 writer/reader (format in the file header) + synthetic generator following your conventions |
| `ce_ibvs/inference.py` | `LEstimator` to use a checkpoint |
| `train.py` | training |
| `scripts/collect_dataset.py` | **ROS collector** (stage 1): target + 500 random poses -> `raw.h5` (+ calls stage 2) |
| `scripts/build_labels.py`, `ce_ibvs/build_dataset.py`, `labels.py` | **stage 2**: labels from the POSITION DIFFERENCE of each sample and the target -> `train.h5` + QA report (no ROS, no PyTorch) |
| `ce_ibvs/labels_triangulation.py` | OPTIONAL reference only (multi-view triangulation); not used by the default pipeline |
| `ce_ibvs/rotations.py`, `h5io.py` | rotation helpers, HDF5 writers (torch-free, used by the collector) |
| `scripts/ros_L_node.py` | ROS node: composite + features JSON -> `/compound_eye/L_net` JSON |
| `scripts/make_layout.py` | YAML -> npz |
| `tests/test_geometry.py`, `test_helpers.py`, `test_labels.py` (NumPy), `test_smoke.py` (PyTorch), `test_labels_triangulation.py` (optional reference); see `ARCHITECTURE.md` | tests |

## Setup (Ubuntu 20.04 / ROS Noetic / Python 3.8)
```bash
python3 -m venv --system-site-packages venv && source venv/bin/activate
pip install -r requirements.txt
python tests/test_geometry.py && python tests/test_helpers.py && python tests/test_labels.py && python tests/test_smoke.py   # every line must print "ok"
python train.py --synthetic --eye-res 32 --epochs 5 --batch-size 16 --workers 0 --out runs/synth
```

## Conventions you must keep in the data (they are the ones of your C++ code)
* features `s = ((u-cx)/fx, (v-cy)/fy)` **negated** when `MIRROR_LENS_IMAGE` (use `pixel_to_feature`);
* `uv = ((u-cx)/cx, (v-cy)/cy)` of the *received* (mirrored) sub-image (use `pixel_to_uv`);
* eye order = YAML `idx` order; eye tensors from the composite with `hex_mosaic_to_eyes` (BGR, as cv_bridge BGR8);
* ground-truth `L` = analytical block with the TRUE depth `Z` of the feature: `interaction_matrix_point(x,y,Z) @ J_i`
  (`lens_velocity_jacobian`) -- the same two lines as the controller, so labels follow its frame convention;
* `intrinsics`: the YAML gives fx = 151.435 but `CAM_FU` in the C++ is 151.23 (0.14 % different).
  Use ONE value in the controller, the labels and the node (the YAML one is consistent with the xacro FOV 0.6139).

## Collecting the dataset (2 stages)
Start Gazebo + MoveIt + the compositor + `feature_detector_node`. **Stop `compound_eye_controller`** (the collector
publishes to `/compound_eye/subimages` itself, with the same handshake).
```bash
# stage 1 (ROS): target + 500 random poses  ->  raw.h5   (then stage 2 runs automatically)
python3 scripts/collect_dataset.py _scene_center:="[0.0, 1.4, 1.2]" \
        _initial_position:="[-0.1, 0.9, 1.2]" _initial_rpy:="[2.356, 0.0, 3.1416]" _output_dir:=$HOME/ce_dataset/run1
# stage 2 alone (no ROS), e.g. to re-label with other thresholds:
python3 scripts/build_labels.py --raw $HOME/ce_dataset/run1/raw.h5 --out $HOME/ce_dataset/run1/train.h5
```
All parameters are documented at the top of `collect_dataset.py` (ranges of the random poses, FOV margin, settle time...).
It writes `desired_frame.png` (reusable as the controller's `desired_image_path`) and can be resumed with `_resume:=true`.

Labels (stage 2) come from the POSITION DIFFERENCE between each sample and the target, with no 3D reconstruction.
With `delta` = motion current -> target (6-DoF, current CE frame, controller math frame) and `e_i = s_i - s*_i`:

    L_i delta = -e_i                      (pair equation, 2 equations per feature)
    L_i = -e_i delta^T / |delta|^2        (its minimum-norm solution = "the optimal L from the two positions";  -L^+ e = delta exactly)

* The minimum-norm matrix is rank 1 (about 1/6 of the true Jacobian), so it is stored (`L_secant`) but NOT used as a regression
  target. Training uses the equation itself: `secant_loss` (residual of `L delta + e = 0`) and `ctrl_loss` (`-L^+ e = delta`).
* At the goal the same holds with the motion target -> current: `L* delta_goal = +e`.
* For the goal side the full-rank least-squares fit over ALL pose pairs of each feature is stored as `goal_L`
  (`-e_t = L_j delta_t + b_j` on the small displacements, with MAD outlier trimming) and used as a matrix label for `L*`.
* The same fit removes wrong matches: features whose constant error `|b_j|` is large (wrong desired point), whose residual is
  large, or observations that disagree with their own fit.
* `structure_check` in the report compares the fitted L with the analytic form. The ROTATION columns do not depend on depth, so
  `rot_rel_err_median ~ 0.0x` means frames/signs/mirror are consistent (a frame mistake gives > 0.5); `implied_depth_median_m` must be
  plausible. Read it before training.

Limits: the relation is first order (large displacements give the "secant" L along the path); one pair gives 2 equations for
12 unknowns, so the network resolves L only through the many samples sharing a feature / scene -> expect less precision than
with depth-based labels, and keep the analytical IBVS as the reference.

Writing the training format by hand (other data sources) is still possible with `ce_ibvs.h5io.H5Writer` (format in `ce_ibvs/dataset.py`).

## Train / use
```bash
python train.py --data $HOME/ce_dataset/run1/train.h5 --amp --out runs/exp1     # --secant-weight / --vel-weight / --matrix-weight        # defaults: 19-lens YAML, d=2, k=7, n_select=4, 96 px
python scripts/ros_L_node.py _checkpoint:=runs/exp1/best.pt _publish_twist:=true
```
Ablations worth running: `--k 19 --n-select 0` (global attention), `--n-select 0`, `--no-desired`.

## Training on multi-goal files (several goals per scene)
`build_labels_multi_fixed.py` (put it in `scripts/`; it needs your `ce_ibvs/tracking.py`) writes ONE file per scene whose layout is
`(goal, sample, ...)`. Make the files standalone before moving them (`python3 scripts/materialize_images.py <files>`), then:
```bash
python train.py --data s1.h5 s2.h5 s3.h5 --val-scenes 2 --amp --batch-size 16 --workers 2 --out runs/exp1
#   train on scenes 1-2, validate on scene 3 (default: the last file). One file only: --val-runs 2 (held-out RUN of the same scene).
#   optional: --min-valid-features 4  --max-pair-trans 0.25  --max-pair-rot-deg 25   (drop far pairs, the pair equation is first order)
```
One epoch = every kept (goal, sample) pair, i.e. tens of thousands of highly redundant examples: try `--epochs 10` first.
Never split by goal (a goal is also a sample: images would leak into validation).

## Plugging it into the C++ controller (small patch in `buildIBVSSystem`)
1. Subscribe to `/compound_eye/L_net` (std_msgs/String) like the other JSON topics and keep the latest parsed JSON.
2. After `waitForPerception`, wait until its `"stamp"` equals the features' stamp and `"n"` equals `totalFeatures`.
3. In the per-feature loop keep a counter `fi` (incremented for every feature that passes the `valid` and
   `isfinite` checks, i.e. exactly my parser's order) and replace
   `L_i = interactionMatrix(x, y, Z); L_i = L_i * Ji;` by
   `for r<2, c<6: L_i(r,c) = netL["L"][fi][r*6+c].asDouble();` (keep the old two lines as fallback), then `++fi`.
   The quality weights, stacking, damped pseudo-inverse and everything else stay untouched.
