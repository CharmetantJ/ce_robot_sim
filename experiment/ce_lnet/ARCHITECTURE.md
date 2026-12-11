# CE-LNet — project architecture

Goal: learn, with a transformer inspired by Oh et al. 2023 (*Local Selective Vision Transformer for Depth Estimation Using a
Compound Eye Camera*), the **interaction matrices** `L_i` (2x6 per tracked feature) of a **19-lens hexagonal compound eye** (96x96 px lenses,
circular ROI), and plug them into the image-based visual servoing (IBVS) control law instead of the analytical `interactionMatrix(x,y,Z)*Ji`.

Status legend used below: **[core]** used by the default pipeline, **[optional]** useful but not needed, **[legacy]** left over from an earlier design.

---------------------------------------------------------------------------------------------------------------------------------

## 1. Folder layout

```
ce_ibvs_project/
├── README.md                          [core]     quick start (install, run, C++ patch)
├── ARCHITECTURE.md                    [core]     this document
├── requirements.txt                   [core]     torch, numpy<1.25, h5py, pyyaml, opencv (Python 3.8 / Ubuntu 20.04)
├── train.py                           [core]     training entry point
│
├── configs/
│   ├── compound_eye_extrinsics.yaml   [core]     YOUR lens extrinsics/intrinsics (19 lenses) - single source of truth for geometry
│   └── layout_19.npz                  [optional] the same layout pre-converted (train.py reads the YAML by default)
│
├── ce_ibvs/                           the Python package
│   ├── __init__.py                    [core]     empty on purpose: NumPy-only modules can be imported without PyTorch
│   │
│   │  -- pure NumPy / no ROS, no PyTorch ------------------------------------------------------------------------------
│   ├── config.py                      [core]     ModelConfig dataclass (hyper-parameters, stored in checkpoints)
│   ├── rotations.py                   [core]     quaternion / rpy / rotation-vector helpers, random rotations
│   ├── geometry.py                    [core]     EyeLayout, YAML loader, lens world poses, J_i, interaction_matrix_point,
│   │                                             pixel<->feature conversions, hex composite -> 19 eyes, scene visibility,
│   │                                             active-lens test   (+ [legacy] default_layout, mosaic_to_eyes, sphere_interaction_matrix)
│   ├── features.py                    [core]     detector JSON parsing, FeatureSlots (stable feature indices), IBVS velocity law
│   ├── labels.py                      [core]     labels from the POSITION DIFFERENCE (pair equation L*delta = -e), per-feature fit, QA
│   ├── labels_triangulation.py        [optional] reference labels by multi-view triangulation (not used by default)
│   │
│   │  -- needs h5py -----------------------------------------------------------------------------------------------------
│   ├── h5io.py                        [core]     H5Appender (grow-by-one datasets) and H5Writer (training-format writer)
│   ├── multigoal.py                   [core]     reader of the multi-goal files (one per scene): (goal, sample) pairs, splits, checks
│   ├── build_dataset.py               [core]     stage 2: raw.h5 -> train.h5 (+ report)
│   │
│   │  -- needs PyTorch ---------------------------------------------------------------------------------------------------
│   ├── model.py                       [core]     CompoundEyeLNet (eye CNN + local selective attention + per-feature head)
│   ├── losses.py                      [core]     secant / control / matrix losses
│   ├── dataset.py                     [core]     CompoundH5Dataset (single-goal train.h5), MultiGoalH5Dataset (multi-goal files), SyntheticCompoundDataset
│   └── inference.py                   [core]     LEstimator: checkpoint -> L, L* for one frame
│
├── scripts/
│   ├── collect_dataset.py             [core]     ROS: target + 500 random poses -> raw.h5 (then runs stage 2)
│   ├── build_labels.py                [core]     CLI of stage 2 (no ROS): raw.h5 -> train.h5
│   ├── materialize_images.py          [core]     make a multi-goal file standalone (copy the images it only links to) / verify it
│   ├── ros_L_node.py                  [core]     ROS: serves the network's L to the controller on /compound_eye/L_net
│   └── make_layout.py                 [optional] YAML -> layout .npz
│
└── tests/
    ├── synth_world.py                 [core]     shared synthetic world (random 3D points seen by the 19 lenses)
    ├── test_geometry.py               [core]     layout, L*J vs finite differences, hex mosaic, JSON parsing, control law   (NumPy)
    ├── test_helpers.py                [core]     rotations, scene visibility, active lenses, displacement convention        (NumPy)
    ├── test_labels.py                 [core]     displacement-based labels, fit, structure check, outlier removal            (NumPy)
    ├── test_multigoal.py              [core]     multi-goal reader: pairs, filters, run/scene splits, padding, error cases   (NumPy + h5py)
    ├── test_smoke.py                  [core]     model, losses, training on toy data                                         (PyTorch)
    └── test_labels_triangulation.py   [optional] tests of the optional reference module                                     (NumPy)
```

Not part of the project tree (your ROS workspace; the project talks to them through topics and the YAML):

| external item | role for this project |
|---|---|
| `compound_eye.xacro` | Gazebo model: 19 cameras `ommatidium_<i>_link`, 96x96, FOV 0.6139 rad, 10 Hz. Its lens rotations are the ones in the YAML |
| `compound_eye_controller.cpp` | analytical IBVS controller = the baseline to compare with; its conventions (mirror, `P3` axis permutation, `Ji`) are mirrored in `geometry.py`. A small patch lets it read `/compound_eye/L_net` |
| compositor node | publishes `/compound_eye/composite_image` (hex composite, pitch 129 px, 96 px cells) |
| `feature_detector_node` | consumes `/compound_eye/subimages`, replies on `/compound_eye/features` (current + desired points per lens) |
| MoveIt (`manipulator`, `tool0`), TF, Gazebo | motion and ground-truth poses for the collector |

---------------------------------------------------------------------------------------------------------------------------------

## 2. Layers and dependencies

Arrows read "imports". Nothing in the lower layers imports from the upper ones, so each layer can be used (and tested) alone.

```
 entry points   train.py        scripts/collect_dataset.py   scripts/build_labels.py     scripts/ros_L_node.py
                   |                 |        |        |            |                       |        |
                   |                 |        |        +------------+--> build_dataset      |        |
 torch layer       |                 |        |                          |   |               |        |
   dataset.py  model.py  losses.py   |        |                          |   |          inference.py  |
        \         |                  |        |                          |   |          /    |    \   |
         \        |                  v        v                          v   v         v     |     v  v
 numpy / h5py       config.py     features.py  rotations.py   h5io.py   labels.py  ------ geometry.py
 layer                              (FeatureSlots,            (H5Appender,   |                ^
                                     parse_reply,              H5Writer)     +-> rotations.py |
                                     ibvs_velocity)                                          (labels_triangulation.py [optional]
                                                                                              imports geometry, labels, rotations)
```

Which environment each piece needs:

| piece | ROS Noetic | PyTorch | h5py | typical machine |
|---|:-:|:-:|:-:|---|
| `scripts/collect_dataset.py` | yes (rospy, tf2, moveit, cv_bridge) | no | yes | Ubuntu VM with the simulation |
| `scripts/build_labels.py`, `build_dataset.py`, `labels.py` | no | no | yes | anywhere |
| `train.py`, `model.py`, `losses.py`, `dataset.py` | no | yes | yes | PC with a GPU / Colab |
| `inference.py`, `scripts/ros_L_node.py` | yes (node) | yes | no | Ubuntu VM (loads `best.pt`) |
| `geometry.py`, `features.py`, `rotations.py`, `config.py` | no | no (PyTorch only lazily in `circular_mask`) | no | anywhere (`pyyaml` for the YAML loader) |

---------------------------------------------------------------------------------------------------------------------------------

## 3. The pipeline, stage by stage

```
 Gazebo + MoveIt + compositor + feature_detector_node  (controller stopped)
        |
        |  STAGE 1  scripts/collect_dataset.py                       (ROS, needs hours)
        v
   target pose  ->  desired frame sent to the detector  ->  sample 0 (target as "current")
   500 x:  random CE pose around the target  --(scene centre inside >= 1 lens ROI?)-->  MoveIt  ->  settle  ->  composite
           -> detector (features per lens)  ->  TF poses (tool0, CE)                                        writes -->  raw.h5
        |
        |  STAGE 2  scripts/build_labels.py  (= ce_ibvs/build_dataset.py)       (no ROS, seconds)
        v
   per sample: delta = motion current -> target, delta_goal = target -> current   (controller math frame)
   per feature: fit  -e_t = L_j delta_t + b_j  over small displacements  -> removes wrong matches, gives goal_L, QA report
        |                                                                                          writes -->  train.h5 + report.json
        |  TRAINING  train.py                                                    (PyTorch, GPU recommended)
        v
   CompoundEyeLNet  <--  secant loss (L delta + e = 0),  control loss (-L^+ e = delta),  matrix loss on goal_L        writes --> best.pt
        |
        |  DEPLOYMENT  inference.py / scripts/ros_L_node.py                       (VM)
        v
   /compound_eye/L_net  (JSON: stamp, L, L_star per feature)   ->   patched compound_eye_controller.cpp  ->  v = -lambda DLS(L) e
```

### 3.1 Stage 1 — `scripts/collect_dataset.py`
Speaks to your detector exactly like the C++ controller does (`/compound_eye/subimages`, `is_desired` flag, reply matched by `stamp`).
Key internals: `Collector.candidate()` (random pose, log-uniform radius/angle), `sees_scene()` (uses `geometry.lenses_seeing_point`),
`go()` (MoveIt), `wait_composite()` (stable frame after the settle time), `capture()` (composite -> eyes -> detector -> `FeatureSlots.fill`),
`write()` (HDF5, flushed per sample, `~resume` supported). Output folder: `raw.h5`, `desired_frame.png`, `config.json`, then `train.h5` and `train.h5.report.json`.

### 3.2 Stage 2 — `labels.py` + `build_dataset.py`
No 3D reconstruction. For a sample with displacement `delta` and errors `e_i = s_i - s*_i`:
`L_i delta = -e_i` (pair equation; its minimum-norm solution `L_secant = -e delta^T/|delta|^2` is stored for reference and reproduces `-L^+ e = delta`).
`fit_secant_per_feature` regresses `L_j` for each feature slot from all small-displacement pairs; it rejects wrong desired points (intercept), bad tracks
(outliers) and provides `goal_L`. `qa_structure` compares the fit with the analytic rotation columns (depth independent) = convention check.

### 3.3 Training — `train.py`
Layout from the YAML (`--layout-yaml`, default `configs/...`), data from `train.h5` (`--data`) or toy data (`--synthetic`); validation split by goal;
AdamW + cosine schedule + warm-up, optional AMP; saves `best.pt` / `last.pt` / `log.csv`. The checkpoint holds `model`, `opt`, `epoch`, `best`, `config`, `layout`, `args`
(self-contained: inference needs nothing else).

### 3.4 Deployment — `inference.py`, `ros_L_node.py`
`LEstimator.set_goal_images(...)` then `estimate(eyes, feats)` -> `{"L": (M,2,6), "L_star": (M,2,6)}` in the compound-eye frame. The node listens to the same topics as the
controller and publishes `/compound_eye/L_net` with the stamp of the features message and the feature order of `buildIBVSSystem()`.

---------------------------------------------------------------------------------------------------------------------------------

## 4. Network architecture (`ce_ibvs/model.py`)

```
 current eyes (B,19,3,96,96) --> [resize to eye_res, circular ROI mask] --> EyeEncoder (shared CNN, 4 convs + GroupNorm)
                                                                               |-- token (B,19,D)  + pos_mlp(lens direction, position)
                                                                               '-- feature map (B,19,C,h,w)  (for local patches)
 token --> depth x Block[ LocalSelectiveAttention (k nearest lenses by direction cosine, + relative-direction bias,
                                                   + Eye Selection: top-n_e learned coefficients per lens/head)  + MLP ]
 per feature i (current side):
     query = MLP[ s_i, s*_i, s_i - s*_i, direction of its lens, patch sampled at its pixel position (uv) ] + token(its lens) + mode embedding
     query --> head_depth x CrossLayer( attends to the k neighbour-lens tokens of its lens )  --> Linear --> L_lens_i (2x6, normalised)
     L_i = (L_lens_i * l_scale) @ J_lens                      J_lens = blkdiag(R^T, R^T) of the lens, from the YAML
 goal side (if predict_desired): same backbone/head on the goal eyes, roles of s and s* swapped, mode = 1  ->  L*_i
```
Design choices: the network predicts `L` in each lens's own frame and the known `J_lens` maps it to the compound-eye frame (it never learns lens orientations);
features are processed independently (output is permutation-equivariant, any number of features); the model is small (~1M parameters at the defaults).

`ModelConfig` defaults for your eye: `feat_dim=2`, `eye_res=96`, `k_neighbors=7`, `n_select=4`, `embed_dim=128`, `depth=4`, `heads=4`, `predict_desired=True`.

---------------------------------------------------------------------------------------------------------------------------------

## 5. Data formats

### 5.1 `raw.h5` (stage 1 output; T = 1 + 500 samples, M = number of feature slots)
| key | shape | meaning |
|---|---|---|
| `images` | (T,19,3,96,96) uint8 | eye images cropped from the composite (BGR) |
| `feat_uv`, `feat_valid`, `feat_quality` | (T,M,2) px, (T,M), (T,M) | tracked points (NaN if lost), flags, detector quality |
| `pose_ee`, `pose_ce` | (T,7) | `tool0` / `compound_eye_base_link` in `world`: x,y,z,qx,qy,qz,qw |
| `stamp`, `is_target` | (T,) | capture time, sample 0 flag |
| `goal_images` | (1,19,3,96,96) | desired eyes |
| `goal_uv`, `feat_lens`, `feat_k` | (M,2), (M,), (M,) | desired points and slot definition (lens, k) |
| `goal_pose_ee`, `goal_pose_ce`, `scene_center` | (7,), (7,), (3,) | target poses, scene centre |

### 5.2 `train.h5` (stage 2 output, read by `CompoundH5Dataset`)
| key | shape | meaning |
|---|---|---|
| `images` | (T,19,3,96,96) | as above |
| `s`, `uv`, `eye_idx`, `valid` | (T,M,2), (T,M,2), (T,M), (T,M) | features in controller convention, position in the lens, lens index, trusted-slot mask |
| `delta`, `delta_goal` | (T,6) | motion current->target / target->current (controller math frame) |
| `L_secant` | (T,M,2,6) | minimum-norm pair solution (reference only, not a regression target) |
| `goal_index`, `pose_ce` | (T,), (T,7) | goal of each sample, pose |
| `goal_images`, `goal_s`, `goal_uv`, `goal_eye_idx` | (G,...) | desired side |
| `goal_L`, `goal_valid` | (G,M,2,6), (G,M) | fitted L at the target = matrix label of `L*` |
| attrs | | `num_eyes`, `res`, `max_features`, `feat_dim`, `l_scale_hint` |
There is deliberately **no per-sample `L`** in this dataset. (`SyntheticCompoundDataset` and `H5Writer` can still carry `L`/`goal_L` for matrix supervision.)


### 5.2b Multi-goal files (one per scene; built by `build_labels_multi_fixed.py`, read by `multigoal.py`)
N = pooled samples of the scene's runs, G = goals (original targets + chosen samples), CAP = feature slots.
| key | shape | meaning |
|---|---|---|
| `images`, `pose_ce`, `pose_ee`, `run_of` | (N,19,3,96,96), (N,7), (N,7), (N,) | shared by all goals (`images` must be real, see `materialize_images.py`) |
| `delta`, `delta_goal` | (G,N,6) | displacement sample -> goal and goal -> sample |
| `s`, `uv`, `valid`, `eye_idx` | (G,N,CAP,2), (G,N,CAP,2), (G,N,CAP), (G,N,CAP) | features of sample n tracked FROM goal g |
| `goal_images`, `goal_uv`, `goal_s`, `goal_valid`, `goal_eye_idx`, `goal_L`, `goal_spec` | (G,...) | desired side, fitted L*, `"run:orig"` / `"run:sample:i"` |
A training example is a PAIR (g, n); only pairs with enough valid features and a usable displacement are used (`MultiGoalH5Dataset`).
Because a goal is itself a sample, **splits are made by scene (one file per scene) or by run, never by goal**: `train.py --data s1 s2 s3 --val-scenes 2`
or, with a single file, `--val-runs`.

### 5.3 Checkpoint (`best.pt`) — `{model, opt, epoch, best, config, layout, args}`

### 5.4 ROS messages
| topic | type | content |
|---|---|---|
| `/compound_eye/composite_image` | `sensor_msgs/Image` | hex composite (BGR8) |
| `/compound_eye/subimages` | `std_msgs/String` JSON | `{stamp, is_desired, lenses:[{lens_idx, image_b64}]}` (published by the controller or by the collector) |
| `/compound_eye/features` | `std_msgs/String` JSON | per lens: `features_current`, `features_desired`, `valid`, `features_quality` |
| `/compound_eye/L_net` | `std_msgs/String` JSON | `{stamp, n, L:[[12 floats]xM], L_star:[...]}` (row = 2x6 block, row-major, CE frame) |

---------------------------------------------------------------------------------------------------------------------------------

## 6. Conventions that must not drift (all defined in `geometry.py`, mirroring the C++ controller)

* **Lens order** = order of `extrinsics` in the YAML = index of axis 1 of every image tensor = `eye_idx`.
* **Frames**: TF/physical axes have x forward; the controller's "math" frame is `P3 @ physical`, `(x,y,z) -> (y,z,x)`. `R_i = P3 R_phys P3^T` (stored in `EyeLayout.rotations`).
* **Feature** `s = ((u-cx)/fx, (v-cy)/fy)`, negated when the sub-images are mirrored (`MIRROR_LENS_IMAGE`); `uv = ((u-cx)/cx, (v-cy)/cy)` in the received image.
* **Matrix**: `L_lens = [[-1/Z,0,x/Z,xy,-(1+x^2),y],[0,-1/Z,y/Z,1+y^2,-xy,-x]]`, `L_CE = L_lens @ J_lens`, `J_lens = blkdiag(R^T,R^T)`.
* **Displacement** `delta = (R_c^T (p_g - p_c), rotvec(R_c^T R_g))` mapped with `P3`; pair equation `L delta = -e`, `e = s - s*`.
* **Intrinsics**: one value for the controller, the labels and the node (the YAML `fx = 151.435`; the C++ `CAM_FU` is 151.23 — make them equal).

---------------------------------------------------------------------------------------------------------------------------------

## 7. Which test covers what

| test file | covers | runs without |
|---|---|---|
| `test_geometry.py` | 19-lens layout, hex neighbours, `L*J` vs finite differences, hex mosaic round-trip, feature/JSON conversion, control law | PyTorch, ROS |
| `test_helpers.py` | rotation conversions, scene visibility, active-lens fraction, displacement convention (`P3`) | PyTorch, ROS |
| `test_labels.py` | pair equation / minimum-norm matrix, per-feature fit vs true Jacobian, structure check (detects a wrong frame), outlier and wrong-goal removal | PyTorch, ROS |
| `test_multigoal.py` | multi-goal reader: pair selection, distance filters, leak-free run split, scene padding/offsets, derived `s*`, error cases (empty goals, zero images), pickling | PyTorch, ROS |
| `test_smoke.py` | model shapes, backward, permutation equivariance, `J` application, learning on toy data, pair-equation losses, training from displacement supervision only | needs PyTorch |
| `test_labels_triangulation.py` | the optional reference module | PyTorch, ROS |

Verification status: all NumPy tests pass, and stage 2 was run end to end against an in-memory `h5py` stand-in. **Not yet executed**: `model.py`, `losses.py`, `train.py`,
`inference.py` (no PyTorch in the authoring sandbox), and `collect_dataset.py` / `ros_L_node.py` (need ROS, Gazebo, MoveIt). Run `tests/test_smoke.py` first on your machine.

---------------------------------------------------------------------------------------------------------------------------------

## 8. What is optional or legacy (safe to ignore or delete)

| item | status | note |
|---|---|---|
| `ce_ibvs/labels_triangulation.py`, `tests/test_labels_triangulation.py` | optional | triangulation-based reference labels; nothing else imports them |
| `scripts/make_layout.py`, `configs/layout_19.npz` | optional | only if you prefer `--layout layout_19.npz` over the YAML |
| `geometry.default_layout`, `EyeLayout.grid_rc / num_layers` | legacy | the paper's square 441-eye layout; reachable only through `train.py --paper-layout` (no lens rotations there) |
| `geometry.mosaic_to_eyes`, `geometry.sphere_interaction_matrix` | legacy | not used anywhere now |

---------------------------------------------------------------------------------------------------------------------------------

## 9. Typical workflow

```bash
# 0. setup (Ubuntu 20.04 VM)
python3 -m venv --system-site-packages venv && source venv/bin/activate && pip install -r requirements.txt
python tests/test_geometry.py && python tests/test_helpers.py && python tests/test_labels.py && python tests/test_smoke.py

# 1. collect (Gazebo + MoveIt + compositor + feature detector running, controller stopped)
python3 scripts/collect_dataset.py _scene_center:="[x, y, z]" _output_dir:=$HOME/ce_dataset/run1   # -> raw.h5, train.h5, report
# (re-label only:  python3 scripts/build_labels.py --raw .../raw.h5 --out .../train.h5)  -> read train.h5.report.json: structure_check

# 2. train (PC with GPU / Colab)
python train.py --data $HOME/ce_dataset/run1/train.h5 --amp --out runs/exp1

# 3. deploy (VM)
python3 scripts/ros_L_node.py _checkpoint:=runs/exp1/best.pt _publish_twist:=true      # + patched C++ controller reads /compound_eye/L_net
```
