#!/usr/bin/env python3
"""
test_feature_detector_match.py
================================
Standalone test harness that exercises the SAME feature extraction /
tracking / ORB-fallback logic used in feature_detector_node.py, but
without ROS — it runs on two static images given by file path:

    desired_image_path -> plays the role of the "desired" frame
    current_image_path -> plays the role of a "current" frame

Pipeline:
  1. preprocess_gray()      (CLAHE local contrast enhancement)
  2. detect_features()      (Shi-Tomasi + circular mask + texture filter)
  3. compute_descriptors()  (ORB on the detected points, WITH explicit
                              index mapping since ORB can silently drop
                              keypoints it can't compute a descriptor for)
  4. track_lk()             (LK optical flow desired -> current, WITH
                              forward-backward consistency check AND
                              grayscale NCC AND color-based patch
                              verification)
  5. ORB re-acquisition fallback with:
       - Lowe ratio test
       - spatial displacement gate
       - mutual (symmetric) cross-check matching
       - correct index mapping (fixes the 19-vs-20 descriptor bug)
  6. Motion-consistency (RANSAC-like) filter: rejects any valid point
     (LK or fallback) whose displacement vector deviates too much from
     the consensus (median) displacement of all other valid points.
     This catches individually-plausible-but-wrong fallback matches
     that don't move the way the rest of the rigid scene moves.
  7. Slot-aligned output construction (same as BUILD OUTPUT block)

USAGE:
    python3 test_feature_detector_match.py <lens_id>

Reads:
    per_lens_images/tmp_desir_lowres/compound_eye_lens_<lens_id>.png   (desired)
    per_lens_images/tmp_init_lowres/compound_eye_lens_<lens_id>.png    (current)
"""

import sys
from pathlib import Path
import time
import cv2
import numpy as np

# ============================================================
# PARAMETERS (identical to feature_detector_node.py)
# ============================================================
MAX_FEATURES  = 50
QUALITY_LEVEL = 0.01
MIN_DISTANCE  = 5

TEXTURE_WINDOW_SIZE = 7
MIN_TEXTURE_STD = 5.0

_FEATURE_MASK_RADIUS = 38
_CELL_SIZE = 96

LK_WIN_SIZE   = (15, 15)
LK_MAX_LEVEL  = 3
LK_MAX_ITER   = 30
LK_EPSILON    = 0.01
LK_FB_THRESH  = 6.0   # forward-backward consistency threshold, in pixels

LK_CRITERIA = (
    cv2.TERM_CRITERIA_EPS |
    cv2.TERM_CRITERIA_COUNT,
    LK_MAX_ITER,
    LK_EPSILON
)

RATIO_TEST_THRESH = 0.6
FALLBACK_TRIGGER_FRACTION = 0.7
ORB_FALLBACK_DISPLACEMENT_SCALE = 3.0

# ---- Patch verification thresholds (grayscale NCC + color) ----
NCC_PATCH_HALF   = 6      # patch half-size in pixels for NCC check
NCC_THRESH       = 0.3    # grayscale shape-similarity threshold
COLOR_PATCH_HALF = 6      # patch half-size in pixels for color check
COLOR_DIFF_THRESH = 80.0  # max allowed mean-BGR distance between patches

# ---- Motion-consistency (RANSAC-like) filter ----
MOTION_CONSISTENCY_MAX_DEV = 12.0   # pixels; tune this to taste
MOTION_CONSISTENCY_MIN_POINTS = 3  # need at least this many valid points
                                    # to trust a median-motion estimate

# ---- Grayscale preprocessing for feature detection/description ----
# CLAHE improves local contrast while limiting noise amplification.  The
# preprocessed grayscale image is used by Shi-Tomasi, LK, and ORB; the
# original BGR image is retained for the existing color-patch verification
# and for visualization.
PREPROCESS_CLIP_LIMIT = 2.0
PREPROCESS_TILE_GRID_SIZE = (4, 4)
g_clahe = cv2.createCLAHE(
    clipLimit=PREPROCESS_CLIP_LIMIT,
    tileGridSize=PREPROCESS_TILE_GRID_SIZE
)

g_orb = cv2.ORB_create(nfeatures=MAX_FEATURES, patchSize=31, edgeThreshold=15)
g_bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


# ============================================================
# CIRCULAR FEATURE MASK (identical to node)
# ============================================================

_feature_mask = np.zeros((_CELL_SIZE, _CELL_SIZE), dtype=np.uint8)
cv2.circle(
    _feature_mask,
    (_CELL_SIZE // 2, _CELL_SIZE // 2),
    _FEATURE_MASK_RADIUS,
    255,
    -1
)


# ============================================================
# TEXTURE CHECK (identical to node)
# ============================================================

def feature_has_texture(gray, pt, window_size=TEXTURE_WINDOW_SIZE,
                         min_std=MIN_TEXTURE_STD):
    x = int(round(pt[0, 0]))
    y = int(round(pt[0, 1]))
    half = window_size // 2

    x1 = max(0, x - half)
    x2 = min(gray.shape[1], x + half + 1)
    y1 = max(0, y - half)
    y2 = min(gray.shape[0], y + half + 1)

    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return False

    return np.std(patch) >= min_std


# ============================================================
# FEATURE DETECTION (identical to node)
# ============================================================

def detect_features(gray):
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=3,
        mask=_feature_mask
    )

    if pts is None:
        return np.zeros((0, 1, 2), dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        20,
        0.01
    )
    pts = cv2.cornerSubPix(gray, pts, (3, 3), (-1, -1), criteria)

    cx = _CELL_SIZE / 2.0
    cy = _CELL_SIZE / 2.0

    circular_pts = []
    for pt in pts:
        x, y = pt[0, 0], pt[0, 1]
        distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        if distance <= _FEATURE_MASK_RADIUS:
            circular_pts.append(pt)

    if len(circular_pts) == 0:
        return np.zeros((0, 1, 2), dtype=np.float32)

    circular_pts = np.array(circular_pts, dtype=np.float32).reshape(-1, 1, 2)

    texture_pts = []
    for pt in circular_pts:
        if feature_has_texture(gray, pt, TEXTURE_WINDOW_SIZE, MIN_TEXTURE_STD):
            texture_pts.append(pt)

    if len(texture_pts) == 0:
        return np.zeros((0, 1, 2), dtype=np.float32)

    return np.array(texture_pts, dtype=np.float32).reshape(-1, 1, 2)


# ============================================================
# ORB DESCRIPTOR HELPER
# ============================================================
# IMPORTANT: cv2.ORB.compute() can silently DROP keypoints it cannot
# compute a descriptor for (too close to border given patchSize, etc).
# This means descriptors[] and the ORIGINAL pts[] array can go out of
# sync (this is exactly the 19-vs-20 bug you hit). We fix this by
# matching each returned KeyPoint back to its original index via
# coordinates, and returning that explicit index mapping.

def compute_descriptors(gray, pts):
    """
    Returns:
        keypoints_out : list of cv2.KeyPoint that survived descriptor computation
        descriptors   : Nx32 uint8 array (or None)
        kept_indices  : int32 array of length N, kept_indices[i] is the index
                        into the ORIGINAL `pts` array that descriptors[i]
                        corresponds to.
    """
    if pts is None or len(pts) == 0:
        #return [], None, np.array([], dtype=np.int32)
        return [], None, np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    keypoints_in = [
        cv2.KeyPoint(x=float(pt[0, 0]), y=float(pt[0, 1]), size=20)
        for pt in pts
    ]

    keypoints_out, descriptors = g_orb.compute(gray, keypoints_in)

    if descriptors is None or len(keypoints_out) == 0:
        #return [], None, np.array([], dtype=np.int32)
        return [], None, np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    # Shi-Tomasi quality map; sample it at each ORB-returned keypoint.
    quality_map = cv2.cornerMinEigenVal(gray, blockSize=3)
    quality_scores = np.array([
        float(quality_map[
            min(max(int(round(kp.pt[1])), 0), gray.shape[0] - 1),
            min(max(int(round(kp.pt[0])), 0), gray.shape[1] - 1)
        ])
        for kp in keypoints_out
    ], dtype=np.float32)
    
    # Build coordinate -> original index map (coords are unique enough
    # here since they come from goodFeaturesToTrack with MIN_DISTANCE).
    coord_to_idx = {}
    for idx, kp in enumerate(keypoints_in):
        coord_to_idx[(round(kp.pt[0], 3), round(kp.pt[1], 3))] = idx

    kept_indices = []
    for kp in keypoints_out:
        key = (round(kp.pt[0], 3), round(kp.pt[1], 3))
        kept_indices.append(coord_to_idx.get(key, -1))

    kept_indices = np.array(kept_indices, dtype=np.int32)

    return keypoints_out, descriptors, kept_indices, quality_scores
    #return keypoints_out, descriptors, kept_indices


def patch_similarity(gray_a, pt_a, gray_b, pt_b, half=NCC_PATCH_HALF):
    """
    Normalized cross-correlation between grayscale patches around
    pt_a (in gray_a) and pt_b (in gray_b). Returns -1.0 on failure
    (e.g. too close to border).
    """
    xa, ya = int(round(pt_a[0])), int(round(pt_a[1]))
    xb, yb = int(round(pt_b[0])), int(round(pt_b[1]))

    ax1, ax2 = xa - half, xa + half + 1
    ay1, ay2 = ya - half, ya + half + 1
    bx1, bx2 = xb - half, xb + half + 1
    by1, by2 = yb - half, yb + half + 1

    if (ax1 < 0 or ay1 < 0 or ax2 > gray_a.shape[1] or ay2 > gray_a.shape[0] or
        bx1 < 0 or by1 < 0 or bx2 > gray_b.shape[1] or by2 > gray_b.shape[0]):
        return -1.0  # can't compare near border, treat as failure

    patch_a = gray_a[ay1:ay2, ax1:ax2].astype(np.float32)
    patch_b = gray_b[by1:by2, bx1:bx2].astype(np.float32)

    patch_a -= patch_a.mean()
    patch_b -= patch_b.mean()

    denom = (np.linalg.norm(patch_a) * np.linalg.norm(patch_b))
    if denom < 1e-6:
        return -1.0

    return float(np.sum(patch_a * patch_b) / denom)


def patch_color_diff(bgr_a, pt_a, bgr_b, pt_b, half=COLOR_PATCH_HALF):
    """
    Euclidean distance between mean BGR color of patches around
    pt_a (in bgr_a) and pt_b (in bgr_b). Returns a large sentinel
    value on failure (e.g. too close to border) so the caller's
    threshold check naturally rejects it.
    """
    xa, ya = int(round(pt_a[0])), int(round(pt_a[1]))
    xb, yb = int(round(pt_b[0])), int(round(pt_b[1]))

    ax1, ax2 = max(0, xa - half), min(bgr_a.shape[1], xa + half + 1)
    ay1, ay2 = max(0, ya - half), min(bgr_a.shape[0], ya + half + 1)
    bx1, bx2 = max(0, xb - half), min(bgr_b.shape[1], xb + half + 1)
    by1, by2 = max(0, yb - half), min(bgr_b.shape[0], yb + half + 1)

    patch_a = bgr_a[ay1:ay2, ax1:ax2].reshape(-1, 3).astype(np.float32)
    patch_b = bgr_b[by1:by2, bx1:bx2].reshape(-1, 3).astype(np.float32)

    if patch_a.size == 0 or patch_b.size == 0:
        return 1e6  # sentinel: force rejection

    mean_a = patch_a.mean(axis=0)
    mean_b = patch_b.mean(axis=0)

    return float(np.linalg.norm(mean_a - mean_b))


# ============================================================
# LK TRACKING WITH FORWARD-BACKWARD CONSISTENCY CHECK
# + GRAYSCALE NCC + COLOR VERIFICATION
# ============================================================

def track_lk(prev_gray, curr_gray, prev_bgr, curr_bgr, prev_pts, previous_valid):
    if prev_pts is None or len(prev_pts) == 0:
        return (np.zeros((0, 1, 2), dtype=np.float32),
                np.array([], dtype=bool))

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, prev_pts, None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA
    )

    valid = ((status.flatten() == 1) & previous_valid)

    # ---- Forward-backward consistency check ----
    back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, curr_pts, None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA
    )

    fb_error = np.linalg.norm(
        (prev_pts - back_pts).reshape(-1, 2), axis=1
    )

    valid = valid & (back_status.flatten() == 1) & (fb_error < LK_FB_THRESH)

    h, w = curr_gray.shape[:2]
    cx = _CELL_SIZE / 2.0
    cy = _CELL_SIZE / 2.0

    for k in range(len(valid)):
        if not valid[k]:
            continue
        x, y = curr_pts[k, 0]
        if (x < 0 or x >= w or y < 0 or y >= h):
            valid[k] = False
            continue
        distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        if distance > _CELL_SIZE/2.0:
            valid[k] = False

    # ---- Grayscale NCC shape check ----
    for k in range(len(valid)):
        if not valid[k]:
            continue
        sim = patch_similarity(prev_gray, prev_pts[k, 0], curr_gray, curr_pts[k, 0])
        if sim < NCC_THRESH:
            valid[k] = False

    # ---- Color verification check ----
    # Grayscale NCC alone can be fooled when LK drifts from one object
    # onto a DIFFERENT object that happens to have a similar local
    # gradient/edge shape (e.g. pink cube edge vs yellow sphere edge).
    # Comparing mean color in the same patches catches this reliably.
    for k in range(len(valid)):
        if not valid[k]:
            continue
        color_diff = patch_color_diff(prev_bgr, prev_pts[k, 0], curr_bgr, curr_pts[k, 0])
        if color_diff > COLOR_DIFF_THRESH:
            valid[k] = False

    return curr_pts, valid


# ============================================================
# MUTUAL (SYMMETRIC) RATIO-TESTED MATCHING
# ============================================================

def mutual_ratio_matches(fresh_desc, desired_desc,
                          fresh_pts, desired_pts,
                          fresh_kept_idx, desired_kept_idx,
                          max_displacement):
    """
    Returns a list of tuples:
        (fresh_original_idx, desired_original_idx, distance, disp)
    for matches that:
      - pass Lowe's ratio test in the fresh->desired direction
      - pass Lowe's ratio test in the desired->fresh direction
      - agree with each other (mutual best match)
      - respect the spatial displacement gate
    Sorted by ascending descriptor distance (best matches first).
    """
    if fresh_desc is None or desired_desc is None:
        return []
    if len(fresh_desc) == 0 or len(desired_desc) == 0:
        return []

    matches_fwd = g_bf.knnMatch(fresh_desc, desired_desc, k=2)
    matches_bwd = g_bf.knnMatch(desired_desc, fresh_desc, k=2)

    fwd_best = {}
    for m_pair in matches_fwd:
        if len(m_pair) < 2:
            continue
        m, n_match = m_pair[0], m_pair[1]
        if n_match.distance == 0 or m.distance / n_match.distance >= RATIO_TEST_THRESH:
            continue
        fwd_best[m.queryIdx] = (m.trainIdx, m.distance)

    bwd_best = {}
    for m_pair in matches_bwd:
        if len(m_pair) < 2:
            continue
        m, n_match = m_pair[0], m_pair[1]
        if n_match.distance == 0 or m.distance / n_match.distance >= RATIO_TEST_THRESH:
            continue
        bwd_best[m.queryIdx] = (m.trainIdx, m.distance)

    mutual = []
    for fresh_row, (desired_row, dist) in fwd_best.items():
        if desired_row not in bwd_best:
            continue
        back_fresh_row, _ = bwd_best[desired_row]
        if back_fresh_row != fresh_row:
            continue  # not mutually consistent

        fresh_orig_idx = int(fresh_kept_idx[fresh_row])
        desired_orig_idx = int(desired_kept_idx[desired_row])

        if fresh_orig_idx < 0 or desired_orig_idx < 0:
            continue

        f_xy = fresh_pts[fresh_orig_idx, 0, :]
        d_xy = desired_pts[desired_orig_idx, 0, :]
        disp = np.linalg.norm(f_xy - d_xy)

        if disp > max_displacement:
            continue

        mutual.append((fresh_orig_idx, desired_orig_idx, dist, disp))

    mutual.sort(key=lambda t: t[2])
    return mutual


# ============================================================
# MOTION-CONSISTENCY (RANSAC-LIKE) FILTER
# ============================================================
# Individual gates (NCC, color, displacement, ratio test) can still let
# through a match that is locally plausible but doesn't correspond to
# the actual scene motion (e.g. the ORB fallback locking onto a nearby
# but wrong feature). Since the scene here is rigid (or approximately
# so within one compound-eye lens cell), all correct correspondences
# should share a very similar displacement vector. We estimate that
# consensus displacement via the median (robust to a minority of
# outliers) and reject anything that disagrees with it by more than
# MOTION_CONSISTENCY_MAX_DEV pixels.

def filter_by_motion_consistency(desired_pts, new_prev_pts, valid,
                                  max_dev=MOTION_CONSISTENCY_MAX_DEV,
                                  min_points=MOTION_CONSISTENCY_MIN_POINTS,
                                  verbose=True):
    valid = valid.copy()
    valid_idx = np.where(valid)[0]

    if len(valid_idx) < min_points:
        if verbose:
            print(f"[MOTION-CHECK] Skipped (only {len(valid_idx)} valid points, "
                  f"need >= {min_points}).")
        return valid

    src = desired_pts[valid_idx, 0, :].astype(np.float32)
    dst = new_prev_pts[valid_idx, 0, :].astype(np.float32)

    affine, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=max_dev,
        maxIters=2000,
        confidence=0.99,
        refineIters=10
    )

    if verbose:
        print(f"[MOTION-CHECK] RANSAC affine estimation: affine={affine is not None}, "
              f"inliers={np.sum(inlier_mask) if inlier_mask is not None else 0}/{len(valid_idx)}")

    if affine is None or inlier_mask is None:
        if verbose:
            print("[MOTION-CHECK] RANSAC affine estimation failed; keeping valid points.")
        return valid

    inlier_mask = inlier_mask.ravel().astype(bool)

    for i, k in enumerate(valid_idx):
        if not inlier_mask[i]:
            valid[k] = False

    return valid


# ============================================================
# IMAGE LOADING AND PREPROCESSING
# ============================================================

def preprocess_gray(gray):
    """Enhance local grayscale contrast before feature processing.

    CLAHE (contrast-limited adaptive histogram equalization) is applied
    after resizing so the detector sees more consistent local contrast
    across both input frames.  This intentionally does not modify the
    BGR image used by color verification or visualization.
    """
    return g_clahe.apply(gray)


def load_gray_96(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    if img.shape[0] != _CELL_SIZE or img.shape[1] != _CELL_SIZE:
        img = cv2.resize(img, (_CELL_SIZE, _CELL_SIZE))

    raw_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe_gray = preprocess_gray(raw_gray)
    return img, raw_gray, clahe_gray


# ============================================================
# MAIN TEST LOGIC — mirrors callback() exactly
# ============================================================

def run_test(desired_path, current_path):
    print(f"=== RUN START {time.time()} ===")

    # --------------------------------------------------------
    # DESIRED FRAME
    # --------------------------------------------------------
    desired_bgr, desired_raw, desired_clahe = load_gray_96(desired_path)

    desired_pts = detect_features(desired_clahe)
    n_desired = len(desired_pts)

    if n_desired == 0:
        print("No desired features detected — aborting test.")
        return

    #_, desired_desc, desired_kept_idx = compute_descriptors(desired_gray, desired_pts)
    _, desired_desc, desired_kept_idx, quality_scores = compute_descriptors(desired_clahe, desired_pts)

    print(f"[DESIRED] Detected {n_desired} features, "
          f"{0 if desired_desc is None else len(desired_desc)} descriptors computed.")

    # --------------------------------------------------------
    # CURRENT FRAME — LK tracked directly from desired
    # --------------------------------------------------------
    current_bgr, current_raw, current_clahe = load_gray_96(current_path)

    previous_valid = np.ones(n_desired, dtype=bool)

    tracked, valid = track_lk(
        desired_raw, current_raw, desired_bgr, current_bgr,
        desired_pts, previous_valid
    )

    new_prev_pts = desired_pts.copy()
    for k in range(n_desired):
        if valid[k]:
            new_prev_pts[k] = tracked[k]

    n_tracked = int(np.sum(valid))
    print(f"[CURRENT] LK tracked {n_tracked}/{n_desired} features "
          f"(FB check + grayscale NCC + color check enabled).")

    print("[DEBUG] Valid tracked points after LK+FB+NCC+color:")
    for k in range(n_desired):
        status_str = "VALID" if valid[k] else "invalid"
        print(f"    slot={k:2d} {status_str:7s} desired_xy={desired_pts[k,0]} "
              f"tracked_xy={tracked[k,0]}")

    # --------------------------------------------------------
    # DEBUG: show exactly why fallback would/wouldn't trigger
    # --------------------------------------------------------
    trigger_threshold = int(FALLBACK_TRIGGER_FRACTION * n_desired)
    print(f"[DEBUG] n_desired={n_desired}, n_tracked={n_tracked}, "
          f"desired_desc_len={0 if desired_desc is None else len(desired_desc)}, "
          f"trigger_threshold={trigger_threshold}")

    # --------------------------------------------------------
    # ORB FALLBACK (robust to dropped descriptors + mutual matching)
    # --------------------------------------------------------
    if (
        n_desired > 0 and
        n_tracked < trigger_threshold and
        desired_desc is not None and
        len(desired_desc) > 0
    ):
        print("[FALLBACK] Too few LK matches — running ORB re-acquisition...")

        fresh_pts = detect_features(current_clahe)

        if fresh_pts is not None and len(fresh_pts) > 0:
            #_, fresh_desc, fresh_kept_idx = compute_descriptors(current_gray, fresh_pts)
            _, fresh_desc, fresh_kept_idx, _ = compute_descriptors(current_clahe, fresh_pts)

            if fresh_desc is not None and len(fresh_desc) > 0:
                tracked_displacements = np.linalg.norm(tracked[valid, 0, :] - desired_pts[valid, 0, :], axis=1)
                if len(tracked_displacements) > 0:
                    fallback_max_displacement = ORB_FALLBACK_DISPLACEMENT_SCALE * float(np.median(tracked_displacements))
                else:
                    fallback_max_displacement = 60.0


                mutual_matches = mutual_ratio_matches(
                    fresh_desc, desired_desc,
                    fresh_pts, desired_pts,
                    fresh_kept_idx, desired_kept_idx,
                    fallback_max_displacement
                )

                print(f"[FALLBACK] Mutual matches found: {len(mutual_matches)}")
                for fresh_idx, slot, dist, disp in mutual_matches:
                    d_xy = desired_pts[slot, 0, :]
                    f_xy = fresh_pts[fresh_idx, 0, :]
                    print(f"    slot={slot:2d} fresh_idx={fresh_idx:2d} "
                          f"dist={dist:5.1f} disp={disp:6.2f} "
                          f"desired_xy={d_xy} fresh_xy={f_xy}")

                used_fresh_idx = set()
                used_slots = set()
                n_recovered = 0

                for fresh_idx, slot, dist, disp in mutual_matches:
                    if fresh_idx in used_fresh_idx or slot in used_slots:
                        continue

                    used_fresh_idx.add(fresh_idx)
                    used_slots.add(slot)

                    new_prev_pts[slot] = fresh_pts[fresh_idx]
                    valid[slot] = True
                    n_recovered += 1

                print(f"[FALLBACK] Recovered {n_recovered} additional features via mutual ORB matching.")

    # --------------------------------------------------------
    # MOTION-CONSISTENCY (RANSAC-LIKE) FILTER
    # --------------------------------------------------------
    # Applied AFTER fallback recovery, since fallback-recovered points
    # (which bypass LK's own FB/NCC/color gates) are exactly the ones
    # most likely to be individually-plausible-but-globally-wrong.
    print("[MOTION-CHECK] Checking displacement consensus across all valid points...")
    valid = filter_by_motion_consistency(desired_pts, new_prev_pts, valid)

    n_valid_final = int(np.sum(valid))
    print(f"[RESULT] Final valid features: {n_valid_final}/{n_desired}")

    # --------------------------------------------------------
    # BUILD OUTPUT (identical semantics to node's BUILD OUTPUT)
    # --------------------------------------------------------
    curr_list, desired_list, valid_list = [], [], []

    for k in range(n_desired):
        d_pt = desired_pts[k, 0, :].tolist()
        if valid[k]:
            c_pt = new_prev_pts[k, 0, :].tolist()
            curr_list.append(c_pt)
        else:
            curr_list.append([0.0, 0.0])
        desired_list.append(d_pt)
        valid_list.append(bool(valid[k]))
        

    # Build quality_by_slot once from the kept_idx <-> quality_scores mapping.
    # quality_scores[i] corresponds to desired_pts[desired_kept_idx[i]], not
    # to desired_pts[i], because ORB can silently drop keypoints it cannot
    # compute a descriptor for.
    quality_by_slot = [0.0] * n_desired
    for slot, score in zip(desired_kept_idx, quality_scores):
        if 0 <= slot < n_desired:
            quality_by_slot[int(slot)] = float(score)

    print("[QUALITY] Final per-slot quality for valid features:")
    for k in range(n_desired):
        if valid[k]:
            score = quality_by_slot[k]
            print(f"    slot={k:2d} quality={score:.4f} "
                  f"desired_xy={desired_pts[k,0]} tracked_xy={new_prev_pts[k,0]}")
              
    # --------------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------------
    visualize(desired_bgr, current_bgr, desired_list, curr_list, valid_list)


def visualize(desired_bgr, current_bgr, desired_list, curr_list, valid_list):
    """
    Draw two panels side by side:
      - left  = desired image, green dots + slot index at each desired pt
      - right = current image, green dots for valid tracked pts, red for invalid
    Then draw connecting lines across the combined canvas between matched
    desired <-> current points (only for valid slots).
    """

    left = desired_bgr.copy()
    right = current_bgr.copy()

    for k, (dx, dy) in enumerate(desired_list):
        pt = (int(round(dx)), int(round(dy)))
        cv2.circle(left, pt, 2, (0, 255, 0), -1)
        cv2.putText(left, str(k), (pt[0] + 3, pt[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

    for k, (cx_, cy_) in enumerate(curr_list):
        color = (0, 255, 0) if valid_list[k] else (0, 0, 255)
        pt = (int(round(cx_)), int(round(cy_)))
        if valid_list[k]:
            cv2.circle(right, pt, 2, color, -1)
            cv2.putText(right, str(k), (pt[0] + 3, pt[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        else:
            cv2.putText(right, f"x{k}", (2, 10 + 8 * (k % 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:left.shape[1] + right.shape[1]] = right

    x_offset = left.shape[1]
    for k, valid in enumerate(valid_list):
        if not valid:
            continue
        dx, dy = desired_list[k]
        cx_, cy_ = curr_list[k]
        p1 = (int(round(dx)), int(round(dy)))
        p2 = (int(round(cx_)) + x_offset, int(round(cy_)))
        cv2.line(canvas, p1, p2, (0, 255, 255), 1)

    scale = 4
    canvas_big = cv2.resize(
        canvas, (canvas.shape[1] * scale, canvas.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imshow("Desired (left) vs Current (right) - matched features", canvas_big)
    print("Press any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 test_feature_detector_match.py <lens_id>")
        sys.exit(1)

    lens_id = sys.argv[1]
    base_dir = Path("/home/justin/catkin_ws/src/robot_sim/compound_eye/per_lens_images")
    
    desired_image_path = base_dir / "tmp_desir_lowres" / f"compound_eye_lens_{lens_id}.png"
    current_image_path = base_dir / "tmp_init_lowres" / f"compound_eye_lens_{lens_id}.png"

    run_test(desired_image_path, current_image_path)
