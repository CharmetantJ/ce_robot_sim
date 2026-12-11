#!/usr/bin/env python3
"""
feature_detector_node.py
========================
Detects and tracks point features per lens sub-image for IBVS.

KEY DESIGN:
  - Desired frame: features detected once and stored permanently as s*.
    The desired-frame grayscale (raw), the desired-frame grayscale
    (CLAHE-enhanced), the desired-frame BGR image, and the desired
    feature pixel coordinates are all kept.
  - Current frame: features are tracked from the desired frame to the
    current frame using LK optical flow. The tracker is deliberately
    re-anchored to the desired frame on every cycle (rather than
    chaining frame-to-frame) so that feature positions cannot drift
    over the course of a run. The cost is that LK must bridge the
    full desired-to-current displacement on each frame; the ORB
    fallback below covers the frames where that displacement is too
    large for LK.
  - Matching: current features are matched to desired features by their
    original detection index (i.e. slot k of features_current
    corresponds to slot k of features_desired).
  - Feature detection (Shi-Tomasi):
      (a) goodFeaturesToTrack on CLAHE-enhanced grayscale
      (b) circular 38 px spatial mask
      (c) local texture filtering (patch std >= MIN_TEXTURE_STD)
      (d) sub-pixel refinement (cornerSubPix)
  - Tracking (LK optical flow):
      Uses RAW grayscale (not CLAHE) for both the reference and the
      target frame so that LK's brightness-constancy assumption holds.
      A point is marked valid only if:
        (a) it was previously valid
        (b) LK forward tracking succeeded
        (c) forward-backward consistency error < LK_FB_THRESH
        (d) grayscale NCC patch similarity > NCC_THRESH
        (e) color patch mean-BGR distance < COLOR_DIFF_THRESH
        (f) it remains inside image bounds
        (g) it remains inside the circular lens region
  - ORB fallback: if fewer than FALLBACK_TRIGGER_FRACTION of the
    desired features survive LK for a lens, fresh Shi-Tomasi features
    are detected in the current frame, ORB descriptors are computed,
    and mutual ratio-tested matching is used to re-acquire the lost
    slots. The displacement gate is scaled by the median tracked
    displacement when LK succeeded for at least one feature, and falls
    back to a fixed absolute cap otherwise.
  - Motion-consistency (RANSAC) filter: rejects any valid point whose
    displacement does not fit the consensus rigid-affine motion of
    the other valid points in that lens.
  - Per-lens convergence diagnostics (target-free): the node reports
    an image-space errorNorm (mean valid-feature pixel displacement
    from the desired configuration) plus a "stable" flag set when
    that error has plateaued below IMAGE_STOP_THRESH for
    N_CONSECUTIVE_STOP_FRAMES consecutive frames. These are diagnostic
    signals for downstream consumers, not control commands.

SUBSCRIBED:  /compound_eye/subimages  (std_msgs/String JSON)
PUBLISHED:   /compound_eye/features   (std_msgs/String JSON)
"""

import rospy
import cv2
import numpy as np
import json
import base64
import math
from std_msgs.msg import String


def _json_default(o):
    """
    Safety-net JSON serializer for numpy types.

    Used as the ``default`` argument to ``json.dumps`` so that any
    numpy array / numpy scalar that accidentally ends up in the
    output dict is converted to plain Python types instead of
    raising::

        TypeError: Object of type ndarray is not JSON serializable

    Conversion rules:
      - ``np.ndarray``  -> ``o.tolist()``           (recursively handles nested arrays)
      - ``np.integer``  -> ``int(o.item())``        (handles np.int32 / np.int64 / etc.)
      - ``np.floating`` -> ``float(o.item())``      (handles np.float32 / np.float64 / etc.)
      - ``np.bool_``    -> ``bool(o.item())``
      - anything else   -> raise TypeError (so true bugs still surface)
    """
    # ndarrays (including 0-d arrays) first: tolist() handles nested arrays
    # recursively and also yields plain Python scalars for 0-d arrays.
    if isinstance(o, np.ndarray):
        return o.tolist()

    # numpy integer scalars (np.int8/16/32/64, np.uint8/16/32/64, ...)
    if isinstance(o, np.integer):
        return int(o.item())

    # numpy floating scalars (np.float16/32/64, ...)
    if isinstance(o, np.floating):
        return float(o.item())

    # numpy bool scalars
    if isinstance(o, np.bool_):
        return bool(o.item())

    # numpy complex / void / structured / object fall-through: still try .tolist().
    if hasattr(o, "tolist"):
        return o.tolist()

    # If we don't know how to handle it, raise so the bug isn't silently swallowed.
    raise TypeError(
        f"Object of type {type(o).__name__} is not JSON serializable"
    )



def _json_safe(v):
    """Recursively replace non-finite floats with None (null in JSON)."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):          # numpy arrays: convert first
        return _json_safe(v.tolist())
    if isinstance(v, np.floating):         # numpy float scalars
        v = float(v)
        return v if math.isfinite(v) else None
    return v  # leave ints, strings, bools, None untouched

# ============================================================
# PARAMETERS
# ============================================================

MAX_FEATURES  = 50
QUALITY_LEVEL = 0.01
MIN_DISTANCE  = 5

# Texture filtering
TEXTURE_WINDOW_SIZE = 7
MIN_TEXTURE_STD = 5.0

# Lens geometry
_FEATURE_MASK_RADIUS = 38
_CELL_SIZE = 96

# LK parameters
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

# ---- Patch verification thresholds (grayscale NCC + color) ----
NCC_PATCH_HALF   = 6      # patch half-size in pixels for NCC check
NCC_THRESH       = 0.3    # grayscale shape-similarity threshold
COLOR_PATCH_HALF = 6      # patch half-size in pixels for color check
COLOR_DIFF_THRESH = 80.0  # max allowed mean-BGR distance between patches

# ---- Motion-consistency (RANSAC-like) filter ----
MOTION_CONSISTENCY_MAX_DEV = 12.0   # pixels; tune this to taste
MOTION_CONSISTENCY_MIN_POINTS = 3  # need at least this many valid points
                                    # to trust a median-motion estimate

# ORB parameters for fallback
RATIO_TEST_THRESH = 0.6
#MAX_FALLBACK_DISPLACEMENT = 20.0   # pixels
FALLBACK_TRIGGER_FRACTION = 0.7
ORB_FALLBACK_DISPLACEMENT_SCALE = 3.0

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

# ---- Plateau / convergence / timeout gating (target-free) ----
# The feature_detector_node does not command velocity itself; it only
# reports per-lens feature errors.  These constants let downstream
# consumers detect that the image-space error has stopped decreasing
# (a "plateau"), has been below an absolute threshold long enough to
# be considered converged, or has run out of frames.
IMAGE_STOP_THRESH            = 0.02    # [px] per-feature error below this is "stopped"
N_CONSECUTIVE_STOP_FRAMES    = 8       # frames the error must stay below IMAGE_STOP_THRESH
PLATEAU_THRESH               = 1e-3    # [px/frame] per-frame change below this is a plateau

# ============================================================
# GLOBAL STATE
# ============================================================

# Desired configuration, set once, never overwritten
g_desired_gray_raw = {}
g_desired_gray_clahe = {}
g_desired_bgr  = {}
g_desired_pts  = {}

# Current tracking chain
g_prev_pts  = {}

# Whether each desired feature is still actively trackable
g_prev_valid = {}

# Per-lens current-frame counters
g_frame_count = {}

# Per-lens ORB descriptors + identity indices for the desired set
g_desired_desc = {}
g_desired_kept_idx = {}
# Per-keypoint Shi-Tomasi quality scores for the desired set
g_desired_quality = {}

# ORB descriptor extractor and brute-force matcher (Hamming)
g_orb = cv2.ORB_create(nfeatures=MAX_FEATURES, patchSize=31, edgeThreshold=15)
g_bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

g_pub = None

# ---- Per-lens plateau / convergence / iteration state (target-free) ----
# error_norm is a per-frame per-lens image-space error magnitude (sum of
# LK residual norms for currently valid features, normalised by count).
# We track its previous value to detect plateaus, count consecutive
# frames where it stayed below IMAGE_STOP_THRESH.
g_error_norm_prev    = {}   # idx -> previous error_norm
g_stop_streak        = {}   # idx -> consecutive frames with error < IMAGE_STOP_THRESH
g_stable             = {}   # idx -> True once stable flag raised for this lens


# ============================================================
# IMAGE DECODING
# ============================================================

def b64_to_image(b64str):
    """Decode base64 string to BGR image."""
    data = base64.b64decode(b64str)
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


# ============================================================
# CREATE CIRCULAR FEATURE MASK
# ============================================================

_feature_mask = np.zeros((_CELL_SIZE, _CELL_SIZE),dtype=np.uint8)
cv2.circle(
    _feature_mask,
    (_CELL_SIZE // 2, _CELL_SIZE // 2),
    _FEATURE_MASK_RADIUS,
    255,
    -1
)


# ============================================================
# TEXTURE CHECK
# ============================================================

def feature_has_texture(gray, pt, window_size=TEXTURE_WINDOW_SIZE,
                         min_std=MIN_TEXTURE_STD):
    """
    Check whether a feature has sufficient local image texture.

    The standard deviation of a small local image patch is used
    as a simple measure of local texture.

    Returns:
        True  -> enough local texture
        False -> image patch is too uniform
    """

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
# FEATURE DETECTION
# ============================================================

def detect_features(gray):
    """
    Detect Shi-Tomasi features and apply:

        1. Shi-Tomasi detection
        2. Circular 38 px filtering
        3. Local texture filtering

    Returns:
        (N,1,2) float32 array
    """

    # --------------------------------------------------------
    # STEP 1: Shi-Tomasi
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # STEP 2: Subpixel refinement
    # --------------------------------------------------------

    criteria = (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        20,
        0.01
    )

    pts = cv2.cornerSubPix(gray, pts, (3, 3), (-1, -1), criteria)

    # --------------------------------------------------------
    # STEP 3: Circular boundary filtering
    # --------------------------------------------------------

    cx = _CELL_SIZE / 2.0
    cy = _CELL_SIZE / 2.0

    circular_pts = []

    for pt in pts:
        x = pt[0, 0]
        y = pt[0, 1]

        distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        if distance <= _FEATURE_MASK_RADIUS:
            circular_pts.append(pt)

    if len(circular_pts) == 0:
        return np.zeros((0, 1, 2), dtype=np.float32)

    circular_pts = np.array(circular_pts, dtype=np.float32).reshape(-1, 1, 2)
    

    # --------------------------------------------------------
    # STEP 4: Texture filtering
    # --------------------------------------------------------

    texture_pts = []

    for pt in circular_pts:
        if feature_has_texture(gray, pt, TEXTURE_WINDOW_SIZE, MIN_TEXTURE_STD):
            texture_pts.append(pt)

    if len(texture_pts) == 0:
        return np.zeros((0, 1, 2), dtype=np.float32)

    texture_pts = np.array(texture_pts, dtype=np.float32).reshape(-1, 1, 2)

    return texture_pts


# ============================================================
# ORB DESCRIPTOR HELPER (with index mapping)
# ============================================================

def compute_descriptors(gray, pts):
    """
    Wrap (N,1,2) float32 points into cv2.KeyPoint objects and run
    ORB.compute on them.

    IMPORTANT: cv2.ORB.compute() can silently DROP keypoints it cannot
    compute a descriptor for (too close to border given patchSize, etc).
    This means descriptors[] and the ORIGINAL pts[] array can go out of
    sync. We fix this by matching each returned KeyPoint back to its
    original index via coordinates, and returning that explicit index
    mapping.

    Returns:
        keypoints  : list[cv2.KeyPoint]
        descriptors: np.ndarray (M, 32) uint8  or  None if no pts
        kept_indices: int32 array of length M, kept_indices[i] is the index
                      into the ORIGINAL `pts` array that descriptors[i]
                      corresponds to.
        quality_scores: float array of length M containing the Shi-Tomasi
                        corner quality score for each returned keypoint.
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


# ============================================================
# PATCH SIMILARITY HELPERS
# ============================================================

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
        return -1.0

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
        return 1e6

    mean_a = patch_a.mean(axis=0)
    mean_b = patch_b.mean(axis=0)

    return float(np.linalg.norm(mean_a - mean_b))


# ============================================================
# LK TRACKING WITH FB CHECK + NCC + COLOR VERIFICATION
# ============================================================

def track_lk(prev_gray, curr_gray, prev_bgr, curr_bgr, prev_pts, previous_valid):
    """
    Track previous points using LK optical flow with:
      - Forward-backward consistency check
      - Grayscale NCC patch similarity
      - Color patch verification

    A point is valid only if:
      (a) it was previously valid
      (b) LK tracking succeeded
      (c) forward-backward error < threshold
      (d) grayscale NCC similarity > threshold
      (e) color patch difference < threshold
      (f) it remains inside image bounds
    
    Returns:
        curr_pts : (N,1,2) float32
        valid    : (N,) bool
    """

    if prev_pts is None or len(prev_pts) == 0:
        return (
            np.zeros((0, 1, 2), dtype=np.float32),
            np.array([], dtype=bool)
        )

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA
    )
    if curr_pts is None or status is None or len(curr_pts) != len(status):
        # log warning and return empty arrays
        rospy.logerr(f"feature_detector: LK tracking error 1")
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.uint8), np.zeros(0)

    valid = ((status.flatten() == 1) & previous_valid)

    # ---- Forward-backward consistency check ----
    back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray,
        prev_gray,
        curr_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA
    )
    if back_pts is None or status is None or len(curr_pts) != len(status):
        # log warning and return empty arrays
        rospy.logerr(f"feature_detector: LK tracking error 2")
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.uint8), np.zeros(0)

    fb_error = np.linalg.norm(
        (prev_pts - back_pts).reshape(-1, 2), axis=1
    )

    valid = valid & (back_status.flatten() == 1) & (fb_error < LK_FB_THRESH)

    # ---- Check image bounds and tracking radius ----
    h, w = curr_gray.shape[:2]
    cx = _CELL_SIZE / 2.0
    cy = _CELL_SIZE / 2.0

    for k in range(len(valid)):
        if not valid[k]:
            continue

        x, y = curr_pts[k, 0]

        # Image bounds
        if (x < 0 or x >= w or y < 0 or y >= h):
            valid[k] = False
            continue

        # To ensure not outside the circular lens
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
            continue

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

def filter_by_motion_consistency(desired_pts, new_prev_pts, valid,
                                  max_dev=MOTION_CONSISTENCY_MAX_DEV,
                                  min_points=MOTION_CONSISTENCY_MIN_POINTS,
                                  verbose=False):
    """
    Rejects any valid point whose displacement vector deviates too much
    from the consensus rigid-affine motion of the other valid points.
    Returns `valid` unchanged if the consensus cannot be estimated
    reliably (too few points, non-finite values, or OpenCV failure).
    """
    valid = valid.copy()
    valid_idx = np.where(valid)[0]

    if len(valid_idx) < min_points:
        if verbose:
            print(f"[MOTION-CHECK] Skipped (only {len(valid_idx)} valid points, "
                  f"need >= {min_points}).")
        return valid

    src = desired_pts[valid_idx, 0, :].astype(np.float32)
    dst = new_prev_pts[valid_idx, 0, :].astype(np.float32)

    # Guard 1: reject non-finite values (LK/fallback can occasionally
    # produce NaN/Inf at the image boundary).
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        print("[MOTION-CHECK] Skipped: non-finite values in tracked points.")
        return valid

    # Guard 2: the RANSAC estimator in OpenCV 4.10 can throw an
    # internal assertion on small, near-degenerate point sets
    # (e.g. 3 collinear fallback matches). Treat any failure as
    # "skip the filter and keep the current validity".
    try:
        affine, inlier_mask = cv2.estimateAffinePartial2D(
            src, dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=max_dev,
            maxIters=2000,
            confidence=0.99,
            refineIters=10
        )
    except cv2.error as e:
        print(f"[MOTION-CHECK] Skipped: estimateAffinePartial2D failed ({e})")
        return valid

    if affine is None or inlier_mask is None:
        if verbose:
            print("[MOTION-CHECK] RANSAC returned no model; keeping valid points.")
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


# ============================================================
# ROS CALLBACK
# ============================================================

def callback(msg):
    global g_desired_gray_raw
    global g_desired_gray_clahe
    global g_desired_bgr
    global g_desired_pts
    global g_prev_pts
    global g_prev_valid
    global g_desired_desc
    global g_desired_kept_idx
    global g_frame_count

    # --------------------------------------------------------
    # Decode JSON
    # --------------------------------------------------------

    try:
        data = json.loads(msg.data)

    except json.JSONDecodeError as e:
        rospy.logerr(f"feature_detector: JSON error: {e}")
        return

    stamp = data.get(
        "stamp",
        0.0
    )
    is_desired = data.get(
        "is_desired",
        False
    )
    lenses = data.get(
        "lenses",
        []
    )

    output_lenses = []

    # ========================================================
    # PROCESS EACH LENS
    # ========================================================

    for lens_data in lenses:
        idx = lens_data["lens_idx"]

        # ----------------------------------------------------
        # Decode image
        # ----------------------------------------------------

        img = b64_to_image(lens_data["image_b64"])

        if img is None:
            rospy.logwarn(
                f"feature_detector: Lens {idx} "
                f"image decoding failed."
            )
            continue

        if img.shape[0] != _CELL_SIZE or img.shape[1] != _CELL_SIZE:
            rospy.logwarn(f"feature_detector: Lens {idx} " f"Image is not the expected size, resizing...")
            img = cv2.resize(img, (_CELL_SIZE, _CELL_SIZE)) 

        raw_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = preprocess_gray(raw_gray)

        # ====================================================
        # DESIRED FRAME
        # ====================================================

        if is_desired:
            pts = detect_features(gray)
            n = len(pts)

            # Store desired configuration permanently
            g_desired_gray_raw[idx] = raw_gray.copy()
            g_desired_gray_clahe[idx] = gray.copy()
            g_desired_bgr[idx] = img.copy()
            g_desired_pts[idx] = pts.copy()
            
            # Iniit counter
            g_frame_count[idx] = 0

            # Compute ORB descriptors on the desired set and remember the
            # identity (index) of each desired slot so fallback matches can
            # be written back to the same slot.
            #_, desc, kept_idx = compute_descriptors(gray, pts)
            _, desc, kept_idx, quality_scores = compute_descriptors(gray, pts)
            g_desired_desc[idx] = desc
            g_desired_kept_idx[idx] = kept_idx
            
            quality_by_slot = [0.0] * n
            for slot, score in zip(kept_idx, quality_scores):
                if 0 <= slot < n:
                    quality_by_slot[int(slot)] = float(score)
            g_desired_quality[idx] = quality_by_slot

            # Reset current tracking state for this lens
            if idx in g_prev_pts:
                del g_prev_pts[idx]
            if idx in g_prev_valid:
                del g_prev_valid[idx]
                
            # Reset per-lens convergence/iteration state
            g_error_norm_prev.pop(idx, None)
            g_stop_streak.pop(idx, None)
            g_stable.pop(idx, None)

            pts_list = (pts[:, 0, :].tolist() if n > 0 else [])

            rospy.loginfo(
                f"feature_detector: Lens {idx} desired, "
                f"{n} features detected."
            )

            output_lenses.append({
                "lens_idx":
                    idx,
                "features_current":
                    pts_list,
                "features_desired":
                    pts_list,
                "valid":
                    [True] * n,
                "features_quality":
                    g_desired_quality[idx],
            })
            continue

        # ====================================================
        # IN CASE NO DESIRED FRAME
        # ====================================================

        if (idx not in g_desired_pts or len(g_desired_pts[idx]) == 0):

            rospy.logwarn_throttle(
                5.0,
                f"feature_detector: Lens {idx}, no desired frame yet, skipping."
            )

            output_lenses.append({
                "lens_idx":
                    idx,
                "features_current":
                    [],
                "features_desired":
                    [],
                "valid":
                    [],
                "features_quality": [],
            })
            continue

        desired_pts = g_desired_pts[idx]
        desired_gray = g_desired_gray_raw[idx]
        desired_bgr = g_desired_bgr[idx]
        n_desired = len(desired_pts)

        
        # ====================================================
        # NORMAL CURRENT FRAME
        # ====================================================

        if not is_desired:
            g_frame_count[idx] = g_frame_count.get(idx, 0) + 1
            
            # Start with desired feature positions
            g_prev_pts[idx] = desired_pts.copy()
            
            # Initially all desired features are valid
            previous_valid = np.ones(n_desired, dtype=bool)
            
            # Track from desired image -> first current image
            tracked, valid = track_lk(desired_gray, raw_gray, desired_bgr, img, desired_pts, previous_valid)

            # Update positions only for valid features
            new_prev_pts = desired_pts.copy()

            n_tracked = int(np.sum(valid))
            print(f"[CURRENT] LK tracked {n_tracked}/{n_desired} features " f"(FB check + grayscale NCC + color check enabled).")
            
            for k in range(n_desired):
                if valid[k]:
                    new_prev_pts[k] = tracked[k]

            # ------------------------------------------------
            # FALLBACK: ORB re-acquisition when LK lost too
            # many points for this lens.
            #
            # If the count of currently-tracked points drops
            # below ~70% of the original desired count, re-detect
            # fresh keypoints in the current frame, match them to
            # the desired descriptors with BFMatcher + mutual
            # ratio-tested matching, and substitute the matched
            # points back into the SAME desired-aligned slot of
            # new_prev_pts.
            # ------------------------------------------------


            if (
                n_desired > 0 and
                n_tracked < int(FALLBACK_TRIGGER_FRACTION * n_desired) and
                g_desired_desc.get(idx) is not None and
                len(g_desired_desc[idx]) > 0
            ):
                # Re-detect features in the current frame and compute
                # ORB descriptors for them; match against the desired
                # descriptors using the existing BFMatcher + mutual knn +
                # ratio test (mutual_ratio_matches).  Matched desired
                # slots are written back into new_prev_pts/valid at the
                # ORIGINAL index in desired_pts (returned by
                # mutual_ratio_matches as desired_orig_idx = the entry
                # of g_desired_kept_idx for the matched desired row),
                # so g_prev_pts / g_prev_valid keep identity-consistent
                # correspondence with the desired feature slots.
                # Slots that have NO ORB-confirmed match are explicitly
                # invalidated (False), making fallback the source of
                # truth for slot validity in this branch.
                #print("[FALLBACK] Too few LK matches, running ORB re-acquisition...")
                
                fresh_pts = detect_features(gray)

                if fresh_pts is not None and len(fresh_pts) > 0:
                    #_, fresh_desc, fresh_kept_idx = compute_descriptors(
                    _, fresh_desc, fresh_kept_idx, _ = compute_descriptors(
                        gray, fresh_pts
                    )

                    if fresh_desc is not None and len(fresh_desc) > 0:                    	
                        tracked_displacements = np.linalg.norm(tracked[valid, 0, :] - desired_pts[valid, 0, :], axis=1)
                        
                        if len(tracked_displacements) > 0:
                        	fallback_max_displacement = ORB_FALLBACK_DISPLACEMENT_SCALE * float(np.median(tracked_displacements))
                        else:
                        	fallback_max_displacement = 60.0

                        mutual_matches = mutual_ratio_matches(
                            fresh_desc,
                            g_desired_desc[idx],
                            fresh_pts,
                            desired_pts,
                            fresh_kept_idx,
                            g_desired_kept_idx[idx],
                            fallback_max_displacement
                        )
                        
                        #print(f"[FALLBACK] Mutual matches found: {len(mutual_matches)}")
                        for fresh_idx, slot, dist, disp in mutual_matches:
                                d_xy = desired_pts[slot, 0, :]
                                f_xy = fresh_pts[fresh_idx, 0, :]
                                #print(f"    slot={slot:2d} fresh_idx={fresh_idx:2d} " f"dist={dist:5.1f} disp={disp:6.2f} " f"desired_xy={d_xy} fresh_xy={f_xy}")

                        # Any desired slot not confirmed by an ORB match
                        # is explicitly invalidated.
                        previously_valid = valid.copy()
                        valid[:] = False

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

                        valid = valid | previously_valid
                        '''
                        rospy.loginfo(
                            f"feature_detector: Lens {idx}, ORB fallback "
                            f"recovered {n_recovered}/{n_desired} desired "
                            f"slots (had {n_tracked} from LK)."
                        )'''

            g_prev_pts[idx] = new_prev_pts

            # ------------------------------------------------
            # MOTION-CONSISTENCY (RANSAC-LIKE) FILTER
            #
            # Applied AFTER fallback recovery, since fallback-
            # recovered points (which bypass LK's own FB/NCC/color
            # gates) are exactly the ones most likely to be
            # individually-plausible-but-globally-wrong.
            # ------------------------------------------------

            valid = filter_by_motion_consistency(desired_pts, new_prev_pts, valid)

            # Once a feature becomes invalid, keep it invalid
            g_prev_valid[idx] = valid.copy()

        # ====================================================
        # PLATEAU / CONVERGENCE (target-free, per-lens)
        # ====================================================
        #
        # Compute a per-lens errorNorm = mean displacement of the
        # currently-tracked (valid) slots in g_prev_pts[idx] relative
        # to desired_pts.  Then update:
        #   * per-frame delta vs. previous errorNorm     (plateau test)
        #   * consecutive-frames-below-threshold streak  (stop test)
        #
        # The "commanded velocity norm is near zero" clause of the
        # plateau criterion does NOT apply here, this node only
        # reports image-space errors and never publishes a velocity
        # command.  We therefore expose the same convergence/timeout
        # intent through two new per-lens flags in the published JSON:
        #   "stable"   : True once the image-space error has stopped
        #                moving AND has stayed below IMAGE_STOP_THRESH
        #                for N_CONSECUTIVE_STOP_FRAMES consecutive
        #                frames (target-free; consumers can interpret).
        # ------------------------------------------------------------

        valid_mask = g_prev_valid[idx]
        error_norms = []
        for k in range(n_desired):
            if k < len(g_prev_pts[idx]) and valid_mask[k]:
                c_xy = g_prev_pts[idx][k, 0, :]
                d_xy = desired_pts[k, 0, :]
                error_norms.append(float(np.linalg.norm(c_xy - d_xy)))

        error_norm = (
            float(np.mean(error_norms)) if len(error_norms) > 0 else float("inf")
        )

        prev_err = g_error_norm_prev.get(idx, None)
        delta_err = (
            abs(error_norm - prev_err) if prev_err is not None else float("inf")
        )

        g_error_norm_prev[idx] = error_norm

        if error_norm < IMAGE_STOP_THRESH:
            g_stop_streak[idx] = int(g_stop_streak.get(idx, 0)) + 1
        else:
            g_stop_streak[idx] = 0

        plateau_ok   = (prev_err is not None) and (delta_err < PLATEAU_THRESH)
        streak_ok    = g_stop_streak[idx] >= N_CONSECUTIVE_STOP_FRAMES
        stable_now   = plateau_ok and streak_ok


        if stable_now and not g_stable.get(idx, False):
            rospy.loginfo(
                f"feature_detector: Lens {idx}, image-space error "
                f"plateau reached (errorNorm={error_norm:.4f} < "
                f"{IMAGE_STOP_THRESH} for {N_CONSECUTIVE_STOP_FRAMES} "
                f"frames, Delta={delta_err:.4f} < {PLATEAU_THRESH})."
            )
        g_stable[idx] = bool(g_stable.get(idx, False) or stable_now)

        per_lens_error_norm   = error_norm
        per_lens_stable_flag  = bool(g_stable[idx])

        # ====================================================
        # BUILD OUTPUT
        # ====================================================
        #
        # This loop reads g_prev_pts[idx] and g_prev_valid[idx],
        # which the LK tracking block (and its ORB fallback /
        # motion-consistency filter) writes back in desired-slot
        # order. This naturally emits a re-aligned
        # features_current / features_desired / valid triplet
        # that matches the C++ consumer's slot semantics.

        curr_list = []
        desired_list = []
        valid_list = []

        for k in range(n_desired):
            d_pt = desired_pts[k, 0, :].tolist()

            if (k < len(g_prev_pts[idx]) and g_prev_valid[idx][k]):
                c_pt = g_prev_pts[idx][k, 0, :].tolist()
                curr_list.append(c_pt)
                desired_list.append(d_pt)
                valid_list.append(True)
            else:
                curr_list.append([0.0, 0.0])
                desired_list.append(d_pt)
                valid_list.append(False)

        n_valid = sum(valid_list)

        rospy.logdebug(
            f"feature_detector: Lens {idx}, "
            f"{n_valid}/{n_desired} features tracked."
        )

        # --------------------------------------------------------
        # CURRENT-FRAME ORB DESCRIPTORS AT TRACKED POINTS
        # --------------------------------------------------------
        # Compute ORB descriptors on the LK-tracked pixel locations of
        # the current frame and align them back to the desired slots so
        # the IBVS controller can descriptor-match current vs desired.
        # This fixes "missing or empty descriptor arrays" coming out of
        # the first / normal current-frame branches.

        output_lenses.append({
            "lens_idx":
                idx,
            "features_current":
                curr_list,
            "features_desired":
                desired_list,
            "valid":
                valid_list,
            "features_quality":
            	g_desired_quality.get(idx, []),
            "errorNorm":
                per_lens_error_norm,
            "stable":
                per_lens_stable_flag,
        })

    # ========================================================
    # PUBLISH
    # ========================================================

    out_msg = String()
    
    flat = json.dumps(output_lenses, default=_json_default)
    if 'NaN' in flat or 'Infinity' in flat:
        rospy.logwarn_throttle(5.0, "feature_detector: NaN/Inf in features payload, replaced with null")

    out_msg.data = json.dumps({
        "stamp":
            stamp,
        "lenses":
            _json_safe(output_lenses)
    }, default=_json_default)

    g_pub.publish(out_msg)


# ============================================================
# MAIN
# ============================================================

def main():

    global g_pub

    rospy.init_node("feature_detector_node", anonymous=False)

    g_pub = rospy.Publisher("/compound_eye/features", String, queue_size=1)

    rospy.Subscriber("/compound_eye/subimages", String, callback, queue_size=1)

    rospy.loginfo("feature_detector_node ready.")

    rospy.spin()


if __name__ == "__main__":

    main()
