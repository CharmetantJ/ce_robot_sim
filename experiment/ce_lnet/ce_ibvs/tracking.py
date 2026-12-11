import rospy
import cv2
import numpy as np
import json
import base64
import math
from std_msgs.msg import String

# ============================================================
# PARAMETERS
# ============================================================

MAX_FEATURES  = 30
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
        print(f"feature_detector: LK tracking error 1")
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
        print(f"feature_detector: LK tracking error 2")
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
    
def preprocess_gray(gray):
    """Enhance local grayscale contrast before feature processing.

    CLAHE (contrast-limited adaptive histogram equalization) is applied
    after resizing so the detector sees more consistent local contrast
    across both input frames.  This intentionally does not modify the
    BGR image used by color verification or visualization.
    """
    return g_clahe.apply(gray)
    
def track_goal_to_sample(goal_bgr, goal_pts, goal_desc, goal_kept_idx,
                          sample_bgr):
    """Track goal features into the sample image via the exact pipeline
    used by feature_detector_node. Returns:
        uv      : (M, 2) float32 -- tracked positions, or (0, 0) for invalid
        valid   : (M,) bool
    """
    goal_gray_raw = cv2.cvtColor(goal_bgr, cv2.COLOR_BGR2GRAY)
    sample_gray_raw = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2GRAY)
    sample_gray_clahe = preprocess_gray(sample_gray_raw)

    M = len(goal_pts)
    previous_valid = np.ones(M, dtype=bool)
    tracked, valid = track_lk(goal_gray_raw, sample_gray_raw,
                               goal_bgr, sample_bgr,
                               goal_pts, previous_valid)

    n_tracked = int(valid.sum())
    if (n_tracked < int(FALLBACK_TRIGGER_FRACTION * M)
            and goal_desc is not None and len(goal_desc) > 0):
        fresh_pts = detect_features(sample_gray_clahe)
        if fresh_pts is not None and len(fresh_pts) > 0:
            _, fresh_desc, fresh_kept, _ = compute_descriptors(
                sample_gray_clahe, fresh_pts)
            if fresh_desc is not None and len(fresh_desc) > 0:
                tracked_disp = (np.linalg.norm(tracked[valid, 0, :] - goal_pts[valid, 0, :], axis=1)
                                if n_tracked > 0 else [])
                fallback_max = (ORB_FALLBACK_DISPLACEMENT_SCALE * float(np.median(tracked_disp))
                                if len(tracked_disp) > 0 else 60.0)
                matches = mutual_ratio_matches(fresh_desc, goal_desc,
                                                fresh_pts, goal_pts,
                                                fresh_kept, goal_kept_idx,
                                                fallback_max)
                previously_valid = valid.copy()
                valid[:] = False
                used_f, used_s = set(), set()
                for fresh_idx, slot, dist, disp in matches:
                    if fresh_idx in used_f or slot in used_s:
                        continue
                    used_f.add(fresh_idx); used_s.add(slot)
                    tracked[slot] = fresh_pts[fresh_idx]
                    valid[slot] = True
                valid = valid | previously_valid

    new_pts = goal_pts.copy()
    for k in range(M):
        if valid[k]:
            new_pts[k] = tracked[k]
    valid = filter_by_motion_consistency(goal_pts, new_pts, valid)

    uv = np.zeros((M, 2), dtype=np.float32)
    for k in range(M):
        if valid[k]:
            uv[k] = new_pts[k, 0, :]
    return uv, valid
