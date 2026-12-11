#!/usr/bin/env python3

import cv2
import numpy as np


# ============================================================
# PARAMETERS
# ============================================================

# Change this to test another lens.
LENS_IDX = 7

IMAGE_PATH = (
    "/home/justin/catkin_ws/src/robot_sim/experiment/"
    "compound_eye/tmp_beforeFOVchange/compound_eye_lens_"
    + str(LENS_IDX)
    + ".png"
)

MAX_FEATURES  = 20
QUALITY_LEVEL = 0.01
MIN_DISTANCE  = 5

# Circular feature region
_MASK_RADIUS = 40
_CELL_SIZE = 96

# Texture filtering
TEXTURE_WINDOW_SIZE = 7
MIN_TEXTURE_STD = 5.0

# ============================================================
# CREATE CIRCULAR MASK
# ============================================================

_mask = np.zeros(
    (_CELL_SIZE, _CELL_SIZE),
    dtype=np.uint8
)

cv2.circle(
    _mask,
    (_CELL_SIZE // 2, _CELL_SIZE // 2),
    _MASK_RADIUS,
    255,
    -1
)

# ============================================================
# TEXTURE CHECK
# ============================================================

def feature_has_texture(gray, pt, window_size=TEXTURE_WINDOW_SIZE, min_std=MIN_TEXTURE_STD):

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
# This is the same procedure as detect_features()
# in your ROS feature_detector_node.py
# ============================================================

def detect_features(gray):
    """
    Run Shi-Tomasi corner detection only inside the
    inner circular region of the lens.
    """

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=3,
        mask=_mask
    )

    if pts is None:
        return (np.zeros((0, 1, 2), dtype=np.float32), np.zeros((0, 1, 2), dtype=np.float32), np.zeros((0, 1, 2), dtype=np.float32))
        
    shi_tomasi_pts = pts.copy()

    # Subpixel refinement
    criteria = (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        20,
        0.01
    )

    pts = cv2.cornerSubPix(
        gray,
        pts,
        (3, 3),
        (-1, -1),
        criteria
    )
    
    # Circular boundary filtering
    circular_pts = []
    
    cx = _CELL_SIZE / 2.0
    cy = _CELL_SIZE / 2.0

    for pt in pts:

        x = pt[0, 0]
        y = pt[0, 1]

        # Circular boundary check
        distance = np.sqrt(
            (x - cx) ** 2 +
            (y - cy) ** 2
        )

        if distance <= _MASK_RADIUS:
            circular_pts.append(pt)

    if len(circular_pts) == 0:

        return (
            shi_tomasi_pts,
            np.zeros((0, 1, 2), dtype=np.float32),
            np.zeros((0, 1, 2), dtype=np.float32)
        )

    circular_pts = np.array(
        circular_pts,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    
    # Teexture filtering
    texture_pts = []

    for pt in circular_pts:

        if feature_has_texture(gray, pt):
            texture_pts.append(pt)

    if len(texture_pts) == 0:

        return (
            shi_tomasi_pts,
            circular_pts,
            np.zeros((0, 1, 2), dtype=np.float32)
        )

    texture_pts = np.array(
        texture_pts,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    return (
        shi_tomasi_pts,
        circular_pts,
        texture_pts
    )


# ============================================================
# LOAD IMAGE
# ============================================================

print()
print("========================================")
print(" Compound Eye Feature Detection Test")
print("========================================")
print()

print("Loading image:")
print(IMAGE_PATH)

image = cv2.imread(
    IMAGE_PATH,
    cv2.IMREAD_COLOR
)

if image is None:
    raise RuntimeError(
        "Could not load image:\n" + IMAGE_PATH
    )

height, width = image.shape[:2]

print()
print("Image size:", width, "x", height)

if width != _CELL_SIZE or height != _CELL_SIZE:
    print()
    print("WARNING:")
    print(
        "Image is not 96x96. The mask from the ROS "
        "algorithm is 96x96."
    )


# ============================================================
# CONVERT TO GRAYSCALE
# ============================================================

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)


# ============================================================
# DETECT FEATURES
# ============================================================

shi_pts, circular_pts, texture_pts = detect_features(gray)

n_shi = len(shi_pts)
n_circular = len(circular_pts)
n_texture = len(texture_pts)

# ============================================================
# DISPLAY THREE NUMBERS
# ============================================================

print()
print("----------------------------------------")
print("FEATURE DETECTION RESULTS")
print("----------------------------------------")

print(
    "1. Shi-Tomasi detections:        {}"
    .format(n_shi)
)

print(
    "2. After circular filtering:     {}"
    .format(n_circular)
)

print(
    "3. After texture filtering:      {}"
    .format(n_texture)
)

print("----------------------------------------")
print()


# ============================================================
# PRINT FINAL FEATURE POSITIONS
# ============================================================

if n_texture == 0:

    print("No features passed the final filtering.")

else:

    print("Final feature positions:")
    print()

    for i, pt in enumerate(texture_pts):

        x = float(pt[0, 0])
        y = float(pt[0, 1])

        print(
            "Feature {:2d}:  x = {:7.2f},  y = {:7.2f}"
            .format(i, x, y)
        )



# ============================================================
# DRAW FINAL FEATURES
# ============================================================

display = image.copy()

# Draw the 38 px feature boundary
cv2.circle(
    display,
    (_CELL_SIZE // 2, _CELL_SIZE // 2),
    _MASK_RADIUS,
    (255, 255, 0),
    1
)


# Draw final accepted features
for i, pt in enumerate(texture_pts):

    x = int(round(pt[0, 0]))
    y = int(round(pt[0, 1]))

    # Red dot
    cv2.circle(
        display,
        (x, y),
        3,
        (0, 0, 255),
        -1
    )

    # Feature index
    cv2.putText(
        display,
        str(i),
        (x + 4, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (0, 255, 0),
        1,
        cv2.LINE_AA
    )


# ============================================================
# DISPLAY INFORMATION ON IMAGE
# ============================================================

text1 = "Shi-Tomasi: {}".format(n_shi)
text2 = "Circular: {}".format(n_circular)
text3 = "Texture: {}".format(n_texture)

cv2.putText(
    display,
    text1,
    (3, 12),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.32,
    (0, 255, 0),
    1,
    cv2.LINE_AA
)

cv2.putText(
    display,
    text2,
    (3, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.32,
    (0, 255, 0),
    1,
    cv2.LINE_AA
)

cv2.putText(
    display,
    text3,
    (3, 38),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.32,
    (0, 255, 0),
    1,
    cv2.LINE_AA
)


# ============================================================
# DISPLAY IMAGE
# ============================================================

cv2.imshow(
    "Feature Detection",
    display
)

print()
print("Yellow circle = 38 px feature region.")
print("Red dots = final accepted features.")
print("Green numbers = feature indices.")
print()
print("Press any key to close the window.")

cv2.waitKey(0)

cv2.destroyAllWindows()
