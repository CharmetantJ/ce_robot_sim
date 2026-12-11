#!/usr/bin/env python3

import os
import cv2
import numpy as np
import torch


# ============================================================
# PARAMETERS
# ============================================================

LENS_DIR = (
    "/home/justin/catkin_ws/src/robot_sim/experiments/"
    "per_lens_images/tmp_init_lowres"
)

LENS_PATTERN = "compound_eye_lens_{}.png"

NUM_LENSES = 19

MODEL_TYPE = "MiDaS_small"

# These are the SAME values used in your ROS depth estimator.
DEPTH_SHIFT = 0.01
TRUE_DIST_M = 1.1
EROSION_PIX = 3 # Erosion in pixels at the border of the lens image

# Circular lens parameters
CIRCLE_RADIUS_RATIO = 0.90

# Hexagonal layout of the compound eye.
# Row-by-row, as specified.
LENS_LAYOUT = [
    [7, 12, 16],
    [3, 8, 13, 17],
    [0, 4, 9, 14, 18],
    [1, 5, 10, 15],
    [2, 6, 11],
]

# Display scaling (lens images are small, e.g. 96x96)
CELL_SCALE = 1

# Padding between tiles in the mosaic (pixels, post-scaling)
CELL_PAD = 6

# Mosaic background colour (BGR)
BG_COLOR = (25, 25, 25)


# ============================================================
# LOAD MiDaS
# ============================================================

print("Loading MiDaS...")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

model = torch.hub.load(
    "intel-isl/MiDaS",
    MODEL_TYPE,
    trust_repo=True
)

model.to(device)
model.eval()

# Same transform selection as depth_estimator_node.py
transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms",
    trust_repo=True
)

if MODEL_TYPE in ("DPT_Large", "DPT_Hybrid"):
    transform = transforms.dpt_transform
else:
    transform = transforms.small_transform

print("MiDaS loaded.")


# ============================================================
# HELPERS
# ============================================================

def create_circular_mask(height, width):
    """
    Create a circular validity mask for the lens image.

    True  = valid lens pixels
    False = black/outside-lens pixels
    """

    center_x = width / 2.0
    center_y = height / 2.0

    radius = min(width, height) / 2.0
    radius *= CIRCLE_RADIUS_RATIO

    y, x = np.ogrid[:height, :width]

    distance_squared = (
        (x - center_x) ** 2 +
        (y - center_y) ** 2
    )

    mask = distance_squared <= radius ** 2

    return mask
    
def erode_mask(mask, px=3):
    m = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    m = cv2.erode(m, k)
    return m > 0

def estimate_raw_disp(bgr_img):
    """
    Run MiDaS on the lens image, with masked re-normalization to suppress
    the influence of pixels outside the circular aperture.

    Returns:
        disp       : (H,W) float32 raw disparity at the input resolution
        mask       : (H,W) bool aperture mask in the same coordinate system
    """
    h, w = bgr_img.shape[:2]
    mask = create_circular_mask(h, w)

    # Feed the RAW image (with black border), not a mean-filled version.
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    inp = transform(rgb).to(device)

    # Resize the aperture mask to the tensor's spatial size.
    mask_t = torch.from_numpy(mask.astype(np.float32)).to(device)
    mask_t = mask_t.unsqueeze(0).unsqueeze(0)
    mask_resized = torch.nn.functional.interpolate(
        mask_t, size=inp.shape[-2:], mode="nearest"
    ).squeeze(0).squeeze(0)
    valid_tensor_mask = mask_resized > 0.5

    # Re-normalize the tensor using statistics computed ONLY over the mask.
    NORM_EPS = 1e-6
    n_valid = int(valid_tensor_mask.sum().item())
    if n_valid > 0:
        valid_pixels = inp[:, :, valid_tensor_mask]            # (1,C,n_valid)
        masked_mean = valid_pixels.mean(dim=2, keepdim=True).unsqueeze(-1)
        masked_std  = (valid_pixels.std(dim=2, keepdim=True, unbiased=False)
                       + NORM_EPS).unsqueeze(-1)
        inp = (inp - masked_mean) / masked_std

    # Zero out the outside-mask pixels so they cannot leak into the model.
    inp = inp * valid_tensor_mask

    with torch.no_grad():
        disp = model(inp)
        disp = torch.nn.functional.interpolate(
            disp.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False
        ).squeeze().cpu().numpy()

    return disp.astype(np.float32), mask


def depth_from_disp(disp, mask, calib_scale):
    """
    Convert raw disparity to depth using a given CALIB_SCALE.

    Matches depth_estimator_node.py:
      - invalid disparity inside the mask -> safe_disp = 1.0
      - outside the mask                  -> depth = 0.0
      - mean_depth computed over final valid (positive, finite) pixels
    """
    valid_disp = mask & np.isfinite(disp) & (disp > DEPTH_SHIFT)
    if not np.any(valid_disp):
        raise RuntimeError("MiDaS returned no valid depth inside lens aperture.")

    safe_disp = np.where(valid_disp, disp, 1.0)
    depth = calib_scale / safe_disp

    depth[~mask] = 0.0
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

    final_valid = mask & np.isfinite(depth) & (depth > 0.0)
    mean_depth = float(np.mean(depth[final_valid])) if np.any(final_valid) else 0.0

    return depth, mean_depth


def colorize_depth(depth, mask):
    valid = mask & np.isfinite(depth) & (depth > 0.0)
    if not np.any(valid):
        return np.zeros(depth.shape + (3,), dtype=np.uint8), 0.0, 0.0

    vals = depth[valid]
    
    # Percentile range instead of absolute min/max.
    # 1% and 99% clip the outliers at the mask boundary.
    lo = float(np.percentile(vals, 1.0))
    hi = float(np.percentile(vals, 99.0))
    if hi - lo < 1e-9:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    
    depth_vis = np.zeros(depth.shape, dtype=np.uint8)
    span = hi-lo
    if span > 1e-9:
        depth_vis[valid] = np.clip(
            (depth[valid] - lo) / span * 255.0, 0.0, 255.0
        ).astype(np.uint8)

    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
    depth_color[~mask] = (0, 0, 0)
    
    return depth_color, float(np.min(vals)), float(np.max(vals))


def annotate(tile, lens_id, depth_min, depth_max):
    """
    Draw the lens index and its depth range onto a tile.
    """

    cv2.putText(
        tile,
        "L{}".format(lens_id),
        (4, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 0),
        1,
        cv2.LINE_AA
    )

    label = "{:.2f}-{:.2f}".format(depth_min, depth_max)

    cv2.putText(
        tile,
        label,
        (4, tile.shape[0] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return tile


def make_missing_tile(cell_h, cell_w, lens_id):
    """
    Placeholder tile for a lens image that failed to load.
    """

    tile = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

    tile[:] = (40, 40, 60)

    cv2.putText(
        tile,
        "L{}".format(lens_id),
        (4, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        tile,
        "MISSING",
        (4, cell_h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 0, 255),
        1,
        cv2.LINE_AA
    )

    return tile


def build_mosaic(tiles_by_id, cell_h, cell_w):
    """
    Assemble the per-lens tiles into the hexagonal layout,
    with each row horizontally centred.
    """

    max_cols = max(len(row) for row in LENS_LAYOUT)

    mosaic_w = (
        max_cols * cell_w +
        (max_cols + 1) * CELL_PAD
    )

    mosaic_h = (
        len(LENS_LAYOUT) * cell_h +
        (len(LENS_LAYOUT) + 1) * CELL_PAD
    )

    mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)

    mosaic[:] = BG_COLOR

    for row_idx, row in enumerate(LENS_LAYOUT):

        row_width = (
            len(row) * cell_w +
            (len(row) - 1) * CELL_PAD
        )

        x_start = (mosaic_w - row_width) // 2

        y = CELL_PAD + row_idx * (cell_h + CELL_PAD)

        for col_idx, lens_id in enumerate(row):

            x = x_start + col_idx * (cell_w + CELL_PAD)

            tile = tiles_by_id.get(lens_id)

            if tile is None:
                tile = make_missing_tile(cell_h, cell_w, lens_id)

            mosaic[y:y + cell_h, x:x + cell_w] = tile

    return mosaic


# ============================================================
# PROCESS ALL LENSES
# ============================================================

depth_tiles = {}
image_tiles = {}

cell_h = None
cell_w = None

print()

# ============================================================
# PASS 1 — run MiDaS once per lens and collect global statistics
# ============================================================
cached = {}          # lens_id -> (bgr_img, disp, mask)
total_inv_disp = 0.0
total_valid_px = 0

print()
print("Pass 1/2: estimating raw disparity for all lenses...")
print()

for lens_id in range(NUM_LENSES):
    path = os.path.join(LENS_DIR, LENS_PATTERN.format(lens_id))
    bgr_img = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr_img is None:
        print("{:>5}  MISSING".format(lens_id))
        continue

    disp, mask = estimate_raw_disp(bgr_img)
    cached[lens_id] = (bgr_img, disp, mask)

    valid_disp = mask & np.isfinite(disp) & (disp > DEPTH_SHIFT)
    if np.any(valid_disp):
        # Accumulate sum(1/disp) and valid pixel count for the global scale.
        total_inv_disp += float(np.sum(1.0 / disp[valid_disp]))
        total_valid_px += int(np.sum(valid_disp))

if total_valid_px == 0:
    raise RuntimeError("No valid disparity across any lens.")

global_inv_disp_mean = total_inv_disp / total_valid_px
CALIB_SCALE_GLOBAL   = TRUE_DIST_M / global_inv_disp_mean

print()
print("Global calibration:")
print("  mean(1/disp) across all lenses = {:.6f}".format(global_inv_disp_mean))
print("  TRUE_DIST_M                    = {:.6f} m".format(TRUE_DIST_M))
print("  CALIB_SCALE_GLOBAL             = {:.6f}".format(CALIB_SCALE_GLOBAL))
print()

# ============================================================
# PASS 2 — apply the global scale and build the mosaics
# ============================================================
depth_tiles = {}
image_tiles = {}
cell_h = None
cell_w = None

print("Pass 2/2: converting disparity to depth and building mosaics...")
print()
header = "{:>5}  {:>12}  {:>10}  {:>10}  {:>12}".format(
    "lens", "mean(1/d)", "min_depth", "max_depth", "mean_depth"
)
print(header)
print("-" * len(header))

for lens_id in range(NUM_LENSES):
    if lens_id not in cached:
        continue

    bgr_img, disp, mask = cached[lens_id]

    depth, mean_depth = depth_from_disp(disp, mask, CALIB_SCALE_GLOBAL)
    
    display_mask = erode_mask(mask,px=EROSION_PIX)
    depth_color, depth_min, depth_max = colorize_depth(depth, display_mask)

    # Per-lens raw mean(1/disp) for reporting.
    valid_disp = mask & np.isfinite(disp) & (disp > DEPTH_SHIFT)
    lens_inv_disp_mean = (
        float(np.mean(1.0 / disp[valid_disp])) if np.any(valid_disp) else 0.0
    )

    print("{:>5}  {:>12.4f}  {:>10.4f}  {:>10.4f}  {:>12.4f}".format(
        lens_id, lens_inv_disp_mean, depth_min, depth_max, mean_depth
    ))

    h, w = bgr_img.shape[:2]
    disp_h = int(round(h * CELL_SCALE))
    disp_w = int(round(w * CELL_SCALE))

    depth_tile = cv2.resize(depth_color, (disp_w, disp_h),
                            interpolation=cv2.INTER_NEAREST)
    image_tile = cv2.resize(bgr_img, (disp_w, disp_h),
                            interpolation=cv2.INTER_NEAREST)

    depth_tile = annotate(depth_tile, lens_id, depth_min, depth_max)
    cv2.putText(image_tile, "L{}".format(lens_id), (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    depth_tiles[lens_id] = depth_tile
    image_tiles[lens_id] = image_tile

    if cell_h is None:
        cell_h = disp_h
        cell_w = disp_w


if cell_h is None:
    raise RuntimeError(
        "No lens images could be loaded from:\n" + LENS_DIR
    )


# ============================================================
# BUILD AND DISPLAY MOSAICS
# ============================================================

depth_mosaic = build_mosaic(depth_tiles, cell_h, cell_w)
image_mosaic = build_mosaic(image_tiles, cell_h, cell_w)

def fit_to_screen(img, max_h=800, max_w=1600):
    h, w = img.shape[:2]
    scale = min(max_h / h, max_w / w, 1.0)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)

cv2.imshow("Compound eye - original lenses", fit_to_screen(image_mosaic))
cv2.imshow("Compound eye - MiDaS depth",       fit_to_screen(depth_mosaic))

#cv2.imshow("Compound eye - original lenses", image_mosaic)
#cv2.imshow("Compound eye - MiDaS depth", depth_mosaic)

print()
print("Press any key to close the windows.")

cv2.waitKey(0)

cv2.destroyAllWindows()
