#!/home/justin/catkin_ws/src/robot_sim/experiment/compound_eye/scripts/midas_env/bin/python
"""
depth_estimator_node.py
========================
ROS node that receives cropped lens sub-images and returns per-pixel
relative depth estimates using MiDaS (Ranftl et al., 2020), a
transfer-learning-based monocular depth estimator in the same spirit as
the Alhashim & Wonka (2018) paper referenced in the project.

MiDaS is loaded via torch.hub (requires internet on first run to download
weights, then cached locally). Three model sizes are available:
  - "MiDaS_small"   : fastest, least accurate (~50ms/image on CPU)
  - "DPT_Hybrid"    : balanced
  - "DPT_Large"     : most accurate, slowest

For 32×32 or 64×64 sub-images, "MiDaS_small" is recommended since the
input resolution is already very low and the larger models don't add
meaningful accuracy at this scale.

IMPORTANT: MiDaS outputs INVERSE depth (disparity), not metric depth.
To get approximate metric depth Z from the output d:
    Z ≈ scale / (d + shift)
where scale and shift are scene-dependent. For IBVS, we use a fixed
scale calibrated to the expected working distance range. Alternatively,
if the robot's TCP distance to the scene is known from MoveIt, we can
use one reference point to anchor the scale. Both approaches are
implemented here; a ROS parameter selects which to use.

SUBSCRIBED TOPICS:
  /compound_eye/subimages   (std_msgs/String, JSON) — same topic as
                             feature_detector_node, both nodes subscribe

PUBLISHED TOPICS:
  /compound_eye/depth_maps  (std_msgs/String, JSON) — per-lens depth arrays

MESSAGE FORMAT (published JSON):
{
  "stamp": <float>,
  "lenses": [
    {
      "lens_idx": 0,
      "depth_map": [[Z00, Z01, ...], [Z10, ...], ...],  // HxW metres (approx)
      "mean_depth": <float>
    },
    ...
  ]
}

DEPENDENCIES: rospy, torch, numpy, cv2, json, base64
  Install: pip install torch torchvision timm --break-system-packages
           (timm is required by MiDaS DPT models)
"""

import rospy
import numpy as np
import cv2
import json
import base64
import io
from std_msgs.msg import String

# Try to import torch — give a clear error if missing
try:
    import torch
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── parameters ────────────────────────────────────────────────────────────────
MODEL_TYPE       = "MiDaS_small"   # "MiDaS_small", "DPT_Hybrid", "DPT_Large"
DEPTH_SCALE      = 1.0             # approximate scale factor: Z = DEPTH_SCALE / (disp + eps)
DEPTH_SHIFT      = 0.01            # small epsilon to avoid division by zero
CALIB_SCALE      = 1.0             # metric scale for MiDaS output: Z = CALIB_SCALE / disp

# ── global state ──────────────────────────────────────────────────────────────
g_model      = None
g_transform  = None
g_device     = None
g_pub        = None

# Calibration state
g_calib_mode             = True   # when True, logs raw(1/disp) so user can compute CALIB_SCALE
g_last_mean_depth        = None    # valid-aperture mean of metric depth (set by estimate_depth_midas)
g_last_raw_inv_disp_mean = None    # raw mean(1/disp) over valid aperture (for calib logging)

# Circular aperture mask matching the feature detector.
# The useful lens image is circular; black pixels outside it are excluded
# from MiDaS preprocessing and from depth normalization.
CELL_SIZE = 96
FEATURE_MASK_RADIUS = 38

_FEATURE_MASK = np.zeros((CELL_SIZE, CELL_SIZE), dtype=np.uint8)
cv2.circle(
    _FEATURE_MASK,
    (CELL_SIZE // 2, CELL_SIZE // 2),
    FEATURE_MASK_RADIUS,
    255,
    -1
)
_FEATURE_MASK_BOOL = _FEATURE_MASK > 0

# ── model initialisation ──────────────────────────────────────────────────────
def load_model():
    global g_model, g_transform, g_device

    if not TORCH_AVAILABLE:
        rospy.logerr("depth_estimator: torch not available. "
                     "Install with: pip install torch torchvision timm")
        return False

    rospy.loginfo(f"depth_estimator: Loading MiDaS model '{MODEL_TYPE}'...")
    try:
        g_device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g_model     = torch.hub.load("intel-isl/MiDaS", MODEL_TYPE, trust_repo=True)
        g_model.to(g_device)
        g_model.eval()

        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if MODEL_TYPE in ("DPT_Large", "DPT_Hybrid"):
            g_transform = transforms.dpt_transform
        else:
            g_transform = transforms.small_transform

        rospy.loginfo(f"depth_estimator: Model loaded on {g_device}.")
        return True
    except Exception as e:
        rospy.logerr(f"depth_estimator: Failed to load MiDaS: {e}")
        rospy.logwarn("depth_estimator: Falling back to inverse-distance heuristic.")
        return False

# ── depth estimation ──────────────────────────────────────────────────────────
def estimate_depth_midas(bgr_img):
    """
    Run MiDaS on the circularly masked lens image.

    The black region outside the circular lens aperture is excluded from the
    useful depth calculation. The published depth map remains HxW and is
    aligned with the original 96x96 lens image.

    Sets module globals g_last_mean_depth and g_last_raw_inv_disp_mean so
    callback() can publish the valid-aperture mean instead of recomputing
    over the full (zero-padded) map.
    """
    global g_last_mean_depth, g_last_raw_inv_disp_mean

    # Keep the black border in the MiDaS input
    # (it models the real physical system), but make the per-channel
    # normalization statistics mask-aware so the ~57% of zero pixels
    # outside the circular aperture do not bias MiDaS's input statistics.
    # The mask is still applied to the OUTPUT depth map as before.
    if bgr_img.shape[:2] != (CELL_SIZE, CELL_SIZE):
        raise ValueError(
            f"Expected {CELL_SIZE}x{CELL_SIZE} image, "
            f"got {bgr_img.shape[1]}x{bgr_img.shape[0]}"
        )

    # Feed MiDaS the FULL square lens image (kept black-bordered, as in the
    # real physical system). The black surround is part of the optical setup
    # and must remain in the input; however MiDaS's default per-channel
    # normalization (mean/std over the whole tensor) would be biased by the
    # ~57% of pixels that are zero. We therefore re-normalize the tensor
    # using statistics computed ONLY over pixels inside the circular
    # aperture (the valid mask). Masked pixels are left at zero after
    # normalization; they are ignored anyway because the output depth map
    # is masked before publishing.
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    inp = g_transform(rgb).to(g_device)

    # Resize the aperture mask to match the tensor's spatial size after
    # g_transform (MiDaS transforms resize to a fixed HxW, e.g. 256x256
    # for small_transform, 384x384 for dpt_transform; with our 96x96 input
    # and no random cropping these are deterministic). Use nearest-neighbour
    # so the resized mask stays binary.
    mask_t = torch.from_numpy(_FEATURE_MASK_BOOL.astype(np.float32)).to(
        g_device
    ).unsqueeze(0).unsqueeze(0)  # (1,1,H,W) float
    mask_resized = torch.nn.functional.interpolate(
        mask_t,
        size=inp.shape[-2:],
        mode="nearest"
    ).squeeze(0).squeeze(0)      # (H,W) float in {0.0, 1.0}
    valid_mask = mask_resized > 0.5

    # Recompute per-channel mean/std over ONLY the valid aperture pixels,
    # then re-normalize. This cancels the bias introduced by the black
    # border being included in MiDaS's default statistics.
    NORM_EPS = 1e-6
    n_valid = int(valid_mask.sum().item())
    if n_valid > 0:
        # inp shape: (1, C, H, W); gather pixels across H,W for each channel
        valid_pixels = inp[:, :, valid_mask]   # (1, C, n_valid)
        masked_mean = valid_pixels.mean(dim=2, keepdim=True).unsqueeze(-1)
        masked_std = (valid_pixels.std(dim=2, keepdim=True, unbiased=False) + NORM_EPS).unsqueeze(-1)
        inp = (inp - masked_mean) / masked_std
    # else: leave inp as-is (the transform's own normalization stands);
    # this branch is unreachable in practice since the 96x96 image always
    # has a large valid aperture.

    # Force masked (black-border) pixels to zero so they cannot leak into
    # MiDaS via interpolation/receptive field. They are masked again on
    # the output anyway.
    inp = inp * valid_mask

    with torch.no_grad():
        disp = g_model(inp)
        disp = torch.nn.functional.interpolate(
            disp.unsqueeze(1),
            size=bgr_img.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze().cpu().numpy()

    disp = disp.astype(np.float32)

    # Only aperture pixels participate in depth scaling.
    valid_disp = _FEATURE_MASK_BOOL & np.isfinite(disp) & (disp > DEPTH_SHIFT)

    if not np.any(valid_disp):
        raise RuntimeError("MiDaS returned no valid depth inside lens aperture.")

    safe_disp = np.where(valid_disp, disp, 1.0)
    depth = CALIB_SCALE / safe_disp

    # Calibration mode: log the raw (un-scaled) mean of 1/disp over
    # the valid aperture so the user can compute
    #     CALIB_SCALE = TRUE_DIST * mean(1/disp)
    # from a single ruler measurement and set the parameter once.
    raw_inv_disp_mean = float(np.mean((1.0 / disp[valid_disp]).astype(np.float32)))
    '''
    if g_calib_mode:
        rospy.loginfo(
            "depth_estimator: CALIBRATION raw_mean={:.6f} -> "
            "set calib_scale param to TRUE_DIST * {:.6f}".format(
                raw_inv_disp_mean, raw_inv_disp_mean
            )
        )
        '''

    # Explicitly invalidate the black outside region.
    depth[~_FEATURE_MASK_BOOL] = 0.0

    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

    # Mean over the valid (aperture-masked, finite) region of the
    # final metric output, NOT over the full array (which would be
    # diluted by zeros outside the mask).
    final_valid = _FEATURE_MASK_BOOL & np.isfinite(depth) & (depth > 0.0)
    mean_depth = (
        float(np.mean(depth[final_valid])) if np.any(final_valid) else 0.0
    )
    g_last_mean_depth = mean_depth
    g_last_raw_inv_disp_mean = raw_inv_disp_mean
    return depth.astype(np.float32)

def estimate_depth_heuristic(bgr_img):
    """
    Fallback when MiDaS is unavailable.
    Debug/testing only; not suitable for quantitative IBVS.
    """
    # Keep the fallback aligned with the circular aperture.
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = gray / 255.0

    depth = (1.0 + 0.5 * (1.0 - gray))
    depth[~_FEATURE_MASK_BOOL] = 0.0

    return depth.astype(np.float32)

def estimate_depth(bgr_img):
    # Do not silently feed bad heuristic depth into IBVS.
    # A MiDaS failure should be visible rather than producing physically
    # misleading depth values.
    if g_model is None:
        raise RuntimeError("MiDaS model is not loaded.")
    return estimate_depth_midas(bgr_img)

# ── helpers ───────────────────────────────────────────────────────────────────
def b64_to_image(b64str):
    data = base64.b64decode(b64str)
    buf  = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

# ── callback ──────────────────────────────────────────────────────────────────
def callback(msg):
    try:
        data = json.loads(msg.data)
    except json.JSONDecodeError as e:
        rospy.logerr(f"depth_estimator: JSON decode error: {e}")
        return

    stamp  = data.get("stamp", 0.0)
    lenses = data.get("lenses", [])

    output_lenses = []

    for lens_data in lenses:
        idx = lens_data["lens_idx"]
        img = b64_to_image(lens_data["image_b64"])
        if img is None:
            continue

        depth_map  = estimate_depth(img)
        # Publish the valid-aperture mean computed inside estimate_depth_midas,
        # NOT np.mean(depth_map) (which would be diluted by the zero-padded
        # border outside the circular lens aperture).
        mean_depth = g_last_mean_depth if g_last_mean_depth is not None else 0.0

        output_lenses.append({
            "lens_idx":   idx,
            "depth_map":  depth_map.tolist(),   # HxW list of floats
            "mean_depth": mean_depth
        })

    out_msg      = String()
    out_msg.data = json.dumps({
        "stamp":  stamp,
        "lenses": output_lenses
    })
    g_pub.publish(out_msg)

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    global g_pub, CALIB_SCALE, g_calib_mode
    rospy.init_node("depth_estimator_node", anonymous=False)

    
    rospy.loginfo(
        "depth_estimator: CALIB_SCALE={:.6f}, g_calib_mode={}".format(
            CALIB_SCALE, g_calib_mode
        )
    )

    # Require the MiDaS environment/model for the
    # controller-facing node. Do not silently publish heuristic depth.
    model_ok = load_model()
    if not model_ok:
        rospy.logfatal(
            "depth_estimator: MiDaS could not be loaded. "
            "Start this node with the Python virtual environment containing "
            "torch/torchvision."
        )
        return

    g_pub = rospy.Publisher("/compound_eye/depth_maps", String, queue_size=1)
    rospy.Subscriber("/compound_eye/subimages", String, callback, queue_size=1)

    rospy.loginfo("depth_estimator_node ready.")
    rospy.spin()

if __name__ == "__main__":
    main()
