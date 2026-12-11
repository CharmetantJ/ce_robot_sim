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
from std_msgs.msg import String

# Try to import torch — give a clear error if missing
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── parameters ────────────────────────────────────────────────────────────────
MODEL_TYPE       = "MiDaS_small"   # "MiDaS_small", "DPT_Hybrid", "DPT_Large"
DEPTH_SHIFT      = 0.01            # small epsilon to avoid division by zero
CIRCLE_RADIUS_RATIO = 0.9	    # mask radius as fraction of min(w,h)/2
TRUE_DIST_M = 1.0   		    # target global mean depth per message

# ── global state ──────────────────────────────────────────────────────────────
g_model      = None
g_transform  = None
g_device     = None
g_pub        = None

# Calibration state
#Fixed calibration scale, computed ONCE from the first message and
# reused for every subsequent message. When None, the next message
# triggers calibration.
CALIB_SCALE_GLOBAL = None

g_calib_mode             = True   # when True, logs raw(1/disp) so user can compute TRUE_DIST_M
g_last_mean_depth        = None    # valid-aperture mean of metric depth (set by estimate_depth_midas)
g_last_raw_inv_disp_mean = None    # raw mean(1/disp) over valid aperture (for calib logging)

# Circular aperture mask matching the feature detector.
# The useful lens image is circular; black pixels outside it are excluded
# from MiDaS preprocessing and from depth normalization.

def create_circular_mask(height, width):
    center_x = width  / 2.0
    center_y = height / 2.0
    radius = min(width, height) / 2.0 * CIRCLE_RADIUS_RATIO
    y, x = np.ogrid[:height, :width]
    d2 = (x - center_x) ** 2 + (y - center_y) ** 2
    return d2 <= radius ** 2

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
def estimate_raw_disp(bgr_img):
    """Run MiDaS on one lens image. Returns (disp, mask)."""
    h, w = bgr_img.shape[:2]
    mask = create_circular_mask(h, w)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    inp = g_transform(rgb).to(g_device)

    mask_t = torch.from_numpy(mask.astype(np.float32)).to(g_device)
    mask_t = mask_t.unsqueeze(0).unsqueeze(0)
    mask_resized = torch.nn.functional.interpolate(
        mask_t, size=inp.shape[-2:], mode="nearest"
    ).squeeze(0).squeeze(0)
    valid_tensor_mask = mask_resized > 0.5

    NORM_EPS = 1e-6
    n_valid = int(valid_tensor_mask.sum().item())
    if n_valid > 0:
        valid_pixels = inp[:, :, valid_tensor_mask]
        masked_mean = valid_pixels.mean(dim=2, keepdim=True).unsqueeze(-1)
        masked_std  = (valid_pixels.std(dim=2, keepdim=True, unbiased=False)
                       + NORM_EPS).unsqueeze(-1)
        inp = (inp - masked_mean) / masked_std

    inp = inp * valid_tensor_mask

    with torch.no_grad():
        disp = g_model(inp)
        disp = torch.nn.functional.interpolate(
            disp.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False
        ).squeeze().cpu().numpy()

    return disp.astype(np.float32), mask


# ── helpers ───────────────────────────────────────────────────────────────────
def b64_to_image(b64str):
    data = base64.b64decode(b64str)
    buf  = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

# ── callback ──────────────────────────────────────────────────────────────────
def callback(msg):
    global CALIB_SCALE_GLOBAL

    try:
        data = json.loads(msg.data)
    except json.JSONDecodeError as e:
        rospy.logerr(f"depth_estimator: JSON decode error: {e}")
        return

    stamp  = data.get("stamp", 0.0)
    lenses = data.get("lenses", [])
    is_desired = data.get("is_desired", False)

    # ---- Pass 1: disparity for every lens, accumulate global statistics ----
    cached = []           # (idx, disp, mask)
    total_inv_disp = 0.0
    total_valid_px = 0

    for lens_data in lenses:
        idx = lens_data["lens_idx"]
        img = b64_to_image(lens_data["image_b64"])
        if img is None:
            continue

        disp, mask = estimate_raw_disp(img)
        cached.append((idx, disp, mask))

        valid_disp = mask & np.isfinite(disp) & (disp > DEPTH_SHIFT)
        if np.any(valid_disp):
            total_inv_disp += float(np.sum(1.0 / disp[valid_disp]))
            total_valid_px += int(np.sum(valid_disp))

    if total_valid_px == 0:
        rospy.logwarn("depth_estimator: no valid disparity across any lens.")
        return

    # ---- Calibrate ONCE, on the first message only ----
    if CALIB_SCALE_GLOBAL is None:
        if not is_desired:
            rospy.logwarn_throttle(2.0, "depth_estimator: waiting for first is_desired=true message "
                "before calibrating: publishing Z=0 placeholders."
            )
            # Publish empty placeholder so waitForPerception() doesn't hang
            out_msg = String()
            out_msg.data = json.dumps({"stamp": stamp, "lenses": []})
            g_pub.publish(out_msg)
            return
            
        global_inv_disp_mean = total_inv_disp / total_valid_px
        CALIB_SCALE_GLOBAL   = TRUE_DIST_M / global_inv_disp_mean
        rospy.loginfo(
            "depth_estimator: CALIBRATED on desired frame. "
            "global_inv_disp_mean={:.6f}, TRUE_DIST_M={:.6f} m, "
            "CALIB_SCALE_GLOBAL={:.6f}".format(
                global_inv_disp_mean, TRUE_DIST_M, CALIB_SCALE_GLOBAL
            )
        )
    else:
        rospy.logdebug(
            "depth_estimator: using stored CALIB_SCALE_GLOBAL={:.6f}".format(
                CALIB_SCALE_GLOBAL
            )
        )

    # ---- Pass 2: depth with the global scale ----
    output_lenses = []
    for idx, disp, mask in cached:
        valid_disp = mask & np.isfinite(disp) & (disp > DEPTH_SHIFT)
        safe_disp  = np.where(valid_disp, disp, 1.0)
        depth      = CALIB_SCALE_GLOBAL / safe_disp

        depth[~mask] = 0.0
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

        final_valid = mask & np.isfinite(depth) & (depth > 0.0)
        mean_depth  = (float(np.mean(depth[final_valid]))
                       if np.any(final_valid) else 0.0)

        output_lenses.append({
            "lens_idx":   idx,
            "depth_map":  depth.astype(np.float32).tolist(),
            "mean_depth": mean_depth,
        })

    out_msg      = String()
    out_msg.data = json.dumps({"stamp": stamp, "lenses": output_lenses})
    g_pub.publish(out_msg)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    global g_pub, TRUE_DIST_M
    rospy.init_node("depth_estimator_node", anonymous=False)

    # TRUE_DIST_M: metric average depth of the calibration frame. The
    # node computes CALIB_SCALE_GLOBAL once, on the first message, so
    # that mean(depth over all valid pixels across all lenses) equals
    # this value on the calibration frame. Afterwards the same constant
    # is reused for every subsequent message.
    TRUE_DIST_M = rospy.get_param("~true_dist_m", 1.0)
    
    rospy.loginfo(
        "depth_estimator: TRUE_DIST_M={:.6f}, g_calib_mode={}".format(
            TRUE_DIST_M, g_calib_mode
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
