#!/usr/bin/env python3
"""
click_probe.py
==============
Interactive probe for the central lens (lens 9, q=0, r=0) of the
compound eye composite image.

- Displays the current central sub-image, upscaled for easy clicking.
- On each mouse click, prints to the terminal:
    * the received pixel coordinates (u_rx, v_rx)
    * the BGR value at that pixel
    * the normalised coordinates x_rx, y_rx (received frame)
    * the physical normalised coordinates x_phys, y_phys
      (= -x_rx, -y_rx, matching MIRROR_LENS_IMAGE=true in the controller)
    * the 2x6 interaction matrix L(x_phys, y_phys, Z_CONSTANT)
      ready to copy-paste.
- Press 'q' or ESC to quit.

Assumes the composite image is published on /compound_eye/composite_image.
Uses the same hex-grid, intrinsics, and constants as compound_eye_controller.cpp.
"""
import numpy as np
import rospy
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# -- Constants -- must match compound_eye_controller.cpp ---------------------
NUM_LENSES   = 19
HEX_SIDE     = 2
CELL_SIZE    = 96
HEX_PITCH    = 129
CAM_FU       = 151.23
CAM_FV       = 151.23
CAM_CU       = 48.0
CAM_CV       = 48.0
Z_CONSTANT   = 1.0
MIRROR_LENS_IMAGE = True

DISPLAY_SCALE = 5   # upscale factor for easier clicking

# -- Hex grid (same iteration order as the controller) ----------------------
def build_hex_grid(side):
    coords = []
    for q in range(-side, side + 1):
        for r in range(-side, side + 1):
            s = -q - r
            if abs(q) <= side and abs(r) <= side and abs(s) <= side:
                coords.append((q, r))
    return coords

HEX_COORDS = build_hex_grid(HEX_SIDE)
assert len(HEX_COORDS) == NUM_LENSES, \
    f"Hex grid produced {len(HEX_COORDS)} entries, expected {NUM_LENSES}"

def hex_to_pixel(q, r, pitch, cols, rows):
    cx = pitch * (q + r * 0.5)
    cy = pitch * (r * np.sqrt(3.0) / 2.0)
    return int(round(cx + cols / 2.0)), int(round(cy + rows / 2.0))

CENTRE_IDX = next(i for i, (q, r) in enumerate(HEX_COORDS) if q == 0 and r == 0)
print(f"[click_probe] Centre lens index = {CENTRE_IDX}, "
      f"hex (q, r) = {HEX_COORDS[CENTRE_IDX]}")

# -- Interaction matrix (identical to controller) --------------------------
def interaction_matrix(x, y, Z):
    invZ = 1.0 / Z
    L = np.zeros((2, 6), dtype=np.float64)
    L[0, 0] = -invZ; L[0, 1] =  0.0;   L[0, 2] = x * invZ
    L[0, 3] =  x * y; L[0, 4] = -(1.0 + x * x); L[0, 5] = y
    L[1, 0] =  0.0;   L[1, 1] = -invZ; L[1, 2] = y * invZ
    L[1, 3] =  1.0 + y * y; L[1, 4] = -x * y; L[1, 5] = -x
    return L

# -- Shared state -----------------------------------------------------------
latest_sub = None       # 96x96 BGR crop of the central lens
bridge     = CvBridge()

# -- Subscriber -------------------------------------------------------------
def composite_callback(msg):
    global latest_sub
    try:
        img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    except Exception as e:
        rospy.logerr(f"[click_probe] cv_bridge: {e}")
        return

    h, w = img.shape[:2]
    q, r = HEX_COORDS[CENTRE_IDX]
    px, py = hex_to_pixel(q, r, HEX_PITCH, w, h)
    x0 = px - CELL_SIZE // 2
    y0 = py - CELL_SIZE // 2
    if x0 < 0 or y0 < 0 or x0 + CELL_SIZE > w or y0 + CELL_SIZE > h:
        rospy.logwarn_throttle(5.0,
            "[click_probe] Composite too small for centre crop.")
        return

    latest_sub = img[y0:y0 + CELL_SIZE, x0:x0 + CELL_SIZE].copy()

# -- Mouse callback ---------------------------------------------------------
def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if latest_sub is None:
        return

    # (x, y) are in the displayed, upscaled image
    u = x / float(DISPLAY_SCALE)
    v = y / float(DISPLAY_SCALE)

    ui = int(round(u))
    vi = int(round(v))
    if ui < 0 or ui >= CELL_SIZE or vi < 0 or vi >= CELL_SIZE:
        return

    b, g, r = latest_sub[vi, ui]

    # -- Received-frame normalised coordinates ------------------------------
    x_rx = (u - CAM_CU) / CAM_FU
    y_rx = (v - CAM_CV) / CAM_FV

    # -- Physical (un-mirrored) coordinates ---------------------------------
    if MIRROR_LENS_IMAGE:
        x_phys = -x_rx
        y_phys = -y_rx
    else:
        x_phys = x_rx
        y_phys = y_rx

    # -- Interaction matrix at this point -----------------------------------
    L = interaction_matrix(x_phys, y_phys, Z_CONSTANT)

    print("=" * 68)
    print(f"[click_probe] Click detected")
    print(f"  received pixel (u_rx, v_rx) = ({u:7.3f}, {v:7.3f})")
    print(f"  nearest integer             = ({ui:5d},   {vi:5d})")
    print(f"  BGR                         = ({b:3d}, {g:3d}, {r:3d})")
    print(f"  ---")
    print(f"  x_rx   = (u_rx - CU) / FU = {x_rx:+.6f}")
    print(f"  y_rx   = (v_rx - CV) / FV = {y_rx:+.6f}")
    if MIRROR_LENS_IMAGE:
        print(f"  x_phys = -x_rx            = {x_phys:+.6f}")
        print(f"  y_phys = -y_rx            = {y_phys:+.6f}")
    else:
        print(f"  x_phys = x_rx             = {x_phys:+.6f}")
        print(f"  y_phys = y_rx             = {y_phys:+.6f}")
    print(f"  ---")
    print(f"  L(x_phys, y_phys, Z={Z_CONSTANT}) [2x6]:")
    for row in L:
        print("    [" + "  ".join(f"{val:+9.6f}" for val in row) + " ]")
    print("=" * 68)

# -- Main loop --------------------------------------------------------------
def main():
    rospy.init_node("click_probe", anonymous=True)

    rospy.Subscriber("/compound_eye/composite_image", Image,
                     composite_callback, queue_size=1)

    win = "Central lens (lens 9) -- click to probe, q to quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    print("[click_probe] Ready. Click any pixel in the central lens window.")
    print("              Terminal will show the pixel values and derived")
    print("              normalised coordinates + interaction matrix.")
    print("              Press 'q' or ESC to quit.")

    rate = rospy.Rate(20)
    while not rospy.is_shutdown():
        if latest_sub is not None:
            big = cv2.resize(
                latest_sub,
                (CELL_SIZE * DISPLAY_SCALE, CELL_SIZE * DISPLAY_SCALE),
                interpolation=cv2.INTER_NEAREST)

            # Centre crosshair (helps orient yourself relative to (cu, cv))
            c_pix = (CELL_SIZE * DISPLAY_SCALE) // 2
            cv2.drawMarker(big, (c_pix, c_pix), (0, 255, 0),
                           cv2.MARKER_CROSS, 24, 1)
            cv2.circle(big, (c_pix, c_pix), 3, (0, 255, 0), 1)

            # 10-px gridlines (in the original 96x96 pixel space)
            step_px = 10 * DISPLAY_SCALE
            for k in range(1, CELL_SIZE // 10):
                pos = k * step_px
                cv2.line(big, (pos, 0), (pos, big.shape[0]), (80, 80, 80), 1)
                cv2.line(big, (0, pos), (big.shape[1], pos), (80, 80, 80), 1)

            # White border
            cv2.rectangle(big, (0, 0),
                          (big.shape[1] - 1, big.shape[0] - 1),
                          (255, 255, 255), 1)

            cv2.imshow(win, big)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break
        rate.sleep()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()