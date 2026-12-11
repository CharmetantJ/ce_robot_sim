#!/usr/bin/env python3
"""
depth_comparison_logger.py
===========================
Logs the discrepancy between the constant-depth assumption used by the
IBVS controller (Chaumette & Hutchinson) and the per-pixel depth actually
estimated by depth_estimator_node.py, for post-hoc analysis / thesis
justification. Purely passive -- does not affect the control loop.

Subscribes to:
    /compound_eye/depth_maps   (std_msgs/String, JSON)
        { "stamp": <float>,
          "lenses": [ { "lens_idx": <int>, "depth_map": [[float,...],...] },
                      ... ] }

Reads:
    ~/ibvs/constant_depth  (ROS param, same one used by the controller)

Writes a CSV row per received depth message with, across all lenses and
all valid (nonzero, finite) pixels pooled together:
    time, Z_constant, Z_estimated_mean, Z_estimated_median,
    Z_estimated_std, num_valid_pixels, error_mean_minus_constant
"""

import rospy
import json
import csv
import os
import numpy as np
from std_msgs.msg import String

Z_CONSTANT = 1.0
csv_writer = None
csv_file = None


def depth_callback(msg):
    global csv_writer

    try:
        data = json.loads(msg.data)
    except (json.JSONDecodeError, TypeError) as e:
        rospy.logwarn("depth_comparison_logger: failed to parse JSON (%s)", e)
        return

    stamp = data.get("stamp", rospy.get_time())
    lenses = data.get("lenses", [])

    all_valid_depths = []

    for lens in lenses:
        depth_map = lens.get("depth_map", None)
        if depth_map is None:
            continue
        arr = np.asarray(depth_map, dtype=np.float32)
        if arr.size == 0:
            continue
        valid = arr[np.isfinite(arr) & (arr > 0.0)]
        if valid.size > 0:
            all_valid_depths.append(valid)

    if not all_valid_depths:
        rospy.logwarn_throttle(5.0,
            "depth_comparison_logger: no valid depth pixels in this message.")
        return

    pooled = np.concatenate(all_valid_depths)

    mean_Z   = float(np.mean(pooled))
    median_Z = float(np.median(pooled))
    std_Z    = float(np.std(pooled))
    n_valid  = int(pooled.size)
    error    = mean_Z - Z_CONSTANT

    csv_writer.writerow([stamp, Z_CONSTANT, mean_Z, median_Z, std_Z,
                          n_valid, error])
    csv_file.flush()

    rospy.loginfo_throttle(
        2.0,
        "depth_comparison_logger: Z_const=%.4f  Z_est_mean=%.4f  "
        "Z_est_median=%.4f  std=%.4f  n=%d  err=%.4f",
        Z_CONSTANT, mean_Z, median_Z, std_Z, n_valid, error
    )


def main():
    global Z_CONSTANT, csv_writer, csv_file

    rospy.init_node("depth_comparison_logger", anonymous=False)

    Z_CONSTANT = rospy.get_param("ibvs/constant_depth", 1.0)

    default_path = os.path.expanduser(
        "~/catkin_ws/src/robot_sim/experiment/compound_eye/"
        "depth_comparison_log.csv"
    )
    out_path = rospy.get_param("~log_path", default_path)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    csv_file = open(out_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "time", "Z_constant", "Z_estimated_mean", "Z_estimated_median",
        "Z_estimated_std", "num_valid_pixels", "error_mean_minus_constant"
    ])

    rospy.Subscriber("/compound_eye/depth_maps", String, depth_callback,
                      queue_size=1)

    rospy.loginfo("depth_comparison_logger ready. Logging to: %s", out_path)
    rospy.loginfo("Using Z_constant = %.4f m", Z_CONSTANT)

    rospy.spin()
    csv_file.close()


if __name__ == "__main__":
    main()