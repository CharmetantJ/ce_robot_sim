#!/usr/bin/env python3
"""
CE-LNet ROS inference node.

Subscriptions
-------------
  /compound_eye/subimages  (std_msgs/String)
      JSON from compound_eye_controller.cpp:
      {"stamp": float, "is_desired": bool,
       "lenses": [{"lens_idx": int, "image_b64": "<PNG base64>"}, ...]}

  /compound_eye/features   (std_msgs/String)
      JSON from feature_detector_node.py:
      {"stamp": float,
       "lenses": [{"lens_idx": int,
                   "features_current": [[u,v], ...],
                   "features_desired": [[u*,v*], ...],
                   "valid": [bool, ...],
                   "features_quality": [float, ...]}, ...]}

Publication
-----------
  /compound_eye/learned_velocity (std_msgs/String)
      JSON:
      {
        "stamp": float,
        "valid": bool,
        "num_features": int,
        "velocity_ce": [vx, vy, vz, wx, wy, wz],
        "velocity_norm": float,
        "error_norm": float,
        "frame": "ce_controller"
      }

`velocity_ce` is in the CE-LNet/controller convention used by the training
labels and by features.py. The existing C++ controller must convert this
vector to its physical/MoveIt convention using its established axis mapping.
This node does not send robot commands and does not subscribe to depth.

Important:
- PNG images are decoded as BGR and passed to the model in that same channel
  order. Do not reverse BGR to RGB.
- The feature parser keeps the detector's lens order and ascending feature-slot
  order, and uses only valid finite correspondences.
- Current images and feature messages are paired by their shared `stamp`.
"""

from __future__ import annotations

import base64
import json
import math
import os
import sys
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import rospy
import rospkg
from std_msgs.msg import String


def _finite_stamp(root: Dict[str, Any]) -> float:
    stamp = float(root.get("stamp", float("nan")))
    if not math.isfinite(stamp):
        raise ValueError("message has missing or non-finite stamp")
    return stamp


def _decode_eye_images(root: Dict[str, Any], num_eyes: int, eye_res: int) -> np.ndarray:
    """Decode indexed PNG subimages to uint8 (N,3,R,R), retaining BGR order."""
    lenses = root.get("lenses")
    if not isinstance(lenses, list):
        raise ValueError("subimages JSON has no 'lenses' array")

    eyes = [None] * num_eyes
    for item in lenses:
        idx = int(item["lens_idx"])
        if idx < 0 or idx >= num_eyes:
            raise ValueError("lens_idx %d outside [0,%d)" % (idx, num_eyes))
        if eyes[idx] is not None:
            raise ValueError("duplicate image for lens_idx %d" % idx)

        encoded = item.get("image_b64")
        if not encoded:
            raise ValueError("lens %d has no image_b64" % idx)

        raw = base64.b64decode(encoded)
        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode PNG for lens %d" % idx)

        if bgr.shape[:2] != (eye_res, eye_res):
            bgr = cv2.resize(bgr, (eye_res, eye_res), interpolation=cv2.INTER_AREA)

        # Model training images are stored BGR. Keep channel order unchanged.
        eyes[idx] = np.ascontiguousarray(bgr.transpose(2, 0, 1), dtype=np.uint8)

    missing = [i for i, eye in enumerate(eyes) if eye is None]
    if missing:
        raise ValueError("subimages message missing lenses: %s" % missing)

    return np.ascontiguousarray(np.stack(eyes, axis=0), dtype=np.uint8)


class CELNetROSNode:
    def __init__(self) -> None:
        # The script lives in <package>/scripts, and ce_lnet/ is its sibling.
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)

        from ce_lnet.inference import LEstimator
        from ce_lnet.features import parse_features_json, ibvs_velocity

        self._parse_features_json = parse_features_json
        self._ibvs_velocity = ibvs_velocity

        package_name = rospy.get_param("~ros_package", "robot_sim")
        default_checkpoint = os.path.join(
            rospkg.RosPack().get_path(package_name), "models", "best.pt"
        )
        checkpoint = rospy.get_param("~checkpoint", default_checkpoint)
        device = rospy.get_param("~device", "cpu")

        self.lam = float(rospy.get_param("~lambda", 0.1))
        self.damping = float(rospy.get_param("~damping", 0.01))
        self.mode = str(rospy.get_param("~matrix_mode", "current"))
        self.min_features = int(rospy.get_param("~min_features", 4))
        self.stamp_tolerance = float(rospy.get_param("~stamp_tolerance", 1.0e-4))
        self.max_pending = int(rospy.get_param("~max_pending_messages", 5))
        self.log_every = max(1, int(rospy.get_param("~log_every_n", 10)))
        
        self._pending_active: "OrderedDict[float, set]" = OrderedDict()

        if self.mode not in ("current", "desired", "mean"):
            raise ValueError("~matrix_mode must be current, desired, or mean")
        if self.min_features < 1:
            raise ValueError("~min_features must be >= 1")

        rospy.loginfo("CE-LNet: loading checkpoint %s on %s", checkpoint, device)
        self.estimator = LEstimator(checkpoint, device=device)
        self.num_eyes = int(self.estimator.layout.num_eyes)
        self.eye_res = int(self.estimator.cfg.eye_res)
        self.predict_desired = bool(self.estimator.cfg.predict_desired)

        if self.num_eyes != 19:
            raise ValueError("checkpoint has %d eyes; this ROS pipeline expects 19" % self.num_eyes)
        if not self.predict_desired:
            rospy.logwarn("Checkpoint does not predict L_star; use matrix_mode=current.")

        intr = self.estimator.layout.intrinsics
        if intr is None:
            from ce_lnet.geometry import DEFAULT_INTRINSICS
            intr = DEFAULT_INTRINSICS
        self.intrinsics = np.asarray(intr, dtype=np.float64)

        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._pending_images: "OrderedDict[float, np.ndarray]" = OrderedDict()
        self._pending_features: "OrderedDict[float, Dict[str, Any]]" = OrderedDict()
        self._desired_stamp: Optional[float] = None
        self._goal_ready = False
        self._processed = 0
        self._dropped = 0

        subimages_topic = rospy.get_param("~subimages_topic", "/compound_eye/subimages")
        features_topic = rospy.get_param("~features_topic", "/compound_eye/features")
        output_topic = rospy.get_param("~velocity_topic", "/compound_eye/learned_velocity")

        self.pub = rospy.Publisher(output_topic, String, queue_size=5)
        self.sub_images = rospy.Subscriber(
            subimages_topic, String, self._subimages_callback, queue_size=5
        )
        self.sub_features = rospy.Subscriber(
            features_topic, String, self._features_callback, queue_size=10
        )

        rospy.loginfo(
            "CE-LNet ready: eyes=%d, eye_res=%d, device=%s, output=%s",
            self.num_eyes, self.eye_res, device, output_topic
        )

    def _trim_pending_locked(self) -> None:
        while len(self._pending_images) > self.max_pending:
            self._pending_images.popitem(last=False)
            self._dropped += 1
        while len(self._pending_features) > self.max_pending:
            self._pending_features.popitem(last=False)
            self._dropped += 1

    def _subimages_callback(self, msg: String) -> None:
        try:
            root = json.loads(msg.data)
            stamp = _finite_stamp(root)
            eyes = _decode_eye_images(root, self.num_eyes, self.eye_res)
            
            active = root.get("active_lenses", None)
            if active is not None:
                try:
                    active_set = set(int(i) for i in active)
                    if not active_set:
                        active_set = set(range(self.num_eyes))   # empty = no occlusion
                    elif any(i < 0 or i >= self.num_eyes for i in active_set):
                        raise ValueError("active_lenses out of range")
                except Exception as exc:
                    rospy.logerr("CE-LNet: bad active_lenses: %s", exc)
                    return
            else:
                active_set = set(range(self.num_eyes))          # no field = all lenses

            with self._lock:
                self._pending_active[stamp] = active_set
                self._pending_active.move_to_end(stamp)
                while len(self._pending_active) > self.max_pending:
                    self._pending_active.popitem(last=False)
            
            is_desired = bool(root.get("is_desired", False))
        except Exception as exc:
            rospy.logerr_throttle(2.0, "CE-LNet: invalid subimages message: %s", exc)
            return

        if is_desired:
            try:
                with self._infer_lock:
                    self.estimator.set_goal_images(eyes)
                with self._lock:
                    self._desired_stamp = stamp
                    self._goal_ready = True
                    # A desired-frame message must never be treated as a
                    # current observation, even if its feature ack arrives.
                    self._pending_images.pop(stamp, None)
                    self._pending_features.pop(stamp, None)
                rospy.loginfo(
                    "CE-LNet: stored desired images (stamp=%.9f, shape=%s)",
                    stamp, tuple(eyes.shape)
                )
            except Exception as exc:
                rospy.logerr("CE-LNet: could not set desired images: %s", exc)
            return

        with self._lock:
            if not self._goal_ready:
                rospy.logwarn_throttle(
                    5.0, "CE-LNet: current images received before desired images; waiting."
                )
                return
            self._pending_images[stamp] = eyes
            self._pending_images.move_to_end(stamp)
            self._trim_pending_locked()
            pair = self._take_matching_pair_locked(stamp)

        if pair is not None:
            self._run_inference(*pair)

    def _features_callback(self, msg: String) -> None:
        try:
            root = json.loads(msg.data)
            stamp = _finite_stamp(root)
        except Exception as exc:
            rospy.logerr_throttle(2.0, "CE-LNet: invalid features message: %s", exc)
            return

        with self._lock:
            if not self._goal_ready:
                return
            if self._desired_stamp is not None and abs(stamp - self._desired_stamp) <= self.stamp_tolerance:
                # Desired-frame acknowledgement, not a control observation.
                return
            self._pending_features[stamp] = root
            self._pending_features.move_to_end(stamp)
            self._trim_pending_locked()
            pair = self._take_matching_pair_locked(stamp)

        if pair is not None:
            self._run_inference(*pair)

    def _take_matching_pair_locked(
        self, stamp: float
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any], float]]:
        """Remove and return a current-image/features pair with matching timestamps."""
        image_key = None
        feature_key = None

        if stamp in self._pending_images and stamp in self._pending_features:
            image_key = feature_key = stamp
        else:
            # Allow a small serialization/rounding difference in timestamps.
            candidates = [
                (abs(t - stamp), t)
                for t in self._pending_images
                if t in self._pending_features
                and abs(t - stamp) <= self.stamp_tolerance
            ]
            if candidates:
                _, key = min(candidates)
                image_key = feature_key = key

        if image_key is None:
            return None

        images = self._pending_images.pop(image_key)
        features = self._pending_features.pop(feature_key)
        return images, features, float(feature_key)

    def _run_inference(
        self, images: np.ndarray, feature_root: Dict[str, Any], stamp: float
    ) -> None:
        try:
            feats = self._parse_features_json(feature_root, intr=self.intrinsics, mirror=True)
            
            with self._lock:
                active = self._pending_active.get(stamp, None)
            if active is not None and len(active) < self.num_eyes:
                # Drop features belonging to discarded lenses.
                keep_lens = feats.get("lens_idx")            # if parser exposes it
                if keep_lens is None:
                    keep_lens = feats.get("eye_idx") 
                if keep_lens is not None:
                    keep_lens = np.asarray(keep_lens, dtype=np.int64)
                    mask = np.isin(keep_lens, list(active))
                    for k in ("s", "s_star", "quality", "eye_idx", "goal_eye_idx", "uv", "goal_uv"):
                        if k in feats and feats[k] is not None:
                            feats[k] = feats[k][mask]
            
            rospy.loginfo_throttle(5.0, "CE-LNet feats keys: %s", list(feats.keys()))
            
            count = int(feats["s"].shape[0])
            if count < self.min_features:
                raise ValueError(
                    "only %d valid finite correspondences (minimum %d)"
                    % (count, self.min_features)
                )

            # The supplied parser preserves lens order and feature slot order.
            # Do not independently sort or truncate these correspondences.
            error = np.asarray(feats["s"] - feats["s_star"], dtype=np.float32)
            if not np.all(np.isfinite(error)):
                raise ValueError("feature error contains NaN/Inf")

            with self._infer_lock:
                if not self._goal_ready:
                    raise RuntimeError("desired images are not ready")
                prediction = self.estimator.estimate(images, feats)
                velocity = self._ibvs_velocity(
                    prediction,
                    error,
                    lam=self.lam,
                    mode=self.mode,
                    damping=self.damping,
                    quality=feats.get("quality"),
                )

            velocity = np.asarray(velocity, dtype=np.float64).reshape(6)
            if not np.all(np.isfinite(velocity)):
                raise ValueError("predicted velocity contains NaN/Inf")

            payload = {
                "stamp": float(stamp),
                "valid": True,
                "num_features": count,
                "velocity_ce": velocity.tolist(),
                "velocity_norm": float(np.linalg.norm(velocity)),
                "error_norm": float(np.linalg.norm(error)),
                "frame": "ce_controller",
                "matrix_mode": self.mode,
            }
            out = String()
            out.data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
            self.pub.publish(out)

            self._processed += 1
            if self._processed % self.log_every == 0:
                rospy.loginfo(
                    "CE-LNet: processed=%d features=%d |e|=%.5g |v_CE|=%.5g",
                    self._processed, count, payload["error_norm"], payload["velocity_norm"]
                )

        except Exception as exc:
            self._dropped += 1
            rospy.logwarn_throttle(2.0, "CE-LNet: inference skipped at %.9f: %s", stamp, exc)
            # Publish an explicit invalid result so a future controller can
            # distinguish a rejected inference from a delayed message.
            try:
                out = String()
                out.data = json.dumps({
                    "stamp": float(stamp),
                    "valid": False,
                    "reason": str(exc),
                    "frame": "ce_controller",
                }, separators=(",", ":"))
                self.pub.publish(out)
            except Exception:
                pass


def main() -> None:
    rospy.init_node("ce_lnet_ros_node", anonymous=False)
    try:
        CELNetROSNode()
        rospy.spin()
    except Exception as exc:
        rospy.logfatal("CE-LNet node failed to start: %s", exc)
        raise


if __name__ == "__main__":
    main()
