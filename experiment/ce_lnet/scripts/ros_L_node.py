#!/usr/bin/env python3
"""ROS Noetic node: serves the network's interaction matrices to the existing IBVS pipeline.

Listens to the SAME topics as compound_eye_controller.cpp
  /compound_eye/composite_image   sensor_msgs/Image (BGR8 hex composite, pitch 129 px, cells 96 px)
  /compound_eye/features          std_msgs/String   JSON of feature_detector_node (current + desired points per lens)
Publishes
  /compound_eye/L_net             std_msgs/String   JSON  {"stamp": <stamp of the features msg>, "n": M,
                                                          "L": [[12 floats] x M], "L_star": [[12 floats] x M]}
      row k = the 2x6 block (row-major) of feature k in the CE frame, i.e. what the controller computes as
      interactionMatrix(x,y,Z) * Ji.  Feature order = buildIBVSSystem() order (lenses in message order,
      k ascending, only valid + finite features).  The C++ applies its quality weights on top, as today.
  ~twist (optional)               geometry_msgs/TwistStamped  v_CE = -lambda DLS(L) e   (debug / comparison)

Goal: the desired composite is taken from ~desired_image_path (a PNG of the composite) or, if empty,
from the first composite received (same convention as the controller: first valid frame = desired).

Params: ~checkpoint (required), ~desired_image_path, ~mirror (true), ~hex_pitch (129), ~cell_size (96),
        ~lambda (0.1), ~damping (0.01), ~mode (current|desired|mean), ~publish_twist (false), ~device,
        ~composite_topic, ~features_topic, ~out_topic
Run:  python3 scripts/ros_L_node.py _checkpoint:=runs/exp1/best.pt
"""
import json
import os
import sys

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ce_ibvs.features import ibvs_velocity, parse_features_json  # noqa: E402
from ce_ibvs.geometry import DEFAULT_INTRINSICS, hex_mosaic_to_eyes  # noqa: E402
from ce_ibvs.inference import LEstimator  # noqa: E402


class Node:
    def __init__(self):
        p = rospy.get_param
        self.est = LEstimator(p("~checkpoint"), p("~device", None))
        lay = self.est.layout
        self.intr = lay.intrinsics if lay.intrinsics is not None else DEFAULT_INTRINSICS
        self.mirror, self.pitch, self.cell = p("~mirror", True), p("~hex_pitch", 129), p("~cell_size", 96)
        self.lam, self.damp, self.mode = p("~lambda", 0.1), p("~damping", 0.01), p("~mode", "current")
        self.publish_twist = p("~publish_twist", False)
        self.bridge, self.composite = CvBridge(), None
        self.goal_ready = False
        path = p("~desired_image_path", "")
        if path:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            assert img is not None, "cannot read desired image %s" % path
            self.set_goal(img)
        self.pub = rospy.Publisher(p("~out_topic", "/compound_eye/L_net"), String, queue_size=1)
        self.pub_twist = rospy.Publisher("~twist", TwistStamped, queue_size=1)
        rospy.Subscriber(p("~composite_topic", "/compound_eye/composite_image"), Image, self.on_image,
                         queue_size=1, buff_size=2 ** 26)
        rospy.Subscriber(p("~features_topic", "/compound_eye/features"), String, self.on_features, queue_size=1)
        rospy.loginfo("ros_L_node ready (goal %s)", "loaded" if self.goal_ready else "= first composite")

    def eyes(self, composite):
        return hex_mosaic_to_eyes(composite, self.est.layout, self.cell, self.pitch)

    def set_goal(self, composite):
        self.est.set_goal_images(self.eyes(composite))
        self.goal_ready = True

    def on_image(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if not self.goal_ready:
            self.set_goal(img)
            rospy.loginfo("goal images taken from the first composite")
        self.composite = img

    def on_features(self, msg):
        if self.composite is None or not self.goal_ready:
            return
        root = json.loads(msg.data)
        try:
            feats = parse_features_json(root, self.intr, self.mirror)
        except (KeyError, IndexError, TypeError):
            return                                    # e.g. reply to the desired frame: no current features
        M = len(feats["s"])
        if M == 0:
            return
        out = self.est.estimate(self.eyes(self.composite), feats)
        res = {"stamp": root.get("stamp"), "n": M, "L": out["L"].reshape(M, 12).tolist()}
        if "L_star" in out:
            res["L_star"] = out["L_star"].reshape(M, 12).tolist()
        self.pub.publish(String(data=json.dumps(res)))
        if self.publish_twist:
            v = ibvs_velocity(out, feats["s"] - feats["s_star"], self.lam, self.mode, self.damp, feats["quality"])
            t = TwistStamped()
            t.header.stamp = rospy.Time.now()
            t.twist.linear.x, t.twist.linear.y, t.twist.linear.z = v[:3]
            t.twist.angular.x, t.twist.angular.y, t.twist.angular.z = v[3:]
            self.pub_twist.publish(t)


if __name__ == "__main__":
    rospy.init_node("ce_ibvs_L")
    Node()
    rospy.spin()
