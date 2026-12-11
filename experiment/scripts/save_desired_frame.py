#!/usr/bin/env python3
# save_desired_frame.py
# Run this once when the robot is at the DESIRED (goal) configuration.
# It saves the current composite image as desired_frame.png.

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import os

OUTPUT_PATH = os.path.expanduser(
    "~/catkin_ws/src/robot_sim/experiment/compound_eye/desired_frame.png")

bridge = CvBridge()

def callback(msg):
    img = bridge.imgmsg_to_cv2(msg, "bgr8")
    cv2.imwrite(OUTPUT_PATH, img)
    rospy.loginfo(f"Desired frame saved to: {OUTPUT_PATH}")
    rospy.signal_shutdown("Done")

rospy.init_node("save_desired_frame")
rospy.Subscriber("/compound_eye/composite_image", Image, callback, queue_size=1)
rospy.loginfo("Waiting for one composite frame to save as desired configuration...")
rospy.spin()