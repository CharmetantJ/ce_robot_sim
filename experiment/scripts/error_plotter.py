#!/usr/bin/env python3
import rospy
import matplotlib
matplotlib.use("TkAgg")  # switch to "Agg" + savefig if you have no working display at all
import matplotlib.pyplot as plt
from collections import deque
from geometry_msgs.msg import Point

MAX_POINTS = 500

errorNorm_hist = deque(maxlen=MAX_POINTS)
realError_hist = deque(maxlen=MAX_POINTS)
imageError_hist = deque(maxlen=MAX_POINTS)

def callback(msg):
    errorNorm_hist.append(msg.x)
    realError_hist.append(msg.y)
    imageError_hist.append(msg.z/10.0)

def main():
    rospy.init_node("error_plotter", anonymous=True)
    rospy.Subscriber("/compound_eye/error_signal", Point, callback)

    plt.ion()
    fig, ax = plt.subplots()
    line1, = ax.plot([], [], 'b-', label="errorNorm (image-space)")
    line2, = ax.plot([], [], 'g-', label="real-world position error (m)")
    line3, = ax.plot([], [], 'r-', label="image features error (px)")
    ax.set_xlabel("Sample #")
    ax.set_ylabel("Error")
    ax.legend()
    ax.grid(True)

    rate = rospy.Rate(10)
    while not rospy.is_shutdown():
        n1 = len(errorNorm_hist)
        n2 = len(realError_hist)
        n3 = len(imageError_hist)
        line1.set_data(range(n1), errorNorm_hist)
        line2.set_data(range(n2), realError_hist)
        line3.set_data(range(n3), imageError_hist)
        ax.relim()
        ax.autoscale_view()
        try:
            fig.canvas.draw()
            fig.canvas.flush_events()
        except Exception as e:
            rospy.logwarn_throttle(5.0, "Plot draw failed: %s", str(e))
        rate.sleep()

if __name__ == "__main__":
    main()
