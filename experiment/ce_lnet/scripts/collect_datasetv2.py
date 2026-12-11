#!/usr/bin/env python3
"""Dataset collector for CE-LNet (ROS Noetic, Python 3).  Replaces compound_eye_controller.cpp while collecting.

What it does
------------
 1. moves the tool (`tool0`) to the INITIAL pose = the TARGET, captures the target composite
    (saved as desired_frame.png: you can reuse it as `desired_image_path` of the controller) and sends it to the
    feature detector as the desired frame (is_desired = true);
 2. captures sample 0 = the target pose seen as a normal "current" frame (zero displacement);
 3. repeats `num_samples` (500) times: draw a random pose around the target, KEEP IT ONLY IF the scene centre is inside
    the circular ROI of at least one lens (checked with the lens extrinsics, before moving AND after moving with the
    real TF pose), plan + execute with MoveIt, wait until the cameras settle, capture the composite, run the detector,
    read the TF poses, and write everything to raw.h5 (flushed after each sample, so you can `~resume:=true`).
 4. (default) builds the training file with ce_ibvs.build_dataset: labels from the POSITION DIFFERENCE between each sample and the
    target (pair equation L delta = -e, see ce_ibvs/labels.py), plus a QA report.

Run (with Gazebo, MoveIt, the compositor and feature_detector_node running; STOP compound_eye_controller):
    rosrun <pkg> collect_dataset.py _scene_center:="[x, y, z]" _output_dir:=$HOME/ce_dataset/run1
or: python3 scripts/collect_dataset.py _scene_center:="[0.0, 1.4, 1.2]" ...

Parameters (private, `_name:=value`)                         default
  scene_center      [x,y,z] world, REQUIRED (centre of the scene that must stay visible)
  initial_position  [x,y,z] world position of tool0 = target   [-0.1, 0.9, 1.2]
  initial_rpy       [r,p,y] orientation of tool0 = target      [3pi/4, 0, pi]
  num_samples       number of random poses (besides the target) 500
  min_translation / max_translation   CE displacement radius [m] (log-uniform)      0.03 / 0.20
  translation_scale [sx,sy,sz] per-axis scale of the world offsets                   [1,1,1]
  min_rotation_deg / max_rotation_deg  random rotation angle about a random axis      2 / 25
  fov_margin        scene centre must be within this fraction of the ROI radius       0.85
  min_scene_distance / max_scene_distance  distance CE -> scene centre [m]             0.25 / 4.0
  group_name, ee_link, world_frame, ce_frame     manipulator, tool0, world, compound_eye_base_link
  velocity_scaling / acceleration_scaling / planning_time    0.3 / 0.3 / 5.0
  settle_time       [s, sim time] wait after each motion                               2.0
  min_valid_features  reject a sample with fewer tracked features                       8
  min_active_fraction same test as the controller (lens mean gray >= 2)                0.6
  max_features      cap on the number of feature slots                                  400
  seed, resume, output_dir, extrinsics_yaml, build_labels (true), perception_timeout (30), max_consecutive_failures (30)
"""
import base64
import json
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from ce_ibvs.features import FeatureSlots, parse_reply  # noqa: E402
from ce_ibvs.geometry import (active_lens_fraction, hex_mosaic_to_eyes, layout_from_extrinsics_yaml,  # noqa: E402
                              lenses_seeing_point, physical_rotations)
from ce_ibvs.h5io import H5Appender  # noqa: E402
from ce_ibvs.rotations import quat_to_rot, random_rotation, rot_to_quat, rpy_to_rot  # noqa: E402

CELL, PITCH, STAMP_TOL, DESIRED_ACK_TIMEOUT = 96, 129, 0.01, 10.0   # same constants as the controller


class Collector:
    def __init__(self):
        P = rospy.get_param
        if not rospy.has_param("~scene_center"):
            raise SystemExit("~scene_center [x,y,z] (world frame) is required")
        self.scene = np.array(P("~scene_center"), dtype=float)
        self.init_pos = np.array(P("~initial_position", [-0.1, 0.9, 1.2]), dtype=float)
        self.init_rpy = [float(x) for x in P("~initial_rpy", [3 * np.pi / 4, 0.0, np.pi])]
        self.n_samples = int(P("~num_samples", 500))
        self.tr_min, self.tr_max = float(P("~min_translation", 0.03)), float(P("~max_translation", 0.50))
        self.tr_scale = np.array(P("~translation_scale", [1.0, 1.0, 1.0]), dtype=float)
        self.rot_min, self.rot_max = float(P("~min_rotation_deg", 2.0)), float(P("~max_rotation_deg", 50.0))
        self.margin = float(P("~fov_margin", 0.85))
        self.d_min, self.d_max = float(P("~min_scene_distance", 0.25)), float(P("~max_scene_distance", 4.0))
        self.world, self.ee_link, self.ce_frame = P("~world_frame", "world"), P("~ee_link", "tool0"), P("~ce_frame", "compound_eye_base_link")
        self.settle = float(P("~settle_time", 2.0))
        self.settle_target = float(P("~settle_time_target",15.0))
        self.min_valid = int(P("~min_valid_features", 8))
        self.min_active = float(P("~min_active_fraction", 0.6))
        self.max_features = int(P("~max_features", 400))
        self.timeout = float(P("~perception_timeout", 30.0))
        self.stable_diff = float(P("~stable_diff", 3.0))          # > 2 x camera noise (stddev 0.005 ~ 1.3 gray levels)
        self.max_attempts = int(P("~max_attempts_per_sample", 100))
        self.max_consecutive_failures = int(P("~max_consecutive_failures", 50))
        self.resume = bool(P("~resume", False))
        self.do_build = bool(P("~build_labels", True))
        seed = int(P("~seed", 0))
        out = P("~output_dir", os.path.expanduser("~/ce_dataset/run_" + time.strftime("%Y%m%d_%H%M%S")))
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.raw_path, self.png_path = os.path.join(out, "raw.h5"), os.path.join(out, "desired_frame.png")
        self.layout = layout_from_extrinsics_yaml(P("~extrinsics_yaml", os.path.join(ROOT, "configs", "compound_eye_extrinsics.yaml")))
        self.N = self.layout.num_eyes
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        # --- ROS plumbing ---------------------------------------------------------------------------------
        self.bridge, self.lock = CvBridge(), threading.Lock()
        self.comp, self.comp_t, self.comp_n = None, 0.0, 0
        self.feat_msgs = deque(maxlen=30)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf)
        self.pub = rospy.Publisher("/compound_eye/subimages", String, queue_size=1)
        rospy.Subscriber("/compound_eye/composite_image", Image, self.on_composite, queue_size=1, buff_size=2 ** 26)
        rospy.Subscriber("/compound_eye/features", String, self.on_features, queue_size=5)

        import moveit_commander
        self.group = moveit_commander.MoveGroupCommander(P("~group_name", "manipulator"))
        self.group.set_end_effector_link(self.ee_link)
        self.group.set_pose_reference_frame(self.world)
        self.group.set_max_velocity_scaling_factor(float(P("~velocity_scaling", 0.3)))
        self.group.set_max_acceleration_scaling_factor(float(P("~acceleration_scaling", 0.3)))
        self.group.set_planning_time(float(P("~planning_time", 5.0)))
        self.group.set_num_planning_attempts(10)
        self.group.allow_replanning(True)
        self.slots = None
        self.params = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dict(
            scene_center=self.scene, initial_position=self.init_pos, initial_rpy=self.init_rpy, num_samples=self.n_samples,
            min_translation=self.tr_min, max_translation=self.tr_max, translation_scale=self.tr_scale,
            min_rotation_deg=self.rot_min, max_rotation_deg=self.rot_max, fov_margin=self.margin,
            min_scene_distance=self.d_min, max_scene_distance=self.d_max, settle_time=self.settle, seed=seed,
            min_valid_features=self.min_valid, min_active_fraction=self.min_active).items()}

    # ------------------------------------------------------------------------------------------ callbacks
    def on_composite(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.lock:
            self.comp, self.comp_t, self.comp_n = img, rospy.Time.now().to_sec(), self.comp_n + 1

    def on_features(self, msg):
        try:
            root = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.feat_msgs.append(root)

    # ------------------------------------------------------------------------------------------ TF / poses
    def pose_of(self, frame, ref=None):
        tr = self.tf.lookup_transform(ref or self.world, frame, rospy.Time(0), rospy.Duration(3.0)).transform
        t, q = tr.translation, tr.rotation
        return np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w])

    def validate_lens_tf(self):
        """The YAML extrinsics must agree with the lens frames of the xacro (ommatidium_i_link in TF)."""
        Rp, worst = physical_rotations(self.layout), 0.0
        for i in range(self.N):
            try:
                p = self.pose_of("ommatidium_%d_link" % i, self.ce_frame)
            except Exception as e:  # noqa: BLE001
                rospy.logwarn("cannot check lens %d in TF (%s)", i, e)
                return
            worst = max(worst, float(np.abs(quat_to_rot(p[3:]) - Rp[i]).max()))
        (rospy.logwarn if worst > 1e-3 else rospy.loginfo)("lens TF vs YAML extrinsics: max |dR| = %.2e", worst)

    # ------------------------------------------------------------------------------------------ geometry
    def ce_pose(self, p_ee, R_ee):
        return p_ee + R_ee @ self.p_ee_ce, R_ee @ self.R_ee_ce

    def ee_pose(self, p_ce, R_ce):
        R_ee = R_ce @ self.R_ee_ce.T
        return p_ce - R_ee @ self.p_ee_ce, R_ee

    def sees_scene(self, R_ce, p_ce):
        idx, dist = lenses_seeing_point(R_ce, p_ce, self.scene, self.layout, self.margin)
        return len(idx) > 0 and self.d_min <= dist <= self.d_max, idx, dist

    def candidate(self):
        d = self.rng.normal(size=3)
        d /= np.linalg.norm(d)
        r = self.tr_min * (self.tr_max / self.tr_min) ** self.rng.uniform()      # log-uniform: denser near the target
        p = self.goal_ce[:3] + d * r * self.tr_scale
        return p, quat_to_rot(self.goal_ce[3:]) @ random_rotation(self.rng, self.rot_min, self.rot_max)

    def go(self, p_ee, R_ee):
        """Plan and execute; return True if the robot is at (or near) the target
        pose, regardless of what group.go() reports.

        MoveIt reports ABORTED: TIMED_OUT whenever the trajectory execution
        exceeds the planned duration by more than the configured margin. This
        happens routinely with Gazebo's JointTrajectoryController even when
        the trajectory actually completes -- group.go() returns False in that
        case, but the robot is at the target. We therefore re-check with TF
        after every reported failure and accept as success any pose within
        GO_TOL_POS / GO_TOL_ANG of the commanded target.
        """
        GO_TOL_POS = 0.02              # m   -- 2 cm
        GO_TOL_ANG = np.radians(5.0)   # rad -- 5 deg

        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = [float(v) for v in p_ee]
        q = rot_to_quat(R_ee)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = [float(v) for v in q]

        self.group.set_start_state_to_current_state()
        self.group.set_pose_target(pose)
        ok = bool(self.group.go(wait=True))
        rospy.sleep(0.2)
        self.group.stop()
        self.group.clear_pose_targets()

        if ok:
            return True

        # group.go() returned False -- is the robot actually near the target?
        try:
            actual = self.pose_of(self.ee_link)
        except Exception as e:
            rospy.logwarn("go(): TF lookup failed after reported failure: %s", e)
            return False

        pos_err = float(np.linalg.norm(actual[:3] - np.asarray(p_ee)))

        R_actual = quat_to_rot(actual[3:])
        cos_theta = (np.trace(R_actual.T @ R_ee) - 1.0) / 2.0
        ang_err = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))

        if pos_err <= GO_TOL_POS and ang_err <= GO_TOL_ANG:
            rospy.logwarn("go(): MoveIt reported failure but robot is at the "
                          "target (|dp|=%.4f m, |dθ|=%.2f°); treating as success.",
                          pos_err, np.degrees(ang_err))
            return True

        rospy.logwarn("go(): MoveIt reported failure and robot is NOT at the "
                      "target (|dp|=%.4f m, |dθ|=%.2f°).", pos_err, np.degrees(ang_err))
        return False

    # ------------------------------------------------------------------------------------------ perception
    def wait_composite(self, t_ready):
        """A frame received after t_ready (sim time) that is stable w.r.t. the previous one (robot at rest)."""
        t0, prev, last = time.time(), None, -1
        while time.time() - t0 < self.timeout and not rospy.is_shutdown():
            with self.lock:
                img, tr, n = self.comp, self.comp_t, self.comp_n
            if img is not None and tr >= t_ready and n != last:
                last = n
                if prev is not None and np.mean(np.abs(img.astype(np.int16) - prev.astype(np.int16))) < self.stable_diff:
                    return img
                prev = img
            time.sleep(0.05)
        return None

    def publish_subimages(self, eyes, is_desired, stamp):
        lenses = []
        for i in range(self.N):
            ok, buf = cv2.imencode(".png", np.ascontiguousarray(eyes[i].transpose(1, 2, 0)))
            lenses.append({"lens_idx": i, "image_b64": base64.b64encode(buf.tobytes()).decode("ascii")})
        self.pub.publish(String(data=json.dumps({"stamp": stamp, "is_desired": bool(is_desired), "lenses": lenses})))

    def wait_features(self, stamp, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout and not rospy.is_shutdown():
            with self.lock:
                msgs = list(self.feat_msgs)
            for root in reversed(msgs):
                st = root.get("stamp")
                if isinstance(st, (int, float)) and abs(st - stamp) <= STAMP_TOL:
                    return root
            time.sleep(0.05)
        return None

    def send_to_detector(self, eyes, is_desired):
        stamp = rospy.Time.now().to_sec()
        with self.lock:
            self.feat_msgs.clear()                        # drop stale replies, as the controller does
        t0 = time.time()
        while self.pub.get_num_connections() == 0 and time.time() - t0 < 30 and not rospy.is_shutdown():
            time.sleep(0.1)
        self.publish_subimages(eyes, is_desired, stamp)
        return stamp, self.wait_features(stamp, DESIRED_ACK_TIMEOUT if is_desired else self.timeout)

    # ------------------------------------------------------------------------------------------ one capture
    def capture(self, t_ready, define_slots=False):
        comp = self.wait_composite(t_ready)
        if comp is None:
            return None, "no stable composite"
        eyes = hex_mosaic_to_eyes(comp, self.layout, CELL, PITCH)
        frac = active_lens_fraction(eyes)
        if frac < self.min_active:
            return None, "only %.0f%% active lenses" % (100 * frac)
        pose_ee, pose_ce = self.pose_of(self.ee_link), self.pose_of(self.ce_frame)
        stamp, root = self.send_to_detector(eyes, False)
        if root is None:
            return None, "detector timeout"
        rep = parse_reply(root)
        if define_slots:
            self.slots = FeatureSlots.from_reply(rep, self.max_features)
        uv, valid, quality = self.slots.fill(rep)
        if valid.sum() < self.min_valid:
            return None, "only %d tracked features" % valid.sum()
        return dict(eyes=eyes, uv=uv, valid=valid, quality=quality, pose_ee=pose_ee, pose_ce=pose_ce, stamp=stamp), "ok"

    def go_with_retry(self, p_ee, R_ee, attempts=3):
        for i in range(attempts):
            if self.go(p_ee, R_ee):
                return True
            rospy.sleep(0.5)
            rospy.logwarn("go() attempt %d/%d failed, retrying", i + 1, attempts)
        return False
    
    def write(self, a, cap, is_target):
        a.append("images", cap["eyes"], compress=True)
        a.append("feat_uv", cap["uv"])
        a.append("feat_valid", cap["valid"])
        a.append("feat_quality", cap["quality"])
        a.append("pose_ee", cap["pose_ee"])
        a.append("pose_ce", cap["pose_ce"])
        a.append("stamp", np.float64(cap["stamp"]))
        a.append("is_target", np.bool_(is_target))
        a.flush()

    # ------------------------------------------------------------------------------------------ main
    def run(self):
        rospy.loginfo("waiting for TF and cameras...")
        self.p_ee_ce, self.R_ee_ce = (lambda p: (p[:3], quat_to_rot(p[3:])))(self.pose_of(self.ce_frame, self.ee_link))
        self.validate_lens_tf()
        with open(os.path.join(self.out, "config.json"), "w") as fh:
            json.dump(self.params, fh, indent=2)
        a = H5Appender(self.raw_path, "a" if self.resume else "w")
        try:
            if self.resume and a.n("pose_ce") > 0:
                self.resume_state(a)
            else:
                self.capture_target(a)
            done = a.n("pose_ce") - 1
            self.rng = np.random.default_rng(self.seed + 1000 * max(done, 0))
            t_start, tried, failed, consec = time.time(), 0, {}, 0
            while done < self.n_samples and not rospy.is_shutdown():
                ok, why = self.one_sample(a)
                tried += 1
                consec = 0 if ok else consec + 1
                if consec >= self.max_consecutive_failures:
                    raise RuntimeError("%d consecutive failures, stopping. Reasons so far: %s" % (consec, failed))
                if ok:
                    done += 1
                    el = time.time() - t_start
                    rospy.loginfo("sample %d/%d ok | %d tracked | %.0f s elapsed, ETA %.0f min", done, self.n_samples,
                                  int(a.f["feat_valid"][-1].sum()), el, el / max(done, 1) * (self.n_samples - done) / 60)
                else:
                    failed[why] = failed.get(why, 0) + 1
            rospy.loginfo("finished: %d samples, %d attempts, rejections: %s", done, tried, failed)
        finally:
            a.close()
        if self.do_build and not rospy.is_shutdown():
            from ce_ibvs.build_dataset import build
            rospy.loginfo("building labels (stage 2)...")
            rep = build(self.raw_path, os.path.join(self.out, "train.h5"), self.layout,
                        report_path=os.path.join(self.out, "train.h5.report.json"))
            rospy.loginfo("label report: %s", json.dumps(rep, default=float))

    def capture_target(self, a):
        R_ee = rpy_to_rot(*self.init_rpy)
        rospy.loginfo("moving to the target (initial) pose...")
        for _ in range(3):
            if self.go(self.init_pos, R_ee):
                break
        else:
            raise RuntimeError("cannot reach the initial pose")
        t_ready = rospy.Time.now().to_sec() + self.settle_target
        rospy.sleep(self.settle_target)
        comp = self.wait_composite(t_ready)
        if comp is None:
            raise RuntimeError("no composite image")
        eyes = hex_mosaic_to_eyes(comp, self.layout, CELL, PITCH)
        self.goal_ee, self.goal_ce = self.pose_of(self.ee_link), self.pose_of(self.ce_frame)
        ok, idx, dist = self.sees_scene(quat_to_rot(self.goal_ce[3:]), self.goal_ce[:3])
        if not ok:
            raise RuntimeError("the scene centre is not inside any lens at the target pose (distance %.2f m): "
                               "check ~scene_center / ~initial_position / ~initial_rpy" % dist)
        rospy.loginfo("target: scene centre seen by lenses %s at %.2f m", idx.tolist(), dist)
        cv2.imwrite(self.png_path, comp)
        stamp, root = self.send_to_detector(eyes, True)
        if root is None:
            raise RuntimeError("the feature detector did not acknowledge the desired frame")
        rospy.sleep(0.5)
        cap, why = self.capture(rospy.Time.now().to_sec(), define_slots=True)            # sample 0 = target as current
        if cap is None:
            raise RuntimeError("cannot capture the target as a current frame: " + why)
        a.set("goal_images", eyes[None])
        a.set("goal_pose_ee", self.goal_ee)
        a.set("goal_pose_ce", self.goal_ce)
        a.set("goal_uv", self.slots.goal_uv.astype(np.float32))
        a.set("feat_lens", self.slots.lens)
        a.set("feat_k", self.slots.k)
        a.set("scene_center", self.scene)
        self.write(a, cap, True)
        rospy.loginfo("target captured: %d feature slots, %d tracked", self.slots.M, int(cap["valid"].sum()))

    def resume_state(self, a):
        rospy.loginfo("resuming: %d samples already in %s", a.n("pose_ce"), self.raw_path)
        self.goal_ee, self.goal_ce = a.f["goal_pose_ee"][:], a.f["goal_pose_ce"][:]
        self.slots = FeatureSlots(a.f["feat_lens"][:], a.f["feat_k"][:], a.f["goal_uv"][:])
        comp = cv2.imread(self.png_path, cv2.IMREAD_COLOR)
        stamp, root = self.send_to_detector(hex_mosaic_to_eyes(comp, self.layout, CELL, PITCH), True)   # detector may have restarted
        if root is None:
            raise RuntimeError("the feature detector did not acknowledge the desired frame")

    def one_sample(self, a):
        for _ in range(self.max_attempts):
            p_ce, R_ce = self.candidate()
            seen = self.sees_scene(R_ce, p_ce)[0]
            angle = np.degrees(np.arccos(np.clip((np.trace(quat_to_rot(self.goal_ce[3:]).T @ R_ce) - 1) / 2, -1, 1)))
            rospy.loginfo("candidate: |t|=%.3f m  |angle|=%.1f deg  seen=%s", np.linalg.norm(p_ce - self.goal_ce[:3]), angle, seen)
            if seen:
                break
        else:
            return False, "no candidate sees the scene centre (relax the ranges)"
        
        p_ee, R_ee = self.ee_pose(p_ce, R_ce)

        if not self.go_with_retry(p_ee, R_ee):
            return False, "MoveIt failed"
        t_ready = rospy.Time.now().to_sec() + self.settle_target
        rospy.sleep(self.settle_target)
        pose = self.pose_of(self.ce_frame)                                    # re-check with the REAL pose
        if not self.sees_scene(quat_to_rot(pose[3:]), pose[:3])[0]:
            return False, "scene centre not visible after the motion"

        # Sanity: did the robot actually move a meaningful amount? A timeout
        # truncation can leave the robot mid-way between start and target.
        # Reject if the achieved displacement is < 50% of what was commanded,
        # to keep the displacement distribution from collapsing near zero.
        d_actual   = float(np.linalg.norm(pose[:3] - self.goal_ce[:3]))
        d_commanded = float(np.linalg.norm(p_ce - self.goal_ce[:3]))
        if d_commanded > 1e-6 and d_actual < 0.5 * d_commanded:
            rospy.logwarn("go(): robot moved only %.0f%% of the commanded "
                          "displacement (%.3f m vs %.3f m); rejecting sample.",
                          100.0 * d_actual / d_commanded, d_actual, d_commanded)
            return False, "motion truncated (%.0f%% of command)" % (100.0 * d_actual / d_commanded)
        cap, why = self.capture(t_ready)
        if cap is None:
            return False, why
        self.write(a, cap, False)
        return True, "ok"


if __name__ == "__main__":
    import moveit_commander
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("ce_dataset_collector")
    try:
        Collector().run()
    finally:
        moveit_commander.roscpp_shutdown()
