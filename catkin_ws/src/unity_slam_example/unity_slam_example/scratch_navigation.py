"""ROS 1 move_base-compatible, guard-free scratch PPO for the Unity simulator."""
import math
import threading
import time
from pathlib import Path
import sys

import actionlib
from geometry_msgs.msg import PoseStamped, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseFeedback, MoveBaseGoal, MoveBaseResult
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
import numpy as np
import rospy
from sensor_msgs.msg import LaserScan
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "learning"))
from uc2_learning.env.control import safe_scale_action
from uc2_learning.env.geometry import SCAN_RANGE_MAX, SCAN_RANGE_MIN
from uc2_learning.env.global_plan import (
    PLAN_LOOKAHEAD_M,
    RadialPredictivePlanner,
    compute_astar_plan,
    min_distance_to_path,
    path_is_blocked,
    plan_lookahead_pose,
)
from uc2_learning.env.maps import OccupancyMap
from uc2_learning.env.observations import (
    ObservationHistory, encode_ego_map_4x64x64, encode_frame_128, wrap_angle,
)
from uc2_learning.env.rewards import ArrivalChecker
from uc2_learning.env.scratch_inputs import MAP_EXTENT_M, SCAN_OFFSET_X, new_scan_map
from uc2_learning.export.scratch_policy import open_policy, predict

SENSOR_TIMEOUT = 1.5
PAIR_TOLERANCE = .50


def planar_pose(pose):
    p, q = pose.position, pose.orientation
    if not all(math.isfinite(x) for x in (p.x, p.y, q.x, q.y, q.z, q.w)):
        raise ValueError("Non-finite pose")
    if abs(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w - 1.) > .05:
        raise ValueError("Invalid pose quaternion")
    return p.x, p.y, math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


class ScratchNavigation:
    def __init__(self):
        if not rospy.get_param("/use_sim_time", False):
            raise RuntimeError("Scratch navigation requires the Unity simulation clock")
        policy = rospy.get_param("~policy")
        self.session, self.contract = open_policy(policy)
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.goal_timeout = float(rospy.get_param("~goal_timeout", 60.))
        if not math.isfinite(self.goal_timeout) or self.goal_timeout <= 0.:
            raise ValueError("Scratch PPO requires a positive goal timeout")
        cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        action_name = rospy.get_param("~action_name", "move_base")
        simple_goal_topic = rospy.get_param("~simple_goal_topic", "/move_base_simple/goal")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf)
        self.scan = self.odom = None
        self.occ_map = None
        self.map_frame = "map"
        self.use_global_planner = bool(self.contract.get("global_planner", False))
        self.plan_lookahead_m = PLAN_LOOKAHEAD_M
        self.publisher = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
        self.plan_pub = rospy.Publisher("~plan", NavPath, queue_size=1) if self.use_global_planner else None
        self.rviz_plan_pub = (
            rospy.Publisher("/move_base/NavfnROS/plan", NavPath, queue_size=1)
            if self.use_global_planner else None
        )
        self.goal_pub = rospy.Publisher("/move_base/current_goal", PoseStamped, queue_size=1, latch=True)
        rospy.on_shutdown(self.stop)
        self.inputs = [
            rospy.Subscriber("/scan", LaserScan, self.receive_scan, queue_size=1),
            rospy.Subscriber("/odom", Odometry, self.receive_odom, queue_size=1),
        ]
        if self.use_global_planner:
            self.inputs.append(rospy.Subscriber("/map", OccupancyGrid, self.receive_map, queue_size=1))
        self.server = actionlib.SimpleActionServer(
            action_name, MoveBaseAction, execute_cb=self.execute, auto_start=False
        )
        self.server.start()
        self.client = actionlib.SimpleActionClient(action_name, MoveBaseAction)
        if simple_goal_topic:
            self.inputs.append(
                rospy.Subscriber(simple_goal_topic, PoseStamped, self.simple_goal, queue_size=1)
            )
        rospy.loginfo("Unity scratch PPO loaded at %s steps (action=%s, cmd_vel=%s)",
                      self.contract["step"], action_name, cmd_vel_topic)

    def receive_scan(self, msg):
        self.scan = (msg, time.monotonic())

    def receive_odom(self, msg):
        self.odom = (msg, time.monotonic())

    def receive_map(self, msg):
        info = msg.info
        if info.width <= 0 or info.height <= 0 or info.resolution <= 0:
            return
        raw = np.asarray(msg.data, dtype=np.int8).reshape((info.height, info.width))
        res = float(info.resolution)
        # Downsample fine SLAM maps (e.g. 0.05 m) to ~0.10 m matching training resolution for fast A*.
        if res < 0.09 and info.height >= 2 and info.width >= 2:
            h2, w2 = info.height // 2, info.width // 2
            raw = raw[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).max(axis=(1, 3))
            res *= 2.0
        occ = OccupancyMap(info.origin.position.x, info.origin.position.y,
                           raw.shape[1], raw.shape[0], resolution=res)
        occ.grid = raw
        self.occ_map = occ
        self.map_frame = msg.header.frame_id or "map"

    def _pose_to_frame(self, pose_xyyaw, src_frame, dst_frame):
        if src_frame == dst_frame:
            return pose_xyyaw
        ps = PoseStamped()
        ps.header.frame_id = src_frame
        ps.pose.position.x, ps.pose.position.y = pose_xyyaw[0], pose_xyyaw[1]
        ps.pose.orientation.z = math.sin(0.5 * pose_xyyaw[2])
        ps.pose.orientation.w = math.cos(0.5 * pose_xyyaw[2])
        tf = self.tf.lookup_transform(dst_frame, src_frame, rospy.Time(0))
        return planar_pose(do_transform_pose(ps, tf).pose)

    def _publish_plan(self, path_xy, frame_id):
        if not path_xy or (not self.plan_pub and not self.rviz_plan_pub):
            return
        msg = NavPath()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = frame_id
        for px, py in path_xy:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = px, py
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        if self.plan_pub:
            self.plan_pub.publish(msg)
        if self.rviz_plan_pub:
            self.rviz_plan_pub.publish(msg)

    def simple_goal(self, msg):
        self.client.send_goal(MoveBaseGoal(target_pose=msg))

    def stop(self):
        self.publisher.publish(Twist())

    def fresh(self, sample, now, wall):
        if sample is None:
            return False
        msg, receipt = sample
        age_sim = (now - msg.header.stamp).to_sec()
        return (msg.header.stamp.to_sec() > 0.
                and wall - receipt <= SENSOR_TIMEOUT
                and -0.25 <= age_sim <= SENSOR_TIMEOUT)

    def goal_in_odom(self, target):
        if target.header.frame_id == self.odom_frame:
            return planar_pose(target.pose)
        transform = self.tf.lookup_transform(self.odom_frame, target.header.frame_id, rospy.Time(0))
        return planar_pose(do_transform_pose(target, transform).pose)

    def execute(self, action_goal):
        target = action_goal.target_pose
        self.goal_pub.publish(target)
        history = ObservationHistory()
        arrival = ArrivalChecker()
        grid = visits = last_stamp = None
        prev_cmd = (0., 0.)
        plan_lock = threading.Lock()
        plan_state = {"path": [], "req": None}
        stop_planner = threading.Event()
        predictive_planner = (
            RadialPredictivePlanner(scan_offset_x=SCAN_OFFSET_X)
            if self.use_global_planner else None
        )

        def _planner_worker():
            last_run = 0.0
            while not stop_planner.is_set() and not rospy.is_shutdown():
                with plan_lock:
                    req = plan_state["req"]
                    cur_path = plan_state["path"]
                now_w = time.monotonic()
                if req is not None and (not cur_path or now_w - last_run >= 0.5
                                        or min_distance_to_path(cur_path, req[1][:2]) > 1.2):
                    occ, pose_m, goal_m, ranges, elapsed_s, a_min, a_inc, m_frame = req
                    try:
                        new_plan = predictive_planner.plan(
                            occ, pose_m, goal_m[:2], ranges, elapsed_s,
                            angle_min=a_min, angle_increment=a_inc,
                        )
                        if new_plan and not stop_planner.is_set():
                            with plan_lock:
                                plan_state["path"] = new_plan
                            self._publish_plan(new_plan, m_frame)
                    except Exception as exc:
                        rospy.logwarn_throttle(5., "Predictive A* worker warning: %s", exc)
                    last_run = time.monotonic()
                stop_planner.wait(0.05)

        planner_thread = None
        if self.use_global_planner:
            planner_thread = threading.Thread(target=_planner_worker, daemon=True)
            planner_thread.start()

        reason = "Goal timed out"
        started = rospy.Time.now()
        result = MoveBaseResult()
        try:
            planar_pose(target.pose)
            if not target.header.frame_id:
                raise ValueError("Goal frame is required")
            while not rospy.is_shutdown():
                if self.server.is_preempt_requested():
                    self.stop()
                    self.server.set_preempted(result)
                    return
                now, wall = rospy.Time.now(), time.monotonic()
                elapsed = (now - started).to_sec()
                if elapsed < 0 or elapsed >= self.goal_timeout:
                    break
                scan_sample, odom_sample = self.scan, self.odom
                try:
                    if not (self.fresh(scan_sample, now, wall) and self.fresh(odom_sample, now, wall)):
                        raise ValueError("Waiting for fresh scan and odometry")
                    scan, odom = scan_sample[0], odom_sample[0]
                    if (odom.header.frame_id != self.odom_frame
                            or abs((scan.header.stamp - odom.header.stamp).to_sec()) > PAIR_TOLERANCE):
                        raise ValueError("Waiting for a synchronized scan and odometry pair")
                    if scan.header.stamp != last_stamp:
                        pose = planar_pose(odom.pose.pose)
                        goal = self.goal_in_odom(target)
                        obs_goal = goal
                        if self.use_global_planner and self.occ_map is not None:
                            try:
                                pose_m = self._pose_to_frame(pose, self.odom_frame, self.map_frame)
                                goal_m = self._pose_to_frame(goal, self.odom_frame, self.map_frame)
                                with plan_lock:
                                    plan_state["req"] = (
                                        self.occ_map, pose_m, goal_m, scan.ranges, elapsed,
                                        scan.angle_min, scan.angle_increment, self.map_frame,
                                    )
                                    cur_path = plan_state["path"]
                                if cur_path:
                                    wp_m = plan_lookahead_pose(cur_path, pose_m, goal_m,
                                                               lookahead=self.plan_lookahead_m)
                                    obs_goal = self._pose_to_frame(wp_m, self.map_frame, self.odom_frame)
                            except TransformException:
                                pass
                        v, w = odom.twist.twist.linear.x, odom.twist.twist.angular.z
                        angle = dict(angle_min=scan.angle_min, angle_increment=scan.angle_increment,
                                     range_min=max(scan.range_min, SCAN_RANGE_MIN),
                                     range_max=min(scan.range_max, SCAN_RANGE_MAX))
                        if not (math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
                                and scan.angle_increment > 0 and angle["range_max"] > angle["range_min"]):
                            raise ValueError("Invalid laser scan geometry")
                        frame = encode_frame_128(scan.ranges, v, w, pose, obs_goal,
                                                 prev_guarded_cmd=prev_cmd, **angle)
                        obs = history.push(frame)
                        if self.contract["mode"] == "full":
                            if grid is None:
                                grid, visits = new_scan_map(pose)
                            x, y, yaw = pose
                            grid.update_from_scan(x + SCAN_OFFSET_X*math.cos(yaw),
                                                  y + SCAN_OFFSET_X*math.sin(yaw), yaw, scan.ranges, **angle)
                            visits.mark(x, y)
                            obs = {"vector": obs, "map": encode_ego_map_4x64x64(
                                grid.grid, (grid.origin_x, grid.origin_y), grid.resolution,
                                visits.grid, pose, goal[:2], extent_m=MAP_EXTENT_M)}
                        pos_err = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
                        if self.contract.get("reward_version", 0) >= 8:
                            reached = pos_err <= arrival.pos_tol
                        else:
                            reached, _ = arrival.update(pos_err, wrap_angle(goal[2] - pose[2]), v, w)
                        if reached:
                            self.stop()
                            self.server.set_succeeded(result)
                            return
                        linear, angular, _, valid, error = safe_scale_action(predict(self.session, obs))
                        if not valid:
                            raise ValueError(error)
                        # A queued replacement goal or delayed inference invalidates this command.
                        if self.server.is_preempt_requested():
                            continue
                        now, wall = rospy.Time.now(), time.monotonic()
                        if not (self.fresh(scan_sample, now, wall) and self.fresh(odom_sample, now, wall)):
                            raise ValueError("Sensor data expired during inference")
                        if not 0. <= (now - started).to_sec() < self.goal_timeout:
                            break
                        command = Twist()
                        command.linear.x, command.angular.z = linear, angular
                        self.publisher.publish(command)
                        prev_cmd = (linear, angular)
                        last_stamp = scan.header.stamp
                        feedback = MoveBaseFeedback()
                        feedback.base_position.header = odom.header
                        feedback.base_position.pose = odom.pose.pose
                        self.server.publish_feedback(feedback)
                except (TransformException, ValueError) as exc:
                    self.stop()
                    history.reset()
                    arrival.reset()
                    prev_cmd = (0., 0.)
                    last_stamp = None
                    rospy.logwarn_throttle(5., "Scratch PPO stopped: %s", exc)
                # Wall time keeps the stale-input stop active across a paused ROS clock.
                time.sleep(.025)
        except Exception as exc:
            reason = str(exc)
            rospy.logerr("Scratch PPO goal aborted: %s", reason)
        finally:
            stop_planner.set()
            if planner_thread is not None:
                planner_thread.join(timeout=0.5)
            self.stop()
        if self.server.is_active():
            self.server.set_aborted(result, text=reason)


def main():
    rospy.init_node("scratch_navigation")
    ScratchNavigation()
    rospy.spin()
