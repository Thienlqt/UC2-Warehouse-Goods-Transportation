"""Local ROS adapter for Step 3 complete episode recording and controller diagnostics."""

from collections import deque
import json
import math
import os
import sys
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped, Twist
from move_base_msgs.msg import MoveBaseActionResult
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from uc2_vision_msgs.msg import Detection3DArray

from .perception.ros_utils import quaternion_to_yaw
from .predicted_obstacles import tracks_from_detections


def _ensure_learning_on_path():
    try:
        import uc2_learning  # noqa: F401
        return
    except ImportError:
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "..")
        )
        learning_dir = os.path.join(repo_root, "learning")
        if os.path.isdir(learning_dir) and learning_dir not in sys.path:
            sys.path.insert(0, learning_dir)


_ensure_learning_on_path()

from uc2_learning.data.episode import (  # noqa: E402
    EpisodeWriter,
    SCHEMA_VERSION_RL,
    classify_command_stages,
    make_command_stage,
)
from uc2_learning.data.map_record import EpisodeMaps  # noqa: E402
from uc2_learning.env.observations import encode_frame_128  # noqa: E402


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _tf_to_dict(tf_msg):
    t = tf_msg.transform
    return {
        "x": float(t.translation.x),
        "y": float(t.translation.y),
        "yaw": float(quaternion_to_yaw(t.rotation)),
        "stamp": float(tf_msg.header.stamp.to_sec()),
    }


def _compute_normalized_features(scan_payload, odom_payload, route_payload, dwa_stage, prev_cmd):
    """Build a finite normalized feature list (72 lidar sectors + motion + route + dwa + prev)."""
    sectors = [1.0] * 72
    if scan_payload is not None and scan_payload.get("ranges"):
        ranges = scan_payload["ranges"]
        angle_min = float(scan_payload["angle_min"])
        angle_inc = float(scan_payload["angle_increment"])
        rmin = float(scan_payload["range_min"])
        rmax = float(scan_payload["range_max"])
        sector_mins = [6.0] * 72
        for i, r in enumerate(ranges):
            if math.isinf(r) and r > 0.0:
                val = 6.0
            elif not math.isfinite(r) or r < rmin or r > rmax:
                continue
            else:
                val = min(max(float(r), 0.0), 6.0)
            ang = _wrap_angle(angle_min + i * angle_inc)
            deg = math.degrees(ang) % 360.0
            idx = int(deg // 5.0) % 72
            if val < sector_mins[idx]:
                sector_mins[idx] = val
        sectors = [round(v / 6.0, 6) for v in sector_mins]

    vx = float(odom_payload["vx"]) if odom_payload else 0.0
    wz = float(odom_payload["wz"]) if odom_payload else 0.0
    wp_dist = float(route_payload["waypoint_distance"]) if route_payload else 0.0
    wp_bearing = float(route_payload["waypoint_bearing"]) if route_payload else 0.0
    dwa_vx = float(dwa_stage["vx"]) if dwa_stage and not dwa_stage["missing"] else 0.0
    dwa_wz = float(dwa_stage["wz"]) if dwa_stage and not dwa_stage["missing"] else 0.0
    feats = sectors + [
        vx,
        wz,
        wp_dist,
        wp_bearing,
        dwa_vx,
        dwa_wz,
        float(prev_cmd[0]),
        float(prev_cmd[1]),
    ]
    return [float(x) if math.isfinite(x) else 0.0 for x in feats]


class RosExperienceRecorder:
    """Subscribe to ROS navigation topics and write causal Step 3 episodes."""

    def __init__(
        self,
        output_dir,
        episode_meta,
        stale_threshold_s=0.25,
        pipeline_delay_max_s=0.05,
        buffer_len=200,
        navigation_mode=None,
    ):
        self.stale_threshold_s = float(stale_threshold_s)
        self.pipeline_delay_max_s = float(pipeline_delay_max_s)
        self.navigation_mode = str(navigation_mode or episode_meta.get("navigation_mode", "baseline"))
        meta = dict(episode_meta)
        meta["navigation_mode"] = self.navigation_mode
        meta.setdefault("schema_version", SCHEMA_VERSION_RL)
        self._maps = EpisodeMaps()
        self.writer = EpisodeWriter(output_dir, meta)

        self._lock = threading.Lock()
        self._buffers = {
            "scan": deque(maxlen=buffer_len),
            "odom": deque(maxlen=buffer_len),
            "route": deque(maxlen=buffer_len),
            "goal": deque(maxlen=buffer_len),
            "obstacles": deque(maxlen=buffer_len),
            "map": deque(maxlen=20),
            "cmd_vel_dwa": deque(maxlen=buffer_len),
            "cmd_vel_rl": deque(maxlen=buffer_len),
            "cmd_vel_nav": deque(maxlen=buffer_len),
            "cmd_vel": deque(maxlen=buffer_len),
            "move_base_result": deque(maxlen=buffer_len),
        }
        self._seq_counts = {k: 0 for k in self._buffers}
        self._prev_cmd_counts = {
            "cmd_vel_dwa": 0,
            "cmd_vel_rl": 0,
            "cmd_vel_nav": 0,
            "cmd_vel": 0,
        }
        self._prev_guarded = (0.0, 0.0)
        self._prev_goal_dist = None
        self._last_decision_id = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer)
        self.diag_pub = rospy.Publisher("/experience_recorder/diagnostics", String, queue_size=20)

        self._subs = [
            rospy.Subscriber("/scan", LaserScan, self._on_scan, queue_size=10),
            rospy.Subscriber("/odom", Odometry, self._on_odom, queue_size=20),
            rospy.Subscriber("/move_base/NavfnROS/plan", Path, self._on_plan, queue_size=5),
            rospy.Subscriber("/move_base_simple/goal", PoseStamped, self._on_goal, queue_size=5),
            rospy.Subscriber("/obstacles", Detection3DArray, self._on_obstacles, queue_size=10),
            rospy.Subscriber("/map", OccupancyGrid, self._on_map, queue_size=2),
            rospy.Subscriber("/cmd_vel_dwa", Twist, lambda m: self._on_twist("cmd_vel_dwa", m), queue_size=20),
            rospy.Subscriber("/cmd_vel_rl", Twist, lambda m: self._on_twist("cmd_vel_rl", m), queue_size=20),
            rospy.Subscriber("/cmd_vel_nav", Twist, lambda m: self._on_twist("cmd_vel_nav", m), queue_size=20),
            rospy.Subscriber("/cmd_vel", Twist, lambda m: self._on_twist("cmd_vel", m), queue_size=20),
            rospy.Subscriber("/move_base/result", MoveBaseActionResult, self._on_result, queue_size=5),
        ]

    def _push(self, key, acq_time, payload):
        now_sim = rospy.Time.now().to_sec()
        now_mono = time.monotonic()
        with self._lock:
            self._seq_counts[key] += 1
            self._buffers[key].append((acq_time, now_sim, now_mono, payload, self._seq_counts[key]))

    def _on_scan(self, msg):
        acq = msg.header.stamp.to_sec()
        payload = {
            "frame_id": msg.header.frame_id,
            "angle_min": float(msg.angle_min),
            "angle_max": float(msg.angle_max),
            "angle_increment": float(msg.angle_increment),
            "range_min": float(msg.range_min),
            "range_max": float(msg.range_max),
            "ranges": [float(r) for r in msg.ranges],
        }
        self._push("scan", acq, payload)

    def _on_odom(self, msg):
        acq = msg.header.stamp.to_sec()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        t = msg.twist.twist
        payload = {
            "x": float(p.x),
            "y": float(p.y),
            "yaw": float(quaternion_to_yaw(q)),
            "vx": float(t.linear.x),
            "vy": float(t.linear.y),
            "wz": float(t.angular.z),
        }
        self._push("odom", acq, payload)

    def _on_plan(self, msg):
        acq = msg.header.stamp.to_sec()
        pts = [(float(ps.pose.position.x), float(ps.pose.position.y)) for ps in msg.poses]
        payload = {
            "frame_id": msg.header.frame_id,
            "num_poses": len(pts),
            "waypoints": pts,
        }
        self._push("route", acq, payload)

    def _on_goal(self, msg):
        acq = msg.header.stamp.to_sec()
        p = msg.pose.position
        q = msg.pose.orientation
        payload = {
            "frame_id": msg.header.frame_id,
            "x": float(p.x),
            "y": float(p.y),
            "yaw": float(quaternion_to_yaw(q)),
        }
        self._push("goal", acq, payload)

    def _on_obstacles(self, msg):
        acq = msg.header.stamp.to_sec()
        tracks = tracks_from_detections(msg)
        valid_dets = [det for det in msg.detections if det.results]
        boxes = []
        for det, tr in zip(valid_dets, tracks):
            boxes.append(
                {
                    "id": str(det.id),
                    "x": float(tr.x),
                    "y": float(tr.y),
                    "yaw": float(tr.yaw),
                    "length": float(tr.length),
                    "width": float(tr.width),
                    "vx": float(tr.vx),
                    "vy": float(tr.vy),
                    "label": str(tr.label),
                    "score": float(tr.score),
                }
            )
        self._push("obstacles", acq, {"frame_id": msg.header.frame_id, "boxes": boxes})

    def _on_twist(self, key, msg):
        self._push(key, None, {"vx": float(msg.linear.x), "wz": float(msg.angular.z)})

    def _on_result(self, msg):
        acq = msg.header.stamp.to_sec()
        payload = {"status": int(msg.status.status), "text": str(msg.status.text)}
        self._push("move_base_result", acq, payload)

    def _on_map(self, msg):
        import numpy as np

        acq = msg.header.stamp.to_sec()
        grid = np.asarray(msg.data, dtype=np.int8).reshape((msg.info.height, msg.info.width))
        payload = {
            "frame_id": msg.header.frame_id,
            "resolution": float(msg.info.resolution),
            "width": int(msg.info.width),
            "height": int(msg.info.height),
            "origin_xy": [float(msg.info.origin.position.x), float(msg.info.origin.position.y)],
            "grid": grid,
        }
        self._push("map", acq, payload)

    def _latest_at_or_before(self, key, decision_sim_time):
        with self._lock:
            buf = self._buffers[key]
            chosen = None
            for entry in reversed(buf):
                acq_t, rec_t, rec_mono, payload, seq = entry
                if rec_t > decision_sim_time + 1e-9:
                    continue
                if acq_t is not None and acq_t > decision_sim_time + 1e-9:
                    continue
                chosen = entry
                break
            return chosen, chosen[4] if chosen else 0

    def _lookup_tf_at_or_before(self, target, source, decision_sim_time):
        for stamp in (rospy.Time.from_sec(decision_sim_time), rospy.Time(0)):
            try:
                tf = self.tf_buffer.lookup_transform(target, source, stamp)
                if tf.header.stamp.to_sec() <= decision_sim_time + 1e-6:
                    return _tf_to_dict(tf)
            except TransformException:
                continue
        return None

    def _build_route_summary(self, route_entry, odom_payload, map_to_base):
        if route_entry is None:
            return None, {"acquisition_time": None, "receipt_time": None, "age": None, "missing": True}
        acq_t, rec_t, _, payload, _ = route_entry
        pts = payload["waypoints"]
        rx = map_to_base["x"] if map_to_base else (odom_payload["x"] if odom_payload else 0.0)
        ry = map_to_base["y"] if map_to_base else (odom_payload["y"] if odom_payload else 0.0)
        ryaw = map_to_base["yaw"] if map_to_base else (odom_payload["yaw"] if odom_payload else 0.0)

        wp_x, wp_y = (pts[-1][0], pts[-1][1]) if pts else (rx, ry)
        if pts:
            # Find closest point on path, then advance >= 1.0 m along path
            best_i = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - rx, pts[i][1] - ry))
            acc = 0.0
            wp_x, wp_y = pts[-1]
            for i in range(best_i, len(pts) - 1):
                seg = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                acc += seg
                if acc >= 1.0:
                    wp_x, wp_y = pts[i + 1]
                    break
        dist = math.hypot(wp_x - rx, wp_y - ry)
        bearing = _wrap_angle(math.atan2(wp_y - ry, wp_x - rx) - ryaw) if dist > 1e-6 else 0.0
        summary = {
            "frame_id": payload["frame_id"],
            "num_poses": payload["num_poses"],
            "waypoint_1m": [float(wp_x), float(wp_y)],
            "waypoint_distance": float(dist),
            "waypoint_bearing": float(bearing),
        }
        return summary, None

    def record_step(self, decision_sim_time, sim_label=None, outcome_overrides=None):
        """Sample all buffered streams at or before decision_sim_time and append one step."""
        sim_t = float(decision_sim_time)
        wall_t = time.monotonic()

        scan_e, _ = self._latest_at_or_before("scan", sim_t)
        odom_e, _ = self._latest_at_or_before("odom", sim_t)
        route_e, _ = self._latest_at_or_before("route", sim_t)
        goal_e, _ = self._latest_at_or_before("goal", sim_t)
        obs_e, _ = self._latest_at_or_before("obstacles", sim_t)
        map_e, _ = self._latest_at_or_before("map", sim_t)
        res_e, _ = self._latest_at_or_before("move_base_result", sim_t)

        def _meta_for(entry):
            if entry is None:
                return {"acquisition_time": None, "receipt_time": None, "age": None, "missing": True}
            acq_t, rec_t, _, _, _ = entry
            ref_t = acq_t if acq_t is not None else rec_t
            return {
                "acquisition_time": None if acq_t is None else float(acq_t),
                "receipt_time": float(rec_t),
                "age": float(sim_t - ref_t),
                "missing": False,
            }

        map_to_odom = self._lookup_tf_at_or_before("map", "odom", sim_t)
        odom_to_base = self._lookup_tf_at_or_before("odom", "base_link", sim_t)
        map_to_base = self._lookup_tf_at_or_before("map", "base_link", sim_t)
        tf_stamp = odom_to_base["stamp"] if odom_to_base else None
        tf_meta = {
            "acquisition_time": tf_stamp,
            "receipt_time": tf_stamp,
            "age": None if tf_stamp is None else float(sim_t - tf_stamp),
            "missing": odom_to_base is None,
        }

        odom_payload = odom_e[3] if odom_e else None
        scan_payload = scan_e[3] if scan_e else None
        goal_payload = goal_e[3] if goal_e else None
        obs_payload = obs_e[3] if obs_e else {"frame_id": "odom", "boxes": []}
        route_summary, _ = self._build_route_summary(route_e, odom_payload, map_to_base)

        # Command stages (Twist messages have no header; use receipt_time + receipt_mono)
        cmd_stages_raw = {}
        for key in ("cmd_vel_dwa", "cmd_vel_rl", "cmd_vel_nav", "cmd_vel"):
            entry, seq_total = self._latest_at_or_before(key, sim_t)
            count_delta = seq_total - self._prev_cmd_counts[key]
            self._prev_cmd_counts[key] = seq_total
            if entry is None:
                cmd_stages_raw[key] = make_command_stage(missing=True, count_since_prev=count_delta)
            else:
                _, rec_t, rec_mono, payload, _ = entry
                cmd_stages_raw[key] = make_command_stage(
                    vx=payload["vx"],
                    wz=payload["wz"],
                    receipt_time=rec_t,
                    receipt_mono=rec_mono,
                    decision_sim_time=sim_t,
                    missing=False,
                    count_since_prev=count_delta,
                )

        command_stages = classify_command_stages(
            dwa=cmd_stages_raw["cmd_vel_dwa"],
            selected=cmd_stages_raw["cmd_vel_rl"],
            nav=cmd_stages_raw["cmd_vel_nav"],
            guarded=cmd_stages_raw["cmd_vel"],
            decision_sim_time=sim_t,
            chosen_speed_fraction=None,
            stale_threshold_s=self.stale_threshold_s,
            pipeline_delay_max_s=self.pipeline_delay_max_s,
            navigation_mode=self.navigation_mode,
        )

        map_payload = map_e[3] if map_e else None
        schema_ver = self.writer.meta.get("schema_version", SCHEMA_VERSION_RL)
        norm_feats = None
        if (
            schema_ver == SCHEMA_VERSION_RL
            and scan_payload is not None
            and odom_payload is not None
            and map_to_base is not None
            and odom_to_base is not None
            and goal_payload is not None
        ):
            try:
                vec128 = encode_frame_128(
                    scan_ranges=scan_payload["ranges"],
                    odom_vx=odom_payload["vx"],
                    odom_wz=odom_payload["wz"],
                    robot_pose_map=(map_to_base["x"], map_to_base["y"], map_to_base["yaw"]),
                    goal_pose_map=(goal_payload["x"], goal_payload["y"], goal_payload["yaw"]),
                    tracks_odom=obs_payload["boxes"],
                    robot_pose_odom=(odom_to_base["x"], odom_to_base["y"], odom_to_base["yaw"]),
                    prev_guarded_cmd=self._prev_guarded,
                    angle_min=scan_payload["angle_min"],
                    angle_increment=scan_payload["angle_increment"],
                    range_min=scan_payload["range_min"],
                    range_max=scan_payload["range_max"],
                )
                norm_feats = vec128.tolist()
            except ValueError:
                norm_feats = None
        if norm_feats is None and schema_ver == "1.0":
            norm_feats = _compute_normalized_features(
                scan_payload,
                odom_payload,
                route_summary,
                command_stages["dwa_proposal"],
                self._prev_guarded,
            )

        map_meta = None
        if map_payload is not None and schema_ver == SCHEMA_VERSION_RL:
            map_meta = self._maps.record(map_payload, map_e[4], map_to_base, goal_payload)

        observation = {
            "observation_timestamp": sim_t,
            "scan": scan_payload,
            "odom": odom_payload,
            "tf": {
                "map_to_odom": map_to_odom,
                "odom_to_base": odom_to_base,
                "map_to_base": map_to_base,
            },
            "route": route_summary,
            "goal": goal_payload,
            "map_update": map_meta,
            "baseline_only": schema_ver != SCHEMA_VERSION_RL or norm_feats is None,
            "full_observation_available": norm_feats is not None and "ego_map_zlib" in (map_meta or {}),
            "tracked_boxes": obs_payload["boxes"],
            "normalized_features": norm_feats,
            "messages_meta": {
                "scan": _meta_for(scan_e),
                "odom": _meta_for(odom_e),
                "tf": tf_meta,
                "route": _meta_for(route_e),
                "goal": _meta_for(goal_e),
                "obstacles": _meta_for(obs_e),
                "map": _meta_for(map_e),
            },
        }

        progress_m = 0.0
        if goal_payload and map_to_base:
            cur_goal_dist = math.hypot(
                goal_payload["x"] - map_to_base["x"],
                goal_payload["y"] - map_to_base["y"],
            )
            if self._prev_goal_dist is not None:
                progress_m = float(self._prev_goal_dist - cur_goal_dist)
            self._prev_goal_dist = cur_goal_dist

        goal_result = "in_progress"
        if res_e is not None:
            st = res_e[3]["status"]
            goal_result = "succeeded" if st == 3 else f"status_{st}"

        outcome = {
            "progress_m": progress_m,
            "reward_components": {},
            "clearance_m": None,
            "mover_clearance_m": None,
            "contact": False,
            "traffic_wait": False,
            "stall": False,
            "recovery": 0,
            "goal_result": goal_result,
            "terminal_reason": None,
        }
        if outcome_overrides:
            outcome.update(outcome_overrides)

        label = sim_label if sim_label is not None else {
            "sim_robot_pose": odom_payload or {},
            "actors": [],
            "contact_events": [],
        }

        decision_id = self.writer.append_step(
            decision_sim_time=sim_t,
            decision_wall_time=wall_t,
            observation=observation,
            command_stages=command_stages,
            outcome=outcome,
            sim_label=label,
        )
        self._last_decision_id = decision_id

        grd = command_stages["guarded_cmd_vel"]
        if not grd["missing"] and grd["vx"] is not None:
            self._prev_guarded = (float(grd["vx"]), float(grd["wz"]))

        diag_payload = {
            "decision_id": decision_id,
            "decision_sim_time": sim_t,
            "dwa_receipt_time": command_stages["dwa_proposal"]["receipt_time"],
            "nav_receipt_time": command_stages["reverse_limited_twist"]["receipt_time"],
            "guarded_receipt_time": command_stages["guarded_cmd_vel"]["receipt_time"],
            "match_ambiguous": command_stages["match_ambiguous"],
            "exclude_from_action_labels": command_stages["exclude_from_action_labels"],
            "dwa_stopped": command_stages["dwa_stopped"],
            "guard_intervened": command_stages["guard_intervened"],
        }
        try:
            self.diag_pub.publish(String(data=json.dumps(diag_payload, sort_keys=True)))
        except rospy.ROSException:
            pass
        return decision_id

    def finalize(self, goal_result="unknown", terminal_reason="unknown"):
        self.writer.finalize(goal_result=goal_result, terminal_reason=terminal_reason)


def main():
    rospy.init_node("experience_recorder")
    output_dir = rospy.get_param("~output_dir", "/tmp/uc2_episode")
    period = float(rospy.get_param("~decision_period_s", 0.1))
    episode_meta = {
        "navigation_mode": rospy.get_param("~navigation_mode", "baseline"),
        "episode_id": rospy.get_param("~episode_id", "ros_episode_0"),
        "parent_scenario_id": rospy.get_param("~parent_scenario_id", "ros_live"),
        "split": rospy.get_param("~split", "historical"),
        "scene": rospy.get_param("~scene", "live"),
        "seed": rospy.get_param("~seed", 0),
        "scan_noise_seed": rospy.get_param("~scan_noise_seed", 0),
        "map": {"mode": rospy.get_param("~map_mode", "live")},
        "source_simulator": rospy.get_param("~source_simulator", "ros_live"),
        "software_revision": rospy.get_param("~software_revision", ""),
        "model_hashes": {"ppo_policy": "", "world_model": ""},
        "decision_period_s": period,
    }
    recorder = RosExperienceRecorder(output_dir=output_dir, episode_meta=episode_meta)
    last_t = [None]

    def on_timer(_event):
        now_t = rospy.Time.now().to_sec()
        if now_t <= 0.0:
            return
        if last_t[0] is not None and now_t <= last_t[0]:
            return
        last_t[0] = now_t
        recorder.record_step(now_t)

    rospy.Timer(rospy.Duration(period), on_timer)
    rospy.on_shutdown(lambda: recorder.finalize(goal_result="stopped", terminal_reason="node_shutdown"))
    rospy.spin()
