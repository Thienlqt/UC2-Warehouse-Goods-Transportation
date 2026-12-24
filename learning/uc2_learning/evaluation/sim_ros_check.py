"""Step 13 simulator vs. ROS guard motion comparison and AGVController sign check."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time

import numpy as np

from uc2_learning.data.replay import load_episode
from uc2_learning.limits import LEGACY_VELOCITY_LIMITS, MAX_VEL_THETA, MAX_VEL_X, MIN_VEL_X
from uc2_learning.env.geometry import (
    DT_DECISION,
    DT_PHYSICS,
    LAG,
    RADIUS,
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    SCAN_RAYS,
    body_clearance,
    cast_scan,
)
from uc2_learning.env.observations import encode_lidar_72, wrap_angle
from uc2_learning.env.physics import step_unicycle
from uc2_learning.env.traffic import SCENES

MANEUVERS = (
    {"name": "straight", "v": 0.20, "w": 0.0, "duration_s": 3.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "curved_left", "v": 0.15, "w": 0.30, "duration_s": 3.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "curved_right", "v": 0.15, "w": -0.30, "duration_s": 3.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "reverse", "v": -0.05, "w": 0.0, "duration_s": 4.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "in_place_left", "v": 0.0, "w": 0.50, "duration_s": 3.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "in_place_right", "v": 0.0, "w": -0.50, "duration_s": 3.0, "scene": "empty_aisle", "start": (0.0, 0.0, 0.0)},
    {"name": "braking_guard_wall", "v": 0.20, "w": 0.0, "duration_s": 4.5, "scene": "open_box", "start": (2.65, 0.0, 0.0)},
)


def current_limit_maneuvers():
    """Repeat the historical geometry and timing at the current command limits."""
    linear_ratio = MAX_VEL_X / LEGACY_VELOCITY_LIMITS["max_vel_x"]
    angular_ratio = MAX_VEL_THETA / LEGACY_VELOCITY_LIMITS["max_vel_theta"]
    return tuple(dict(m, v=m["v"] * linear_ratio if m["v"] > 0 else m["v"],
                      w=m["w"] * angular_ratio) for m in MANEUVERS)


def _vw_to_action(v, w):
    drive = v / MAX_VEL_X if v >= 0.0 else v / abs(MIN_VEL_X)
    turn = w / MAX_VEL_THETA
    return np.array([drive, turn], dtype=np.float32)


def run_python_maneuvers(maneuvers=MANEUVERS):
    """Run canonical maneuvers through WarehouseEnv (including apply_guard)."""
    from uc2_learning.env.warehouse_env import WarehouseEnv

    results = {}
    for m in maneuvers:
        env = WarehouseEnv(
            scene=m["scene"],
            obs_mode="vector",
            map_mode="known",
            goal_mode="fixed",
            time_limit=m["duration_s"] + 10.0,
            guard_enabled=True,
            scan_noise=0.0,
        )
        sx, sy, syaw = m["start"]
        env.reset(seed=0, options={"start_pose": (sx, sy, syaw), "goal_pose": (sx + 10.0, sy, 0.0)})
        action = _vw_to_action(m["v"], m["w"])
        n_steps = int(round(m["duration_s"] / DT_DECISION))
        first_guard_s = None
        last_grd = (m["v"], m["w"])
        clearance = 99.
        for k in range(n_steps):
            _obs, _rew, term, trunc, info = env.step(action)
            cmd = info["command"]
            clearance = min(clearance, info["clearance"])
            last_grd = cmd["guarded_cmd"]
            if cmd["guard_intervened"] and first_guard_s is None:
                first_guard_s = round((k + 1) * DT_DECISION, 2)
            if term or trunc:
                break
        rx, ry, ryaw = env.get_robot_pose()
        meas_v, meas_w = info["command"]["measured_velocity"]
        results[m["name"]] = {
            "final_x": round(float(rx), 4),
            "final_y": round(float(ry), 4),
            "final_yaw": round(float(wrap_angle(ryaw)), 4),
            "displacement_m": round(float(math.hypot(rx - sx, ry - sy)), 4),
            "final_v": round(float(meas_v), 4),
            "final_w": round(float(meas_w), 4),
            "final_guarded_v": round(float(last_grd[0]), 4),
            "final_guarded_w": round(float(last_grd[1]), 4),
            "first_guard_intervention_s": first_guard_s,
            "requested_v_mps": m["v"],
            "requested_w_rps": m["w"],
            "min_body_clearance_m": round(clearance, 4),
            "contact": info["contact"],
            "steps": k + 1,
        }
    return results


def run_ros_maneuvers(maneuvers=MANEUVERS, port=11390, rate=1.0):
    """Run the same maneuvers through real ROS Noetic cmd_vel_guard and tf_odometry."""
    os.environ["ROS_MASTER_URI"] = f"http://localhost:{port}"
    import rospy
    from geometry_msgs.msg import TransformStamped, Twist
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

    launch_xml = f"""<launch>
  <param name="/use_sim_time" value="true"/>
  <node pkg="unity_slam_example" type="cmd_vel_guard" name="cmd_vel_guard">
    <param name="robot_radius" value="{RADIUS}"/>
    <param name="time_before_collision" value="1.2"/>
    <param name="simulation_time_step" value="0.1"/>
    <param name="min_points" value="6"/>
    <param name="source_timeout" value="1.0"/>
  </node>
  <node pkg="unity_slam_example" type="tf_odometry" name="unity_tf_odometry"/>
</launch>
"""
    work = tempfile.mkdtemp(prefix="sim-ros-check-")
    log_path = os.path.join(work, "nodes.log")
    launch_path = os.path.join(work, "guard_check.launch")
    with open(launch_path, "w", encoding="utf-8") as handle:
        handle.write(launch_xml)

    log_f = open(log_path, "w", encoding="utf-8")
    roslaunch = subprocess.Popen(
        ["roslaunch", "-p", str(port), launch_path],
        stdout=log_f,
        stderr=log_f,
        start_new_session=True,
    )
    stop = threading.Event()
    results = {}
    try:
        deadline = time.monotonic() + 30.0
        while True:
            try:
                rospy.get_master().getSystemState()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"No ROS master on port {port}")
                time.sleep(0.2)

        rospy.set_param("/use_sim_time", True)
        rospy.init_node("sim_ros_check", disable_signals=True)
        m0, base = time.monotonic(), 1000.0

        def sim_now():
            return base + rate * (time.monotonic() - m0)

        clock_pub = rospy.Publisher("/clock", Clock, queue_size=10)

        def clock_loop():
            while not stop.is_set():
                clock_pub.publish(Clock(clock=rospy.Time.from_sec(sim_now())))
                time.sleep(0.002)

        threading.Thread(target=clock_loop, daemon=True).start()

        state = {
            "x": 0.0,
            "y": 0.0,
            "yaw": 0.0,
            "v": 0.0,
            "w": 0.0,
            "cmd": (0.0, 0.0),
            "cmd_mono": None,
            "boxes": [],
            "odom": (0.0, 0.0),
        }
        cmd_event = threading.Event()

        def on_guarded(msg):
            state["cmd"] = (float(msg.linear.x), float(msg.angular.z))
            state["cmd_mono"] = time.monotonic()
            cmd_event.set()

        def on_odom(msg):
            state["odom"] = (float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z))

        rospy.Subscriber("/cmd_vel", Twist, on_guarded, queue_size=10)
        rospy.Subscriber("/odom", Odometry, on_odom, queue_size=10)
        nav_pub = rospy.Publisher("/cmd_vel_nav", Twist, queue_size=10)
        scan_pub = rospy.Publisher("/scan", LaserScan, queue_size=5)
        tf_br, static_br = TransformBroadcaster(), StaticTransformBroadcaster()

        statics = []
        for parent, child, z in (
            ("map", "odom", 0.0),
            ("base_footprint", "base_link", 0.0),
            ("base_link", "base_scan", 0.2),
        ):
            t = TransformStamped()
            t.header.stamp = rospy.Time.from_sec(base)
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.z = z
            t.transform.rotation.w = 1.0
            statics.append(t)
        static_br.sendTransform(statics)

        def publish_tf_and_scan(stamp_sec):
            stamp = rospy.Time.from_sec(stamp_sec)
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, "odom", "base_footprint"
            t.transform.translation.x, t.transform.translation.y = state["x"], state["y"]
            t.transform.rotation.z = math.sin(state["yaw"] / 2.0)
            t.transform.rotation.w = math.cos(state["yaw"] / 2.0)
            tf_br.sendTransform(t)

            ranges = cast_scan(
                state["x"],
                state["y"],
                state["yaw"],
                state["boxes"],
                noise=0.0,
                n_rays=SCAN_RAYS,
                range_min=SCAN_RANGE_MIN,
                range_max=SCAN_RANGE_MAX,
            )
            scan = LaserScan(ranges=ranges.tolist())
            scan.header.stamp, scan.header.frame_id = stamp, "base_scan"
            scan.angle_min, scan.angle_max = 0.0, math.radians(359)
            scan.angle_increment = math.radians(1)
            scan.range_min, scan.range_max, scan.scan_time = SCAN_RANGE_MIN, SCAN_RANGE_MAX, DT_DECISION
            scan_pub.publish(scan)

        # Wait for cmd_vel_guard to connect before warming up TF + scan buffers
        conn_deadline = time.monotonic() + 15.0
        while nav_pub.get_num_connections() == 0 or scan_pub.get_num_connections() == 0:
            if time.monotonic() > conn_deadline:
                raise RuntimeError("Timed out waiting for cmd_vel_guard connections")
            time.sleep(0.1)

        # Let cmd_vel_guard and tf_odometry initialize TF + scan buffers
        for _ in range(15):
            publish_tf_and_scan(sim_now())
            time.sleep(0.05 / rate)

        for m in maneuvers:
            sx, sy, syaw = m["start"]
            state["x"], state["y"], state["yaw"] = float(sx), float(sy), float(syaw)
            state["v"], state["w"] = 0.0, 0.0
            state["cmd"] = (0.0, 0.0)
            state["boxes"] = list(SCENES[m["scene"]].get("boxes", []))

            # Send zero commands + fresh scan so tf_odometry and guard settle cleanly
            for _ in range(3):
                publish_tf_and_scan(sim_now())
                nav_pub.publish(Twist())
                time.sleep(0.05 / rate)

            n_steps = int(round(m["duration_s"] / DT_DECISION))
            first_guard_s = None
            delays_ms = []
            commands = []
            clearance = 99.
            for k in range(n_steps):
                publish_tf_and_scan(sim_now())
                cmd_event.clear()
                t_send = time.monotonic()
                req = Twist()
                req.linear.x = float(m["v"])
                req.angular.z = float(m["w"])
                nav_pub.publish(req)
                if not cmd_event.wait(timeout=0.5):
                    raise RuntimeError(f"Missing ROS guard response for {m['name']} step {k}")
                delays_ms.append((state["cmd_mono"] - t_send) * 1000.0)

                grd_v, grd_w = state["cmd"]
                commands.append({"v": grd_v, "w": grd_w})
                if (abs(grd_v - m["v"]) > 1e-3 or abs(grd_w - m["w"]) > 1e-3) and first_guard_s is None:
                    first_guard_s = round((k + 1) * DT_DECISION, 2)

                for _ in range(5):
                    state["x"], state["y"], state["yaw"], state["v"], state["w"] = step_unicycle(
                        state["x"],
                        state["y"],
                        state["yaw"],
                        state["v"],
                        state["w"],
                        grd_v,
                        grd_w,
                        dt=DT_PHYSICS,
                        lag=LAG,
                    )
                    clearance = min(clearance, body_clearance(
                        state["x"], state["y"], state["yaw"], state["boxes"]))
                    publish_tf_and_scan(sim_now())
                    time.sleep(DT_PHYSICS / rate)

            results[m["name"]] = {
                "final_x": round(float(state["x"]), 4),
                "final_y": round(float(state["y"]), 4),
                "final_yaw": round(float(wrap_angle(state["yaw"])), 4),
                "displacement_m": round(float(math.hypot(state["x"] - sx, state["y"] - sy)), 4),
                "final_v": round(float(state["v"]), 4),
                "final_w": round(float(state["w"]), 4),
                "odom_v": round(float(state["odom"][0]), 4),
                "odom_w": round(float(state["odom"][1]), 4),
                "final_guarded_v": round(float(state["cmd"][0]), 4),
                "final_guarded_w": round(float(state["cmd"][1]), 4),
                "first_guard_intervention_s": first_guard_s,
                "min_body_clearance_m": round(clearance, 4),
                "contact": clearance <= 0,
                "guarded_commands": commands,
                "mean_guard_delay_ms": round(float(np.mean(delays_ms)), 2) if delays_ms else None,
            }
        return results
    finally:
        stop.set()
        rospy.signal_shutdown("done")
        if roslaunch.poll() is None:
            os.killpg(roslaunch.pid, signal.SIGINT)
        try:
            roslaunch.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(roslaunch.pid, signal.SIGKILL)
            roslaunch.wait()
        log_f.close()


def replay_recorded_episode(episode_dir):
    """Replay recorded guarded commands in WarehouseEnv and measure pose/scan parity."""
    from uc2_learning.env.warehouse_env import WarehouseEnv

    meta, steps, _labels = load_episode(episode_dir)
    if len(steps) < 2:
        raise ValueError(f"Replay requires at least two observations: {episode_dir}")

    scene_name = meta.get("scene", "cross")
    env = WarehouseEnv(
        scene=scene_name,
        obs_mode="vector",
        map_mode="known",
        goal_mode="fixed",
        time_limit=100.0,
        guard_enabled=False,
        scan_noise=0.0,
    )
    first_odom = steps[0]["observation"]["odom"]
    env.reset(
        seed=int(meta.get("seed", 0)),
        options={"start_pose": (first_odom["x"], first_odom["y"], first_odom["yaw"])},
    )

    v_errs, w_errs, scan_mses = [], [], []
    # Open-loop replay using recorded guarded commands
    for index, (step, following) in enumerate(zip(steps, steps[1:]), 1):
        grd = step["command_stages"]["guarded_cmd_vel"]
        v_cmd = 0.0 if grd.get("missing") or grd.get("vx") is None else float(grd["vx"])
        w_cmd = 0.0 if grd.get("missing") or grd.get("wz") is None else float(grd["wz"])
        obs, _r, term, trunc, info = env.step(_vw_to_action(v_cmd, w_cmd))
        # The simulated post-action state belongs to the following decision.
        rec_odom = following["observation"]["odom"]
        if rec_odom is not None:
            mv, mw = info["command"]["measured_velocity"]
            v_errs.append(mv - float(rec_odom["vx"]))
            w_errs.append(mw - float(rec_odom["wz"]))
        rec_scan = following["observation"].get("scan")
        if rec_scan and rec_scan.get("ranges"):
            geometry = {key: rec_scan[key] for key in
                        ("angle_min", "angle_increment", "range_min", "range_max") if key in rec_scan}
            rec_72 = encode_lidar_72(rec_scan["ranges"], **geometry)
            sim_72 = obs[-1, :72]
            scan_mses.append(float(np.mean((sim_72 - rec_72) ** 2)))
        if term or trunc:
            break

    last_odom = following["observation"]["odom"]
    if not last_odom:
        raise ValueError(f"Missing final odometry at replay step {index}")
    sx, sy, syaw = env.get_robot_pose()
    final_pos_err = math.hypot(sx - last_odom["x"], sy - last_odom["y"])
    final_yaw_err = abs(wrap_angle(syaw - last_odom["yaw"]))

    return {
        "episode_id": meta["episode_id"],
        "scene": scene_name,
        "steps_replayed": index,
        "final_pos_error_m": round(float(final_pos_err), 4),
        "final_yaw_error_rad": round(float(final_yaw_err), 4),
        "v_rmse_mps": round(float(np.sqrt(np.mean(np.square(v_errs)))), 4) if v_errs else None,
        "w_rmse_rps": round(float(np.sqrt(np.mean(np.square(w_errs)))), 4) if w_errs else None,
        "scan_sector_rmse_norm": round(float(np.sqrt(np.mean(scan_mses))), 4) if scan_mses else None,
    }


def inspect_agv_controller(cs_path):
    """Verify Unity AGVController.cs differential-drive sign conversion and constants."""
    with open(cs_path, "r", encoding="utf-8") as handle:
        text = handle.read()

    wheel_radius = float(re.search(r"wheelRadius\s*=\s*([0-9.]+)f", text).group(1))
    track_width = float(re.search(r"trackWidth\s*=\s*([0-9.]+)f", text).group(1))
    ros_timeout = float(re.search(r"ROSTimeout\s*=\s*([0-9.]+)f", text).group(1))
    negates_angular = bool(re.search(r"RobotInput\s*\(\s*rosLinear\s*,\s*-\s*rosAngular\s*\)", text))

    # Simulate RobotInput(rosLinear, -rosAngular) wheel commands (deg/s)
    def wheel_speeds(v_ros, w_ros):
        rot_speed = -w_ros if negates_angular else w_ros
        base = v_ros / wheel_radius
        diff = (rot_speed * track_width) / wheel_radius
        w1 = math.degrees(base + diff / 2.0)
        w2 = math.degrees(base - diff / 2.0)
        return round(w1, 2), round(w2, 2)

    sign_checks = {
        "forward_(0.20,0.0)": wheel_speeds(0.20, 0.0),
        "reverse_(-0.05,0.0)": wheel_speeds(-0.05, 0.0),
        "turn_left_(0.0,+0.50)": wheel_speeds(0.0, 0.50),
        "turn_right_(0.0,-0.50)": wheel_speeds(0.0, -0.50),
        "curve_left_(0.10,+0.30)": wheel_speeds(0.10, 0.30),
    }

    return {
        "path": os.path.basename(cs_path),
        "wheel_radius_m": wheel_radius,
        "track_width_m": track_width,
        "ros_timeout_s": ros_timeout,
        "negates_ros_angular_for_unity_lhs": negates_angular,
        "wheel_speeds_deg_per_s": sign_checks,
        "sign_verified": negates_angular and sign_checks["turn_left_(0.0,+0.50)"][0] < 0 and sign_checks["turn_left_(0.0,+0.50)"][1] > 0,
    }


def build_motion_comparison(py_res, ros_res, replay_res, agv_info):
    """Assemble full Step 13 comparison report."""
    comparisons = {}
    for name, py in py_res.items():
        entry = {"python": py}
        if ros_res and name in ros_res:
            ros = ros_res[name]
            entry["ros"] = {key: value for key, value in ros.items() if key != "guarded_commands"}
            entry["diff"] = {
                "dx_m": round(abs(py["final_x"] - ros["final_x"]), 4),
                "dy_m": round(abs(py["final_y"] - ros["final_y"]), 4),
                "dyaw_rad": round(abs(wrap_angle(py["final_yaw"] - ros["final_yaw"])), 4),
                "dv_mps": round(abs(py["final_v"] - ros["final_v"]), 4),
                "dw_rps": round(abs(py["final_w"] - ros["final_w"]), 4),
            }
        comparisons[name] = entry

    return {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unity_live_calibration": "pending_unity_editor_session",
        "maneuvers": comparisons,
        "recorded_episode_replay": replay_res,
        "agv_controller_check": agv_info,
    }


def render_motion_markdown(report):
    lines = [
        "# Step 13 Simulator vs. ROS Motion Comparison",
        "",
        f"Generated: `{report['created_utc']}`",
        f"Unity live calibration: `{report['unity_live_calibration']}`",
        "",
        "## Canonical Maneuvers (Python `WarehouseEnv` vs. Live ROS `cmd_vel_guard` + `tf_odometry`)",
        "",
        "| Maneuver | Py final `(x, y, yaw)` | ROS final `(x, y, yaw)` | Abs dx (m) | Abs dy (m) | Abs dyaw (rad) | Py guard (s) | ROS guard (s) | ROS delay (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["maneuvers"].items():
        py = item["python"]
        ros = item.get("ros")
        diff = item.get("diff")
        py_pose = f"({py['final_x']:.3f}, {py['final_y']:.3f}, {py['final_yaw']:.3f})"
        ros_pose = (
            f"({ros['final_x']:.3f}, {ros['final_y']:.3f}, {ros['final_yaw']:.3f})"
            if ros
            else "—"
        )
        lines.append(
            f"| `{name}` | {py_pose} | {ros_pose} | "
            f"{diff['dx_m'] if diff else '—'} | {diff['dy_m'] if diff else '—'} | "
            f"{diff['dyaw_rad'] if diff else '—'} | {py['first_guard_intervention_s']} | "
            f"{ros['first_guard_intervention_s'] if ros else '—'} | "
            f"{ros.get('mean_guard_delay_ms', '—') if ros else '—'} |"
        )

    brake = report["maneuvers"].get("braking_guard_wall", {})
    if "min_body_clearance_m" in brake.get("python", {}):
        lines.extend(["", "## Wall braking", ""])
        for label in ("python", "ros"):
            if label in brake and "min_body_clearance_m" in brake[label]:
                row = brake[label]
                lines.append(f"- {label.capitalize()} requested {brake['python']['requested_v_mps']:.2f} m/s. "
                             f"Minimum body clearance was {row['min_body_clearance_m']:.3f} m "
                             f"and final forward speed was {row['final_v']:.4f} m/s.")
    if "unity_replay" in report:
        lines += [
            "", "## Headless Unity guard replay", "",
            "Three flat-floor prefab runs per maneuver were used for fitting and three fresh runs for validation.",
            "Both used the same recorded ROS guard outputs. The limits were frozen at the largest fitting error plus the observed repeat spread, rounded up.",
            "This measures repeatability on those commands. Live ROS-to-Unity transport and sensor feedback remain unverified.",
            "", "| Maneuver | Peak position error (m) | Peak yaw error (rad) | Within limits |",
            "|---|---:|---:|---|",
        ]
        braking = None
        for name, row in report["unity_replay"].items():
            pos, yaw = row["peak_m_rad"]
            lines.append(f"| {name} | {pos} | {yaw} | {row['passed']} |")
            if "distance_after_first_reduction_m" in row:
                braking = row["distance_after_first_reduction_m"]
        if braking:
            lines += ["", f"After the first speed reduction Unity traveled {braking['unity']} m and Python predicted {braking['predicted']} m."]
        lines += [
                  "", "The optional [motor profile](../../configs/unity_motor.json) changes the simulated response only. The default ROS model remains unchanged.",
                  "The prefab places base_scan 0.064 m behind the base. Use scan_offset_x=-0.064 for the prefab and zero for the ROS scenario runner."]

    rep = report.get("recorded_episode_replay")
    if rep:
        lines += [
            "",
            "## Recorded DWA Episode Replay (`sample_episode_cross_s0`)",
            "",
            f"- Steps replayed: `{rep['steps_replayed']}`",
            f"- Final position error: `{rep['final_pos_error_m']} m`, yaw error: `{rep['final_yaw_error_rad']} rad`",
            f"- Velocity RMSE: `v={rep['v_rmse_mps']} m/s`, `w={rep['w_rmse_rps']} rad/s`",
            f"- Normalized scan sector RMSE: `{rep['scan_sector_rmse_norm']}`",
        ]

    agv = report.get("agv_controller_check")
    if agv:
        lines += [
            "",
            "## Unity `AGVController.cs` Sign & Scale Check",
            "",
            f"- `wheelRadius={agv['wheel_radius_m']} m`, `trackWidth={agv['track_width_m']} m`, `ROSTimeout={agv['ros_timeout_s']} s`",
            f"- Negates `rosAngular` for Unity left-handed frame (`RobotInput(rosLinear, -rosAngular)`): `{agv['negates_ros_angular_for_unity_lhs']}`",
            f"- `sign_verified`: `{agv['sign_verified']}`",
            f"- Wheel speeds (deg/s) `(wheel1, wheel2)`: `{json.dumps(agv['wheel_speeds_deg_per_s'], sort_keys=True)}`",
        ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    default_cs = os.path.join(repo_root, "UnityProject", "Assets", "Scripts", "AGVController.cs")
    default_ep = os.path.join(repo_root, "learning", "runs", "baseline", "sample_episode_cross_s0")

    parser = argparse.ArgumentParser(description="Run Step 13 simulator vs. ROS motion comparison.")
    parser.add_argument("--current-limits", action="store_true",
                        help="Exercise the new command limits while preserving the historical replay by default")
    parser.add_argument("--run-ros", action="store_true", help="Run live ROS cmd_vel_guard + tf_odometry comparison")
    parser.add_argument("--ros-only-json", default="", help="Run ONLY ROS maneuvers (ROS Python 3.8) and save JSON")
    parser.add_argument("--ros-json", default="", help="Load pre-captured ROS maneuver JSON for comparison")
    parser.add_argument("--port", type=int, default=11390, help="ROS master port for --run-ros/--ros-only-json")
    parser.add_argument("--rate", type=float, default=1.0, help="Sim clock rate for --run-ros/--ros-only-json")
    parser.add_argument("--episode-dir", default=default_ep, help="Recorded DWA episode directory to replay")
    parser.add_argument("--agv-cs", default=default_cs, help="Path to Unity AGVController.cs")
    parser.add_argument("--out-json", default="", help="Output JSON comparison report path")
    parser.add_argument("--out-md", default="", help="Output Markdown comparison report path")
    parser.add_argument("--unity-validation", help="Separate Unity Play Mode CSV for the frozen motor profile")
    args = parser.parse_args(argv)

    maneuvers = current_limit_maneuvers() if args.current_limits else MANEUVERS
    if args.ros_only_json:
        ros_res = run_ros_maneuvers(maneuvers, port=args.port, rate=args.rate)
        os.makedirs(os.path.dirname(os.path.abspath(args.ros_only_json)), exist_ok=True)
        with open(args.ros_only_json, "w", encoding="utf-8") as handle:
            json.dump(ros_res, handle, indent=2, sort_keys=True)
            handle.write("\n")
        trace = os.path.join(os.path.dirname(args.ros_only_json), "unity_input.json")
        with open(trace, "w", encoding="utf-8") as handle:
            json.dump({"runs": [{"name": name, "commands": row["guarded_commands"]}
                                for name, row in ros_res.items()]}, handle)
        print(f"Wrote ROS maneuvers: {args.ros_only_json}")
        return 0

    if not args.out_json or not args.out_md:
        parser.error("--out-json and --out-md are required unless --ros-only-json is set")

    py_res = run_python_maneuvers(maneuvers)
    if args.ros_json:
        with open(args.ros_json, "r", encoding="utf-8") as handle:
            ros_res = json.load(handle)
    elif args.run_ros:
        ros_res = run_ros_maneuvers(maneuvers, port=args.port, rate=args.rate)
    else:
        ros_res = None
    replay_res = replay_recorded_episode(args.episode_dir) if args.episode_dir and os.path.isdir(args.episode_dir) else None
    agv_info = inspect_agv_controller(args.agv_cs) if args.agv_cs and os.path.isfile(args.agv_cs) else None

    report = build_motion_comparison(py_res, ros_res, replay_res, agv_info)
    if args.unity_validation:
        from pathlib import Path
        from hashlib import sha256
        from uc2_learning.evaluation.unity_response import load_runs, score

        model = json.loads((Path(repo_root) / "learning/configs/unity_motor.json").read_text())
        capture = Path(args.unity_validation)
        if not args.ros_json or sha256(Path(args.ros_json).read_bytes()).hexdigest() != model["guard_sha256"]:
            parser.error("Supply the calibration guard trace with --ros-json")
        if sha256(capture.read_bytes()).hexdigest() == model["fit_sha256"]:
            parser.error("Use a new validation capture")
        report["unity_replay"] = score(load_runs(capture, ros_res), model)
        report["unity_live_calibration"] = "prefab_replay_only"
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as handle:
        handle.write(render_motion_markdown(report))

    print(f"Wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
