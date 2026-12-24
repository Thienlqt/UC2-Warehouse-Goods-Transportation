"""Repeatable avoidance trials against the installed Noetic move_base (no Unity required).

Each trial starts its own ROS master and runs move_base, cmd_vel_guard, tf_odometry,
predicted_obstacles, teleop_assist and (by default) lidar_obstacles + obstacle_fusion with this
package's config, against a simulated robot (unicycle with a 0.3 s motor lag, driven by /cmd_vel)
and a world of boxes, some of them moving. The trial publishes /clock itself, so a busy machine or
a wall-clock jump (Docker Desktop resyncs its VM clock) slows a trial down without changing it.

Run explicitly after building the workspace and sourcing devel/setup.bash:
  python3 test/scenarios.py                  # every scene once
  python3 test/scenarios.py rack_end cross --runs 3
  python3 test/scenarios.py busy --runs 5 --seed 0   # run k: traffic seed k, for every planner
Prints one line per scene: goals reached, time, time stopped, the longest stall and traffic wait
(stall_report), total rotation, closest clearance of the robot's colliders to anything and to
movers (0: contact), how far from the goal it ended, and planner warnings counted in the node
log. These checks do not replace Unity trials.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time

from busy_traffic import BOXES as BUSY_BOXES, GOAL as BUSY_GOAL, Traffic

RADIUS = 0.25                    # robot_radius in config/move_base.yaml
# The Unity TurtleBot3 Waffle's colliders (UnityProject/Assets/turtlebot3/model.urdf), base_link
# frame: the body box (x -0.197..0.069, y +-0.133) and the wheels (x +-0.033, y +-0.153).
# Clearance is measured from these, so a corner swinging into a shelf counts as contact.
BODY = [(-0.197, -0.133, 0.069, 0.133), (-0.033, -0.153, 0.033, 0.153)]
GOAL_TOLERANCE = 0.25            # xy_goal_tolerance: the final turn to the goal heading is free
STALL_SPEED = 0.02               # slower than this (m/s, either way) counts as stalled
LAG = 0.3                        # first-order motor lag (s)
NOISE = 0.01                     # range noise (m)
WALLS = [(5.0, 1.5, 9.0, 0.05), (5.0, -1.5, 9.0, 0.05)]     # a 3 m wide aisle along x

# boxes: (centre x, centre y, half x, half y). movers: boxes moving back and forth,
# (centre x, centre y, half x, half y, vx, vy, start s, travel m). The robot starts at the origin
# facing +x; goal is (x, y) in metres.
SCENES = {
    # Static: a goal behind a shelf or rack, so the route turns round its end.
    'shelf_end': dict(goal=(4.2, 0.5), boxes=[(2.5, 1.0, 0.5, 2.5)]),
    'rack_end': dict(goal=(4.2, 0.5), boxes=[(2.6, 1.0, 0.4, 2.5)] + [
        (2.1, y, 0.05, 0.05) for y in (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5)]),   # uprights in front
    'open_box': dict(goal=(7.0, 0.0), boxes=[(3.5, 0.0, 0.25, 0.25)]),
    # A goal clicked 0.15 m in front of a box: too close for the robot, which must not quietly
    # settle for another point.
    'goal_at_box': dict(goal=(3.6, 0.0), boxes=[(4.0, 0.0, 0.25, 0.25)]),
    'post': dict(goal=(7.0, 0.0), boxes=[(3.5, 0.3, 0.025, 0.025)]),
    'aisle_narrow': dict(goal=(7.0, 0.0), boxes=[(3.5, 0.3, 0.25, 0.25), (3.5, 1.2, 6.0, 0.05),
                                                  (3.5, -1.2, 6.0, 0.05)]),
    # 0.70 m gaps either side of a box for the 0.50 m robot circle: a stress test.
    'aisle_tight': dict(goal=(7.0, 0.0), boxes=[(3.5, 0.0, 0.25, 0.25), (3.5, 1.0, 6.0, 0.05),
                                                 (3.5, -1.0, 6.0, 0.05)]),
    # Moving: a box crossing the route once (0.4 and 0.8 m/s), one coming head-on down an aisle.
    'cross': dict(goal=(8.0, 0.0), movers=[(4.0, -3.0, 0.25, 0.25, 0.0, 0.4, 4.0, 10.0)]),
    'cross_fast': dict(goal=(8.0, 0.0), movers=[(4.0, -3.0, 0.25, 0.25, 0.0, 0.8, 6.0, 10.0)]),
    'headon': dict(goal=(8.0, 0.0), boxes=WALLS,
                   movers=[(9.0, 0.1, 0.25, 0.25, -0.3, 0.0, 0.0, 9.0)]),
    # Known limits (see docs/obstacle_avoidance.md): a faster box from behind that never yields,
    # and a small box sweeping back and forth across the aisle without pausing.
    'overtaken': dict(goal=(8.0, 0.0), boxes=WALLS,
                      movers=[(-2.0, 0.0, 0.25, 0.25, 0.5, 0.0, 2.0, 12.0)]),
    'sweeper': dict(goal=(8.0, 0.0), boxes=WALLS,
                    movers=[(4.0, -1.2, 0.15, 0.15, 0.0, 0.5, 5.0, 2.4)]),
    # Ten carts roaming warehouse aisles from a seed (busy_traffic): the robot crosses the whole
    # floor among them. Traffic waits do not count as stalls (stall_report).
    'busy': dict(goal=BUSY_GOAL, boxes=BUSY_BOXES, traffic=dict(carts=10), limit=240.0),
    # Hard static escape & detour scenes matching uc2_learning/env/traffic.py:
    'dead_end': dict(
        goal=(-2.5, 2.5),
        boxes=[(1.2, 0.0, 0.1, 0.9), (0.0, 0.9, 1.2, 0.1), (0.0, -0.9, 1.2, 0.1)],
        limit=120.0,
    ),
    'blocked_aisle': dict(
        goal=(8.0, 0.0),
        boxes=[(4.0, 0.0, 0.4, 0.7), (4.0, 2.2, 2.5, 0.4), (4.0, -2.2, 2.5, 0.4),
               (4.0, 4.2, 6.0, 0.05), (4.0, -4.2, 6.0, 0.05)],
        limit=120.0,
    ),
}

LAUNCH = """<launch>
  <param name="/use_sim_time" value="true"/>
  <node pkg="move_base" type="move_base" name="move_base">
    <rosparam command="load" file="{config}/move_base.yaml"/>
    <rosparam command="load" file="{config}/move_base_predicted.yaml"/>
    <remap from="cmd_vel" to="cmd_vel_dwa"/>
  </node>
  <node pkg="unity_slam_example" type="reverse_limit" name="reverse_limit">
    {reverse_remap}
  </node>
  {guard}
  <node pkg="unity_slam_example" type="tf_odometry" name="unity_tf_odometry"/>
  <rosparam command="load" file="{config}/perception.yaml"/>
  <node pkg="unity_slam_example" type="predicted_obstacles" name="predicted_obstacles"/>
  <node pkg="unity_slam_example" type="teleop_assist" name="teleop_assist">
    <param name="robot_radius" value="{radius}"/>
  </node>
  {perception}
  {slam}
</launch>
"""
GUARD_NODE = """<node pkg="unity_slam_example" type="cmd_vel_guard" name="cmd_vel_guard">
    <param name="robot_radius" value="{radius}"/>
  </node>"""
PERCEPTION = """<node pkg="unity_slam_example" type="lidar_obstacles" name="lidar_obstacles"/>
  <node pkg="unity_slam_example" type="obstacle_fusion" name="obstacle_fusion"/>"""
# --slam: slam_toolbox maps /scan_static and publishes map -> odom, as in the launch file.
SLAM = """<node pkg="slam_toolbox" type="async_slam_toolbox_node" name="slam_toolbox">
    <rosparam command="load" file="{config}/slam_toolbox.yaml"/>
    <param name="scan_topic" value="/scan_static"/>
  </node>"""
# Counted in each trial's node log (see the trial's 'logs' directory).
LOG_COUNTS = {
    'empty_plan': ('Received an empty transformed plan',),
    'no_path': ('DWA planner failed to produce path',),
    'recoveries': ('Clearing both costmaps',),
    'tf_failures': (
        'Could not transform',
        'TransformException',
        'ExtrapolationException',
        'LookupException',
        'ConnectivityException',
        'Could not get robot pose',
        'Failed to transform',
    ),
}


def box_range(x, y, angle, box):
    """Distance along a ray from (x, y) to an axis-aligned box, or None."""
    cx, cy, hx, hy = box[:4]
    near, far = 0.0, float('inf')
    for origin, d, lo, hi in ((x, math.cos(angle), cx - hx, cx + hx),
                              (y, math.sin(angle), cy - hy, cy + hy)):
        if abs(d) < 1e-12:
            if not lo <= origin <= hi:
                return None
            continue
        t1, t2 = (lo - origin) / d, (hi - origin) / d
        near, far = max(near, min(t1, t2)), min(far, max(t1, t2))
    return near if 0.0 < near <= far else None


def box_clearance(x, y, box):
    """Distance from a point to the box's surface (0 inside)."""
    cx, cy, hx, hy = box[:4]
    return math.hypot(max(abs(x - cx) - hx, 0.0), max(abs(y - cy) - hy, 0.0))


def body_outline(x, y, yaw, spacing=0.02):
    """Points along the robot's collider outlines at pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    points = []
    for x0, y0, x1, y1 in BODY:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        for (ax, ay), (bx, by) in zip(corners, corners[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / spacing))
            for k in range(n):
                px, py = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
                points.append((x + c * px - s * py, y + s * px + c * py))
    return points


def body_clearance(x, y, yaw, boxes):
    """Closest distance between the robot's colliders and any box (0: touching or inside)."""
    if not boxes:
        return 99.0
    return min(box_clearance(px, py, b) for px, py in body_outline(x, y, yaw) for b in boxes)


def box_points(box, spacing=0.1):
    """Points along the perimeter of an axis-aligned box (cx, cy, hx, hy)."""
    cx, cy, hx, hy = box[:4]
    corners = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
    points = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing)))
        points += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    return points


def traffic_blocking(x, y, yaw, outlines, distance=1.5, cone_deg=45.0, radius=RADIUS):
    """True when a mover's outline is within `distance` of the robot and `cone_deg` of its nose.

    A stop then counts as a traffic wait, not a stall. The robot's body is its `radius` circle.
    """
    cone = math.radians(cone_deg)
    for outline in outlines:
        for px, py in outline:
            dx, dy = px - x, py - y
            off = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
            if math.hypot(dx, dy) - radius <= distance and abs(off) <= cone:
                return True
    return False


def stall_report(trace, goal, tolerance=GOAL_TOLERANCE, speed=STALL_SPEED):
    """Stalls and traffic waits in a trace of (t, x, y, v, waiting) samples.

    Not counted: the first turn (before the robot first drives) and the final turn (from the
    first sample within `tolerance` of the goal). A waiting sample belongs to a traffic wait and
    ends a stall. A run lasts from its first sample to the next sample after it.
    """
    start = next((i for i, s in enumerate(trace) if abs(s[3]) >= speed), len(trace))
    end = next((i for i, s in enumerate(trace)
                if math.hypot(s[1] - goal[0], s[2] - goal[1]) <= tolerance), len(trace))
    stalls, waits = [], []
    run, kind = None, None
    for i in range(start, max(start, end)):
        t, _, _, v, waiting = trace[i]
        now = 'wait' if waiting and abs(v) < speed else 'stall' if abs(v) < speed else None
        if now != kind and run is not None:
            (stalls if kind == 'stall' else waits).append(t - run)
            run = None
        if now is not None and run is None:
            run = t
        kind = now
    if run is not None:
        last = trace[end][0] if end < len(trace) else trace[-1][0]
        (stalls if kind == 'stall' else waits).append(last - run)
    return {
        'longest_stall': round(max(stalls, default=0.0), 2),
        'stalls_over_3s': sum(s > 3.0 for s in stalls),
        'wait_longest': round(max(waits, default=0.0), 2),
        'wait_total': round(sum(waits), 2),
        'waits': len(waits),
    }


def boxes_at(scene, elapsed):
    """Static boxes plus movers at `elapsed` seconds after the goal was sent."""
    return list(scene.get('boxes', [])) + movers_at(scene, elapsed)


def movers_at(scene, elapsed):
    """The scene's back-and-forth movers at `elapsed` seconds after the goal was sent."""
    out = []
    for cx, cy, hx, hy, vx, vy, start, travel in scene.get('movers', []):
        speed = math.hypot(vx, vy)
        d = max(0.0, elapsed - start) * speed % (2 * travel)
        d = d if d <= travel else 2 * travel - d
        out.append((cx + vx / speed * d, cy + vy / speed * d, hx, hy))
    return out


def log_counts(path):
    """How often each LOG_COUNTS message appears in a trial's node log."""
    with open(path, errors='replace') as f:
        text = f.read()
    return {key: sum(text.count(m) for m in messages) for key, messages in LOG_COUNTS.items()}


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _git_short_commit():
    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
    res = subprocess.run(['git', '-C', repo_dir, 'rev-parse', '--short', 'HEAD'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else ''


def classify_stalls(trace, cmd_trace, goal, tolerance=GOAL_TOLERANCE, speed=STALL_SPEED):
    """Classify each non-traffic stall interval by command-stage cause.

    `trace` has (t, x, y, v, waiting, ...) and `cmd_trace` has aligned dicts with keys:
    dwa_vx, dwa_wz, nav_vx, nav_wz, grd_vx, grd_wz, ambiguous.
    """
    start = next((i for i, s in enumerate(trace) if abs(s[3]) >= speed), len(trace))
    end = next((i for i, s in enumerate(trace)
                if math.hypot(s[1] - goal[0], s[2] - goal[1]) <= tolerance), len(trace))
    intervals = []
    run_idx, kind = None, None
    for i in range(start, max(start, end)):
        t, _, _, v, waiting = trace[i][:5]
        now = 'wait' if waiting and abs(v) < speed else 'stall' if abs(v) < speed else None
        if now != kind and run_idx is not None:
            if kind == 'stall':
                intervals.append((run_idx, i, trace[run_idx][0], t))
            run_idx = None
        if now is not None and run_idx is None:
            run_idx = i
        kind = now
    if run_idx is not None and kind == 'stall':
        last_t = trace[end][0] if end < len(trace) else trace[-1][0]
        intervals.append((run_idx, max(start, end), trace[run_idx][0], last_t))

    causes_all = {}
    causes_over_3s = {}
    classified = []
    dwa_zero_samples = 0
    total_stall_samples = 0

    for i0, i1, t0, t1 in intervals:
        dur = round(t1 - t0, 2)
        window = cmd_trace[i0:i1] if cmd_trace and i1 <= len(cmd_trace) else []
        unamb = [c for c in window if not c.get('ambiguous', False)]
        pool = unamb if unamb else window
        n = len(pool)
        n_dwa_zero = sum(1 for c in pool if abs(c['dwa_vx']) < 0.02 and abs(c['dwa_wz']) < 0.02)
        n_dwa_turn = sum(1 for c in pool if abs(c['dwa_vx']) < 0.02 and abs(c['dwa_wz']) >= 0.02)
        n_rev = sum(1 for c in pool if c['dwa_vx'] < -1e-4 and abs(c['nav_vx'] - c['dwa_vx']) > 1e-3)
        n_grd = sum(1 for c in pool if abs(c['grd_vx'] - c['nav_vx']) > 1e-3 or abs(c['grd_wz'] - c['nav_wz']) > 1e-3)

        dwa_zero_samples += n_dwa_zero
        total_stall_samples += n

        if n == 0:
            cause = 'unknown'
        elif n_dwa_zero >= 0.7 * n:
            cause = 'dwa_zero'
        elif (n_dwa_zero + n_dwa_turn) >= 0.7 * n:
            cause = 'dwa_turn_in_place' if n_dwa_turn > n_dwa_zero else 'dwa_no_forward'
        elif n_grd >= 0.5 * n:
            cause = 'guard_intervention'
        elif n_rev >= 0.5 * n:
            cause = 'reverse_limit'
        else:
            cause = 'mixed'

        causes_all[cause] = causes_all.get(cause, 0) + 1
        if dur > 3.0:
            causes_over_3s[cause] = causes_over_3s.get(cause, 0) + 1
        classified.append({
            'start_s': round(t0, 2),
            'end_s': round(t1, 2),
            'duration_s': dur,
            'cause': cause,
            'samples': len(window),
            'dwa_zero_samples': n_dwa_zero,
            'dwa_turn_samples': n_dwa_turn,
            'reverse_limit_samples': n_rev,
            'guard_samples': n_grd,
        })

    return {
        'total_stalls': len(classified),
        'stalls_over_3s': sum(1 for iv in classified if iv['duration_s'] > 3.0),
        'causes_all': causes_all,
        'causes_over_3s': causes_over_3s,
        'dwa_zero_fraction_during_stalls': (round(dwa_zero_samples / total_stall_samples, 3)
                                            if total_stall_samples else None),
        'intervals': classified,
    }


def run_trial(name, port, rate, perception, limit, seed=0, slam=False, scan_seed=0, record_dir='',
              scan_map=False, guard=True):
    """One trial on its own ROS master; returns a result dict."""
    os.environ['ROS_MASTER_URI'] = 'http://localhost:%d' % port
    import rospkg
    import rospy
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from move_base_msgs.msg import MoveBaseActionResult
    from nav_msgs.msg import OccupancyGrid
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from geometry_msgs.msg import Twist

    scene = SCENES[name]
    limit = scene.get('limit', limit)
    traffic = Traffic(seed, **scene['traffic']) if 'traffic' in scene else None
    scan_rng = random.Random(scan_seed)
    work = tempfile.mkdtemp(prefix='scenario-%s-' % name)
    log = open(os.path.join(work, 'nodes.log'), 'w')
    config = os.path.join(rospkg.RosPack().get_path('unity_slam_example'), 'config')
    launch = os.path.join(work, 'trial.launch')
    with open(launch, 'w') as f:
        f.write(LAUNCH.format(config=config, radius=RADIUS,
                              reverse_remap='' if guard else '<remap from="cmd_vel_nav" to="cmd_vel"/>',
                              guard=GUARD_NODE.format(radius=RADIUS) if guard else '',
                              perception=PERCEPTION if perception else '',
                              slam=SLAM.format(config=config) if slam else ''))
    roslaunch = subprocess.Popen(['roslaunch', '-p', str(port), launch], stdout=log, stderr=log,
                                 start_new_session=True)
    stop = threading.Event()
    recorder = None
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                rospy.get_master().getSystemState()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError('No ROS master on port %d' % port)
                time.sleep(0.3)
        rospy.set_param('/use_sim_time', True)
        rospy.init_node('scenario', disable_signals=True)
        m0, base = time.monotonic(), 1000.0

        def sim_now():
            return base + rate * (time.monotonic() - m0)

        clock = rospy.Publisher('/clock', Clock, queue_size=10)

        def clock_loop():
            while not stop.is_set():
                clock.publish(Clock(clock=rospy.Time.from_sec(sim_now())))
                time.sleep(0.002)
        threading.Thread(target=clock_loop, daemon=True).start()

        state = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'v': 0.0, 'w': 0.0, 'cmd': (0.0, 0.0),
                 't0': None, 'movers': traffic.boxes() if traffic else [],
                 'mover_vels': [(0.0, 0.0) for _ in (traffic.boxes() if traffic else [])]}
        cmd_lock = threading.Lock()
        cmd_latest = {
            'dwa': None,   # (vx, wz, sim_t, mono_t)
            'nav': None,
            'grd': None,
        }

        def _on_cmd_stage(stage, msg):
            now_s, now_m = sim_now(), time.monotonic()
            with cmd_lock:
                cmd_latest[stage] = (float(msg.linear.x), float(msg.angular.z), now_s, now_m)
                if stage == 'grd':
                    state['cmd'] = (float(msg.linear.x), float(msg.angular.z))
                    if not guard:
                        cmd_latest['nav'] = cmd_latest['grd']

        def movers_now(elapsed):
            return state['movers'] if traffic else movers_at(scene, elapsed)

        def mover_velocities_now(elapsed):
            if traffic:
                return state['mover_vels']
            vels = []
            for cx, cy, hx, hy, vx, vy, start, travel in scene.get('movers', []):
                speed = math.hypot(vx, vy)
                if elapsed < start or speed <= 0.0:
                    vels.append((0.0, 0.0))
                else:
                    phase = ((elapsed - start) * speed) % (2 * travel)
                    sign = 1.0 if phase <= travel else -1.0
                    vels.append((sign * vx, sign * vy))
            return vels

        results = []
        rospy.Subscriber('/cmd_vel_dwa', Twist, lambda m: _on_cmd_stage('dwa', m))
        rospy.Subscriber('/cmd_vel_nav', Twist, lambda m: _on_cmd_stage('nav', m))
        rospy.Subscriber('/cmd_vel', Twist, lambda m: _on_cmd_stage('grd', m))
        rospy.Subscriber('/move_base/result', MoveBaseActionResult,
                         lambda m: results.append((sim_now(), m.status)))

        if record_dir:
            from unity_slam_example.experience_recorder import RosExperienceRecorder
            split_name = 'historical'
            if 'traffic' in scene:
                if 100 <= seed <= 799:
                    split_name = 'train'
                elif 800 <= seed <= 899:
                    split_name = 'validation'
                elif 900 <= seed <= 929:
                    split_name = 'test'
            ep_meta = {
                'episode_id': '%s_s%d_scan%d' % (name, seed, scan_seed),
                'parent_scenario_id': '%s_%s_seed_%d' % (split_name, name, seed),
                'split': split_name,
                'scene': name,
                'seed': int(seed),
                'scan_noise_seed': int(scan_seed),
                'map': {'mode': 'slam' if slam else ('scan_built' if scan_map else 'known_empty_grid'),
                        'resolution': 0.05},
                'source_simulator': 'scenarios_py',
                'software_revision': _git_short_commit(),
                'model_hashes': {'ppo_policy': '', 'world_model': ''},
                'decision_period_s': 0.1,
            }
            recorder = RosExperienceRecorder(record_dir, ep_meta)

        tf, static = TransformBroadcaster(), StaticTransformBroadcaster()
        scan_pub = rospy.Publisher('/scan', LaserScan, queue_size=5)
        map_pub = rospy.Publisher('/map', OccupancyGrid, queue_size=1, latch=True)
        goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1,
                                   latch=True)

        statics = []
        frames = [('map', 'odom', 0.0)] if not slam else []     # with --slam, slam_toolbox's
        for parent, child, z in frames + [('base_footprint', 'base_link', 0.0),
                                          ('base_link', 'base_scan', 0.2)]:
            t = TransformStamped()
            t.header.stamp = rospy.Time.from_sec(base)
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.z = z
            t.transform.rotation.w = 1.0
            statics.append(t)
        static.sendTransform(statics)
        grid = OccupancyGrid()                  # a known, empty floor (slam_toolbox's job)
        grid.header.frame_id = 'map'
        grid.info.resolution, grid.info.width, grid.info.height = 0.05, 600, 400
        grid.info.origin.position.x = grid.info.origin.position.y = -10.0
        grid.info.origin.orientation.w = 1.0
        grid.data = [0] * (600 * 400)
        scan_occ_map = None
        if scan_map and not slam:
            learning_dir = os.path.abspath(
                os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', '..', 'learning'))
            if os.path.isdir(learning_dir) and learning_dir not in sys.path:
                sys.path.insert(0, learning_dir)
            from uc2_learning.env.maps import OccupancyMap
            scan_occ_map = OccupancyMap(-10.0, -10.0, 600, 400, resolution=0.05, initial_value=-1)
            grid.header.stamp = rospy.Time.from_sec(base)
            grid.data = scan_occ_map.grid.ravel().tolist()
            map_pub.publish(grid)
        elif not slam:
            map_pub.publish(grid)

        def world_loop():
            """Robot motion and TF at 50 Hz, a 360-ray scan at 10 Hz, in simulation time."""
            last = next_scan = sim_now()
            last_traffic = [last]           # traffic steps at the scan rate (10 Hz)
            scan_count = 0
            while not stop.is_set():
                time.sleep(0.01 / max(rate, 0.1))
                now = sim_now()
                dt = now - last
                if dt < 0.02:
                    continue
                last = now
                a = min(1.0, dt / LAG)
                state['v'] += a * (state['cmd'][0] - state['v'])
                state['w'] += a * (state['cmd'][1] - state['w'])
                state['x'] += state['v'] * math.cos(state['yaw']) * dt
                state['y'] += state['v'] * math.sin(state['yaw']) * dt
                state['yaw'] += state['w'] * dt
                stamp = rospy.Time.from_sec(now)
                t = TransformStamped()
                t.header.stamp, t.header.frame_id, t.child_frame_id = \
                    stamp, 'odom', 'base_footprint'
                t.transform.translation.x, t.transform.translation.y = state['x'], state['y']
                t.transform.rotation.z = math.sin(state['yaw'] / 2)
                t.transform.rotation.w = math.cos(state['yaw'] / 2)
                tf.sendTransform(t)
                if now < next_scan:
                    continue
                next_scan = now + 0.1
                if traffic and state['t0'] is not None:
                    prev_boxes = state['movers']
                    dt_tr = now - last_traffic[0]
                    traffic.step(dt_tr, (state['x'], state['y']), RADIUS)
                    new_boxes = traffic.boxes()
                    state['mover_vels'] = [
                        ((nb[0] - pb[0]) / dt_tr, (nb[1] - pb[1]) / dt_tr) if dt_tr > 1e-6 else (0.0, 0.0)
                        for pb, nb in zip(prev_boxes, new_boxes)
                    ]
                    state['movers'] = new_boxes
                last_traffic[0] = now
                elapsed = 0.0 if state['t0'] is None else now - state['t0']
                boxes = list(scene.get('boxes', [])) + movers_now(elapsed)
                ranges = []
                for i in range(360):
                    angle = state['yaw'] + math.radians(i)
                    hits = [d for d in (box_range(state['x'], state['y'], angle, b)
                                        for b in boxes) if d is not None]
                    ranges.append(min(hits) + scan_rng.gauss(0.0, NOISE) if hits else float('inf'))
                scan = LaserScan(ranges=ranges)
                scan.header.stamp, scan.header.frame_id = stamp, 'base_scan'
                scan.angle_min, scan.angle_max = 0.0, math.radians(359)
                scan.angle_increment = math.radians(1)
                scan.range_min, scan.range_max, scan.scan_time = 0.12, 100.0, 0.1
                scan_pub.publish(scan)
                if scan_occ_map is not None:
                    scan_count += 1
                    if scan_count == 1 or scan_count % 5 == 0:
                        scan_occ_map.update_from_scan(
                            state['x'], state['y'], state['yaw'], ranges, max_ray_range=12.0)
                        grid.header.stamp = stamp
                        grid.data = scan_occ_map.grid.ravel().tolist()
                        map_pub.publish(grid)
        threading.Thread(target=world_loop, daemon=True).start()

        time.sleep(6.0 / rate)          # costmaps, perception and the predicted grid settle
        goal = PoseStamped()
        goal.header.frame_id, goal.header.stamp = 'map', rospy.Time.from_sec(sim_now())
        goal.pose.position.x, goal.pose.position.y = scene['goal']
        goal.pose.orientation.w = 1.0
        state['t0'] = sim_now()
        goal_pub.publish(goal)

        trace, cmd_trace, status = [], [], None
        example_events = {}
        cmd_counts = {
            'dwa_stop_steps': 0,
            'dwa_no_forward_steps': 0,
            'reverse_limit_steps': 0,
            'guard_intervention_steps': 0,
            'ambiguous_cmd_steps': 0,
            'total_steps': 0,
        }
        last_rec_sim_t = None

        next_decision = state['t0']
        while sim_now() - state['t0'] < limit:
            # Include recorder work in each period instead of adding it to every sleep.
            next_decision = max(next_decision + 0.1, sim_now())
            time.sleep(max(0.0, next_decision - sim_now()) / rate)
            now_s = sim_now()
            elapsed = now_s - state['t0']
            x, y, yaw, movers = state['x'], state['y'], state['yaw'], movers_now(elapsed)
            m_vels = mover_velocities_now(elapsed)
            statics = list(scene.get('boxes', []))
            mover_clear = body_clearance(x, y, yaw, movers)
            clear = min(body_clearance(x, y, yaw, statics), mover_clear)
            waiting = traffic_blocking(x, y, yaw, [box_points(b) for b in movers])
            trace.append((elapsed, x, y, state['v'], waiting, yaw, clear, mover_clear))

            with cmd_lock:
                dwa_c, nav_c, grd_c = cmd_latest['dwa'], cmd_latest['nav'], cmd_latest['grd']
            ambiguous = (
                dwa_c is None or nav_c is None or grd_c is None
                or (now_s - dwa_c[2]) > 0.25 or (now_s - nav_c[2]) > 0.25 or (now_s - grd_c[2]) > 0.25
                or dwa_c[3] > nav_c[3] + 1e-6 or nav_c[3] > grd_c[3] + 1e-6
                or (grd_c[3] - dwa_c[3]) > 0.05
            )
            dwa_vx, dwa_wz = (dwa_c[0], dwa_c[1]) if dwa_c else (0.0, 0.0)
            nav_vx, nav_wz = (nav_c[0], nav_c[1]) if nav_c else (0.0, 0.0)
            grd_vx, grd_wz = (grd_c[0], grd_c[1]) if grd_c else (0.0, 0.0)
            dwa_stopped = (dwa_c is not None) and abs(dwa_vx) < 0.02 and abs(dwa_wz) < 0.02
            dwa_no_fwd = (dwa_c is not None) and abs(dwa_vx) < 0.02
            rev_active = (not ambiguous) and dwa_vx < -1e-4 and abs(nav_vx - dwa_vx) > 1e-3
            grd_intervened = (not ambiguous) and (abs(grd_vx - nav_vx) > 1e-3 or abs(grd_wz - nav_wz) > 1e-3)

            cmd_counts['total_steps'] += 1
            if ambiguous:
                cmd_counts['ambiguous_cmd_steps'] += 1
            if dwa_stopped:
                cmd_counts['dwa_stop_steps'] += 1
            if dwa_no_fwd:
                cmd_counts['dwa_no_forward_steps'] += 1
            if rev_active:
                cmd_counts['reverse_limit_steps'] += 1
            if grd_intervened:
                cmd_counts['guard_intervention_steps'] += 1

            cmd_trace.append({
                'elapsed_s': elapsed,
                'dwa_vx': dwa_vx, 'dwa_wz': dwa_wz,
                'nav_vx': nav_vx, 'nav_wz': nav_wz,
                'grd_vx': grd_vx, 'grd_wz': grd_wz,
                'ambiguous': ambiguous,
            })

            def _event_snap():
                return {
                    'scene': name,
                    'seed': seed,
                    'scan_noise_seed': scan_seed,
                    'sim_elapsed_s': round(elapsed, 2),
                    'pose': {'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3)},
                    'measured_v': round(state['v'], 3),
                    'clearance_m': round(clear, 3),
                    'mover_clearance_m': round(mover_clear, 3),
                    'waiting': bool(waiting),
                    'dwa_cmd': {'vx': round(dwa_vx, 3), 'wz': round(dwa_wz, 3)},
                    'nav_cmd': {'vx': round(nav_vx, 3), 'wz': round(nav_wz, 3)},
                    'guarded_cmd': {'vx': round(grd_vx, 3), 'wz': round(grd_wz, 3)},
                }

            if 'traffic_wait' not in example_events and waiting and abs(state['v']) < STALL_SPEED:
                example_events['traffic_wait'] = _event_snap()
            if 'dwa_stop' not in example_events and (not ambiguous) and dwa_stopped:
                example_events['dwa_stop'] = _event_snap()
            if 'guard_intervention' not in example_events and grd_intervened:
                example_events['guard_intervention'] = _event_snap()

            if recorder is not None and (last_rec_sim_t is None or now_s > last_rec_sim_t):
                last_rec_sim_t = now_s
                actors = []
                for idx, mbox in enumerate(movers):
                    vx_m, vy_m = m_vels[idx] if idx < len(m_vels) else (0.0, 0.0)
                    actors.append({
                        'actor_id': 'mover_%d' % idx,
                        'x': float(mbox[0]),
                        'y': float(mbox[1]),
                        'hx': float(mbox[2]),
                        'hy': float(mbox[3]),
                        'vx': float(vx_m),
                        'vy': float(vy_m),
                    })
                contacts = []
                if clear <= 0.0:
                    contacts.append({'sim_time': float(now_s), 'mover_contact': mover_clear <= 0.0})
                sim_label = {
                    'sim_robot_pose': {
                        'x': float(x), 'y': float(y), 'yaw': float(yaw),
                        'vx': float(state['v']), 'wz': float(state['w']),
                    },
                    'actors': actors,
                    'contact_events': contacts,
                }
                recorder.record_step(
                    now_s,
                    sim_label=sim_label,
                    outcome_overrides={
                        'clearance_m': float(clear),
                        'mover_clearance_m': float(mover_clear),
                        'contact': bool(clear <= 0.0),
                        'traffic_wait': bool(waiting and abs(state['v']) < STALL_SPEED),
                        'stall': bool((not waiting) and abs(state['v']) < STALL_SPEED),
                    },
                )

            done = [s for t, s in results if t >= state['t0']]
            if done:
                status = done[-1]
                break

        ok = status is not None and status.status == 3
        timed_out = status is None
        if recorder is not None:
            term = 'goal_reached' if ok else ('timeout' if timed_out else 'move_base_status_%d' % status.status)
            recorder.finalize(goal_result='succeeded' if ok else ('timeout' if timed_out else 'failed'),
                              terminal_reason=term)

        dur_s = trace[-1][0] if trace else 0.0
        stall_causes = classify_stalls(trace, cmd_trace, scene['goal'])
        if 'stall_over_3s' not in example_events:
            long_ivs = [iv for iv in stall_causes['intervals'] if iv['duration_s'] > 3.0]
            if long_ivs:
                example_events['stall_over_3s'] = long_ivs[0]

        guard_per_min = (cmd_counts['guard_intervention_steps'] / (dur_s / 60.0)) if dur_s > 0.0 else 0.0
        return {
            'scene': name,
            'seed': seed,
            'scan_noise_seed': scan_seed,
            'ok': ok,
            'crashed': False,
            'timed_out': timed_out,
            'time': dur_s,
            'stopped': sum(0.1 for t in trace if abs(t[3]) < 0.02),
            'rotation': math.degrees(sum(abs(b[5] - a[5]) for a, b in zip(trace, trace[1:]))),
            'clearance': min(t[6] for t in trace) if trace else float('nan'),
            'mover_clearance': min(t[7] for t in trace) if trace else float('nan'),
            **stall_report([t[:5] for t in trace], scene['goal']),
            **log_counts(os.path.join(work, 'nodes.log')),
            'goal_error': math.hypot(state['x'] - scene['goal'][0],
                                     state['y'] - scene['goal'][1]),
            'status': status.text if status is not None else 'no result in %.0f s' % limit,
            'logs': work,
            'episode_dir': os.path.abspath(record_dir) if record_dir else '',
            'config': {
                'rate': rate,
                'limit': limit,
                'perception': perception,
                'slam': slam,
                'guard': guard,
                'robot_radius': RADIUS,
                'map_mode': 'slam' if slam else ('scan_built' if scan_map else 'known_empty_grid'),
                'git_commit': _git_short_commit(),
            },
            **cmd_counts,
            'guard_interventions_per_min': round(guard_per_min, 2),
            'stall_causes': stall_causes,
            'example_events': example_events,
        }
    finally:
        stop.set()
        if recorder is not None:
            try:
                recorder.finalize(goal_result='aborted', terminal_reason='shutdown')
            except Exception:
                pass
        rospy.signal_shutdown('done')
        if roslaunch.poll() is None:
            os.killpg(roslaunch.pid, signal.SIGINT)
        try:
            roslaunch.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(roslaunch.pid, signal.SIGKILL)
            roslaunch.wait()
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('scenes', nargs='*', default=list(SCENES), help='default: all')
    parser.add_argument('--runs', type=int, default=1, help='trials per scene')
    parser.add_argument('--parallel', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--rate', type=float, default=0.3,
                        help='simulation seconds per wall second (lower for busy machines)')
    parser.add_argument('--limit', type=float, default=100.0, help='simulation seconds per trial')
    parser.add_argument('--no-perception', action='store_true',
                        help='scan-only avoidance (the launch file\'s perception:=false)')
    parser.add_argument('--no-guard', action='store_true',
                        help='bypass cmd_vel_guard (zero-guard dependence test)')
    parser.add_argument('--seed', type=int, default=0,
                        help='traffic seed of the first run; run k uses seed + k')
    parser.add_argument('--scan-seed', type=int, default=0,
                        help='scan noise seed of the first run; run k uses scan-seed + k')
    parser.add_argument('--slam', action='store_true',
                        help='map with slam_toolbox (on /scan_static) instead of a known map')
    parser.add_argument('--scan-map', action='store_true',
                        help='build and publish /map incrementally from /scan instead of empty grid')
    parser.add_argument('--jsonl', default='',
                        help='append one JSON record per trial to this JSONL path')
    parser.add_argument('--record-dir', default='',
                        help='record complete Step 3 episodes under this directory')
    parser.add_argument('--trial', help=argparse.SUPPRESS)
    parser.add_argument('--port', type=int, default=11320, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trial:
        result = run_trial(args.trial, args.port, args.rate, not args.no_perception, args.limit,
                           args.seed, args.slam, args.scan_seed, args.record_dir, args.scan_map,
                           guard=not args.no_guard)
        print('RESULT ' + json.dumps(_sanitize_json(result), allow_nan=False), flush=True)
        return
    unknown = [s for s in args.scenes if s not in SCENES]
    if unknown:
        parser.error('unknown scene(s) %s; choose from %s' % (unknown, ', '.join(SCENES)))
    if args.slam and args.no_perception:
        parser.error('--slam maps /scan_static, which needs perception')
    if args.slam and args.scan_map:
        parser.error('--slam and --scan-map are mutually exclusive')

    jsonl_handle = None
    if args.jsonl:
        jsonl_dir = os.path.dirname(os.path.abspath(args.jsonl))
        if jsonl_dir:
            os.makedirs(jsonl_dir, exist_ok=True)
        jsonl_handle = open(args.jsonl, 'a', encoding='utf-8')

    try:
        queue = [(s, k) for k in range(args.runs) for s in args.scenes]
        total_jobs = len(queue)
        running, results, port = [], {}, args.port
        run_order = 0
        while queue or running:
            while queue and len(running) < args.parallel:
                scene, run = queue.pop(0)
                t_seed = args.seed + run
                s_seed = args.scan_seed + run
                command = [sys.executable, os.path.abspath(__file__), '--trial', scene,
                           '--port', str(port), '--rate', str(args.rate), '--limit', str(args.limit),
                           '--seed', str(t_seed), '--scan-seed', str(s_seed)]
                if args.no_perception:
                    command.append('--no-perception')
                if args.no_guard:
                    command.append('--no-guard')
                if args.slam:
                    command.append('--slam')
                if args.scan_map:
                    command.append('--scan-map')
                if args.record_dir:
                    ep_dir = (args.record_dir if total_jobs == 1
                              else os.path.join(args.record_dir, '%s_run%d_seed%d' % (scene, run, t_seed)))
                    command.extend(['--record-dir', ep_dir])
                started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                started_mono = time.monotonic()
                running.append((scene, run, t_seed, s_seed, started_utc, started_mono,
                                subprocess.Popen(command, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, text=True)))
                port += 1
            time.sleep(0.5)
            for item in list(running):
                scene, run, t_seed, s_seed, started_utc, started_mono, process = item
                if process.poll() is None:
                    continue
                running.remove(item)
                run_order += 1
                ended_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                wall_s = round(time.monotonic() - started_mono, 2)
                lines = [l for l in process.stdout.read().splitlines() if l.startswith('RESULT ')]
                result = json.loads(lines[-1][7:]) if lines else {
                    'scene': scene, 'seed': t_seed, 'scan_noise_seed': s_seed,
                    'ok': False, 'crashed': True, 'timed_out': False,
                    'time': 0.0, 'stopped': 0.0, 'rotation': 0.0,
                    'clearance': None, 'goal_error': None, 'status': 'trial crashed',
                    'logs': '', 'mover_clearance': None, 'longest_stall': None,
                    'stalls_over_3s': 0, 'wait_longest': None, 'wait_total': None,
                    'waits': 0, **{key: 0 for key in LOG_COUNTS},
                    'config': {'rate': args.rate, 'limit': args.limit,
                               'perception': not args.no_perception, 'slam': args.slam,
                               'robot_radius': RADIUS,
                               'map_mode': 'slam' if args.slam else ('scan_built' if args.scan_map else 'known_empty_grid'),
                               'git_commit': _git_short_commit()},
                }
                result['run_order'] = run_order
                result['run_index'] = run
                result['started_utc'] = started_utc
                result['ended_utc'] = ended_utc
                result['wall_seconds'] = wall_s
                results.setdefault(scene, []).append(result)
                if jsonl_handle is not None:
                    jsonl_handle.write(json.dumps(_sanitize_json(result), allow_nan=False) + '\n')
                    jsonl_handle.flush()

                def _num(val, fmt, fallback='  nan'):
                    return fallback if val is None or (isinstance(val, float) and not math.isfinite(val)) else (fmt % val)

                print('%-13s %s  %5.1f s  stopped %4.1f s  longest stall %s s  wait %s s  '
                      'rotation %4.0f deg  clearance %s m  movers %s m  off goal %s m  '
                      'empty plan %d  no path %d  recoveries %d  %s'
                      % (scene, 'ok  ' if result['ok'] else 'FAIL', result['time'], result['stopped'],
                         _num(result['longest_stall'], '%4.1f', ' nan'),
                         _num(result['wait_longest'], '%4.1f', ' nan'),
                         result['rotation'],
                         _num(result['clearance'], '%5.2f', '  nan'),
                         _num(result['mover_clearance'], '%5.2f', '  nan'),
                         _num(result['goal_error'], '%4.2f', ' nan'),
                         result['empty_plan'], result['no_path'], result['recoveries'],
                         result['status']), flush=True)

        print('\n%-13s %7s %8s %8s %10s %8s %8s %10s %10s %8s %9s' % (
            'scene', 'reached', 'mean s', 'max s', 'stopped s', 'stall s', 'wait s', 'rotation',
            'clearance', 'movers', 'off goal'))
        for scene in args.scenes:
            rs = results.get(scene, [])
            if not rs:
                continue
            valid_clear = [r['clearance'] for r in rs if r.get('clearance') is not None]
            valid_mclear = [r['mover_clearance'] for r in rs if r.get('mover_clearance') is not None]
            valid_stall = [r['longest_stall'] for r in rs if r.get('longest_stall') is not None]
            valid_wait = [r['wait_longest'] for r in rs if r.get('wait_longest') is not None]
            valid_err = [r['goal_error'] for r in rs if r.get('goal_error') is not None]
            mean_t = sum(r['time'] for r in rs) / len(rs)
            print('%-13s %4d/%-2d %8.1f %8.0f %10.0f %8.1f %8.1f %9.0f° %9.2f %8.2f %9.2f' % (
                scene, sum(r['ok'] for r in rs), len(rs),
                mean_t, max(r['time'] for r in rs), max(r['stopped'] for r in rs),
                max(valid_stall) if valid_stall else float('nan'),
                max(valid_wait) if valid_wait else float('nan'),
                max(r['rotation'] for r in rs),
                min(valid_clear) if valid_clear else float('nan'),
                min(valid_mclear) if valid_mclear else float('nan'),
                max(valid_err) if valid_err else float('nan')))
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()


if __name__ == '__main__':
    main()
