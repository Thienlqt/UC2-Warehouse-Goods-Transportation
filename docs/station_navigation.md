# Named stations and navigation evaluation (Tài)

`station_nav` records the robot's actual stopping poses, sends named destinations to the
`/move_base` action server, and writes a CSV for navigation success rate and travel time.
It uses the existing planner, costmaps and velocity guard. It does not implement the delivery
queue, loading/unloading, or AMCL.

## 1. Build and start

From the repository in your ROS terminal:

```bash
bash scripts/run_ros.sh
```

Open `SimpleWarehouseScene` in Unity and press Play. Wait for the map and laser scan in RViz.
Open a **second ROS terminal** and source the workspace:

```bash
source ~/uc2_ws/devel/setup.bash
rosrun unity_slam_example station_nav list
```

The four stations initially say `NOT RECORDED`. No warehouse coordinates are invented.
The station file defaults to `~/.ros/uc2/stations.yaml` on the ROS machine; an empty template is
in `catkin_ws/src/unity_slam_example/config/stations.yaml`.

## 2. Record the four stopping spots once per ROS session

Agree on the stopping spots with Đức Trí. While the robot is **stopped at Storage**, run:

```bash
rosrun unity_slam_example station_nav record storage
```

Using RViz's **2D Nav Goal**, navigate to the stopping spot in front of Station A. Click and
drag to choose its final heading. Wait for navigation to finish and for the robot to stop,
then record it:

```bash
rosrun unity_slam_example station_nav record station_a
```

Repeat at B and C, recording **at each physical location**, not all from the same position:

```bash
rosrun unity_slam_example station_nav record station_b
rosrun unity_slam_example station_nav record station_c
rosrun unity_slam_example station_nav list
```

Each recording saves `x`, `y` in metres and `yaw` in radians from the fresh ROS
`map -> base_link` transform. It includes the robot's current heading. Choose a free stopping
spot with room to turn. Repeating `record NAME` updates that station.

The current project uses live SLAM. **After restarting ROS, old station poses are rejected**
because the map origin may change. Start new recordings with:

```bash
rosrun unity_slam_example station_nav record storage --new-session
```

This clears **all** previous station poses, then records Storage at the robot's current pose.
Re-record A, B and C. If Unity Play is restarted, restart ROS as described in the setup guide.
If SLAM/map alignment changes materially within a session, re-record the affected poses too.

## 3. Navigate by name

Send a single destination from the robot's current position:

```bash
rosrun unity_slam_example station_nav go station_a
```

Or visit destinations sequentially:

```bash
rosrun unity_slam_example station_nav go storage station_a station_b station_c storage
```

Each next goal is sent only after `move_base` reports success. Unknown/unrecorded stations
reject the whole route before motion. An abort, preemption, timeout or interruption stops the
sequence. Do not send RViz goals or drive manually during a trial; that can preempt the goal.

The timeout is **180 wall-clock seconds per goal**, including time spent paused in Unity.
For longer routes:

```bash
rosrun unity_slam_example station_nav go station_a storage --timeout 300
```

Ctrl+C requests cancellation of this tool's active goal and logs an interruption. A timeout
also requests cancellation; an unresponsive/paused ROS server may delay processing it. The
tool never sends the next station after such a failure. Exit code is 0 for a complete route,
1 for a failed route/setup error (130 for interruption outside an active goal).

## 4. Collect your report measurements

For an initial Storage-to-station evaluation, first return to Storage:

```bash
rosrun unity_slam_example station_nav go storage
```

Use a separate log for the evaluation, then repeat this command three times:

```bash
rosrun unity_slam_example station_nav --log /tmp/tai_baseline.csv go station_a storage station_b storage station_c storage
rosrun unity_slam_example station_nav --log /tmp/tai_baseline.csv summary
```

Global options `--file` and `--log` go **before** the subcommand. Results append to the CSV;
choose another file for obstacle trials or another map/configuration. Copy files out of `/tmp`
when keeping them for the report. The default log, if `--log` is omitted, is
`~/.ros/uc2/navigation_results.csv`. `list` and `summary` can run without a ROS master.

Each attempted goal records UTC start time, ROS session, station, start/goal/final poses,
action status, simulation seconds, wall seconds, final position/yaw error, and the server's
status message. Missing final TF/error stays blank. An unattempted destination after a failure
does not count as a trial. Clock resets invalidate simulation duration, so that field stays blank.

`summary` reports successes / attempted goals and mean time **for successful goals only**,
both overall and per destination. A timeout or abort counts as a failed attempt. Overall and
Storage totals include return trips. Arrival is defined by `move_base`'s configured tolerances;
the final pose/error comes from the same ROS localization, not independent Unity ground truth.
Inspect Unity and note contact, wrong stopping spots or manual intervention separately: an
action success does **not** prove collision-free delivery. This tool measures navigation,
not full delivery-workflow success.

## Implementation checks

After building and sourcing the workspace:

```bash
cd catkin_ws/src/unity_slam_example
python3 -m pytest -q test/test_station_navigation.py
python3 test/check_station_navigation.py
```

The integration check uses a private ROS master and a fixture action server to check station
recording, goal poses/order, CSV results, aborts, timeout cancellation, and session protection.
It does not test Unity physics or actual planner performance; run the warehouse trials above
for those checks.
