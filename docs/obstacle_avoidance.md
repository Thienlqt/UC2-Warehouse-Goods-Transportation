# Obstacle detection and avoidance in Unity + move_base

This project uses 2D laser scans for geometric obstacle detection and move_base's
DWA local planner for local avoidance, with a small safety guard in front of the
wheels. With perception on (the default), obstacles tracked by the perception stack
([obstacle_detection.md](obstacle_detection.md)) are also predicted 2 s ahead at
constant velocity. Their predicted paths go into the local costmap, and the guard
rolls them forward alongside the robot. Without perception, moving obstacles are
handled reactively as new scans update the costmap.

## Your subsystem

```text
Unity colliders -> LaserScanSensor -> /scan -> obstacle layer -> inflation layer
                                        |                      |
Goal + SLAM map -> NavfnROS global path -> DWA local planner <-+
                                        |      |
                                        |   /cmd_vel_dwa -> reverse_limit -> /cmd_vel_nav
                                        +-> cmd_vel_guard -> /cmd_vel -> Unity AGVController -> wheels

With perception (default):
/scan + camera -> perception -> /obstacles -> predicted_obstacles -> /obstacles_predicted
                                    |           -> predicted layer of the local costmap (before inflation)
                                    +-> cmd_vel_guard (moving tracks rolled forward with the robot)

Driving by hand in Unity (P, assisted):
keys -> /cmd_vel_teleop -> teleop_assist (/scan + /obstacles, 10 m lookahead) -> /cmd_vel_nav -> cmd_vel_guard

Unity /tf -> simulated /odom (pose + measured motion) -> DWA
Unity /clock -> simulation time for all ROS nodes
```

Your main deliverables are reliable scan input, obstacle marking/clearing,
appropriate robot clearance, controller tuning, and recorded test results.
The navigation goal and global map can come from other team members.

## Run

Start the ROS side (Ubuntu 20.04 + ROS 1 Noetic) as described in the setup guide for your OS:

```bash
bash docker/start-navigation.sh   # macOS: Docker container, RViz at http://localhost:6080
bash scripts/run_ros.sh           # Ubuntu / WSL: native, RViz opens as a window
```

`launch/unity_slam_example.launch` starts slam_toolbox, move_base (NavfnROS global planner,
DWAPlannerROS local planner), `reverse_limit`, `cmd_vel_guard` and, with perception,
`predicted_obstacles`. The costmaps wait for TF indefinitely, so ROS can start before you press
Play. Commands flow move_base → `/cmd_vel_dwa` → `reverse_limit` → `/cmd_vel_nav` →
`cmd_vel_guard` → `/cmd_vel` (Unity). `reverse_limit` lets each stretch of reversing cover at most
0.15 m, then turns the robot in place until DWA drives forward again. The guard is a last-resort
stop: it rolls the command forward and slows it if the robot's circle (0.25 m) would touch at
least 6 scan points, or one moving tracked obstacle, within 1.2 s, down to zero at contact
within 0.1 s. It also sends zero velocity while `/scan` is older than 1 s. Its parameters are in
the launch file.

1. Open `UnityProject` in Unity and open `SimpleWarehouseScene`.
2. Let Unity recompile the changed scripts, then press Play once. **If you stop Play, restart
   the ROS side before pressing Play again** (macOS: `docker stop unity-nav2`, then rerun the
   script; Ubuntu / WSL: Ctrl+C `run_ros.sh`, then rerun it).
   Unity's `/clock` restarts at 0, but SLAM keeps publishing `map -> odom` stamped in the old
   session, so the planner can't transform the robot pose and the robot never moves.
3. Keep ROS settings at ROS1, `127.0.0.1:10000`, and the robot controller in ROS mode.
4. In RViz (macOS: <http://localhost:6080>), wait for the map and scan, then set a **2D Nav Goal**
   in known free space. Start with a short route, a few metres long.

On macOS, check launch failures with `docker exec unity-nav2 tail -n 60 /tmp/unity-navigation.log`
(on Ubuntu / WSL the log is in the `run_ros.sh` terminal). `docker stop unity-nav2` stops and
removes the disposable container; export any recordings first. Either script rebuilds the
workspace on every start, so rerun it to pick up ROS configuration/code changes.

## Settings you own

Edit `catkin_ws/src/unity_slam_example/config/move_base.yaml`. This configuration targets the
installed **ROS 1 Noetic** navigation stack. The values below are starting points, not tuned
results: re-tune them with the tests below and record the values you settle on. The patience,
recovery, reverse and direction-lock rows were tuned for a busy warehouse in October 2026 (see
[Busy warehouse: choosing the local planner](#busy-warehouse-choosing-the-local-planner)).

| Setting | Initial value | Purpose |
|---|---:|---|
| Scan | 360 rays, 10 Hz | One-degree sampling over 0–359 degrees |
| Local costmap | 6 × 6 m, 5 cm cells, 10 Hz | Nearby obstacles around the robot |
| Obstacle marking range (`obstacle_range`) | 3 m local, 6 m global | Insert observed obstacles; the global costmap sees a whole shelf row before Navfn picks a side |
| Ray clearing range (`raytrace_range`) | 4 m local, 7 m global | Clear previously observed obstacles when scans show free space |
| Inflation radius | 0.60 m global, 0.30 m local | Global: Navfn keeps its path about 0.35 m from obstacles. Local: DWA's obstacle cost (measured from the robot's edge) only starts closer than that. Not a guaranteed clearance |
| Robot radius | 0.25 m | Covers the Unity robot's colliders, including the rear corners 0.238 m from the turning centre (also in `cmd_vel_guard` and `teleop_assist`) |
| Goal tolerance (`NavfnROS/default_tolerance`) | 0 m | Plan to the clicked goal or fail; never substitute a nearby point |
| Maximum forward speed | 0.35 m/s | ROS navigation command limit |
| Maximum turn rate | 0.70 rad/s | Matches the Unity ROS command limit |
| Minimum translating speed (`min_vel_trans`) | 0.03 m/s | Reject barely moving candidates unless they have a useful turn rate |
| Minimum turn rate (`min_vel_theta`) | 0.2 rad/s | With a positive translating minimum, reject weak in-place turns |
| Acceleration (`acc_lim_x`, `acc_lim_trans`) | 2.5 m/s² | From rest, the 10 Hz dynamic window can first sample up to 0.25 m/s. Unity's wheels ramp physically. |
| Turn acceleration (`acc_lim_theta`) | 2.5 rad/s² | Make the minimum turn rate reachable from rest in the 10 Hz dynamic window |
| DWA prediction horizon (`sim_time`) | 2 s | Evaluate candidate motion against current obstacles |
| Scoring (`path_distance_bias`, `goal_distance_bias`, `occdist_scale`) | 32, 24, 0.1 | Follow the path vs. head for the goal vs. keep away from obstacles |
| Planner and controller patience (`planner_patience`, `controller_patience`) | 2 s | Start recovering within 2 s when Navfn finds no path or DWA no valid command |
| Oscillation timeout (`oscillation_timeout`) | 10 s | Recover if the robot moves less than 0.1 m in 10 s |
| Recovery (`recovery_behaviors`) | 22 clears: obstacle layer outside 3 m, then 21 times outside 1 m | Replan on a cleaned costmap; no in-place spins. 22 clears × 2 s of patience keep about 46 s before move_base aborts a goal |
| Slowest reverse (`min_vel_x`) | −0.05 m/s | DWA may back away slowly; `cmd_vel_guard` checks it |
| Direction lock (`oscillation_reset_dist`) | 0.01 m | DWA locks out the opposite direction until the robot has moved this far, so one reverse arc no longer locks out forward motion |
| Reverse budget (`reverse_limit`: `budget`, `turn_rate`, in the launch file) | 0.15 m, 0.4 rad/s | Each stretch of reversing covers at most 0.15 m; then the robot turns in place until DWA drives forward |
| Maximum scan interval (`expected_update_rate`) | 0.5 s | Mark the observation source stale if scans stop |

DWA requires a candidate to meet at least one of its translating/turning minimums.
Setting `min_vel_trans` to zero permits tiny in-place turns even when `min_vel_theta`
is positive. The startup settings above prevent that stall. DWA may also back away, at up to
0.05 m/s (`min_vel_x: -0.05`), which lets it give way to carts in a busy aisle. Nothing in DWA's
scoring prefers driving forward, though: with the goal behind the robot it reverses all the way
there. `reverse_limit` therefore stops each reverse after 0.15 m and turns the robot in place
instead. These are planner sampling limits; the collision checks and `cmd_vel_guard` can still
slow or stop the robot. Restart ROS after editing these settings.

`occdist_scale` was 0.02, which let DWA follow the path within about 0.25 m of thin objects
such as posts. The scan marks those only from close up, and once the robot's footprint touches
a lethal cell every trajectory is invalid, so the goal fails. At 0.1 the robot keeps about
0.45 m from obstacles in the Unity warehouse.

### Why the robot hit shelves and changed its destination

- **The robot was bigger than ROS thought.** Every node modelled it as a 0.22 m circle around
  `base_link`, but the Unity Waffle's body box sits 0.064 m behind it: its rear corners are
  0.238 m out. Turning on the spot next to a shelf, a corner could swing into it, and the guard
  never limits a turn on the spot (a circle does not sweep when it turns). `robot_radius` is now
  0.25 m everywhere, and the global inflation 0.60 m so that Navfn's path keeps its clearance.
- **Navfn replaced unreachable goals.** With `default_tolerance: 0.5`, a goal within reach of an
  obstacle (clicked next to a shelf, or covered later by a newly seen obstacle) was quietly
  replaced by the nearest free point up to 0.5 m away. Navfn picked that point again at every
  1 Hz replan, so the robot drove to a spot you did not choose and turned there until move_base
  gave up (`test/scenarios.py goal_at_box`: 0.47 m from the goal, over 1500° of turning, then
  "the robot appears to be oscillating"). Now Navfn plans to the goal itself or fails: put
  goals at least 0.25 m from obstacles, or move_base stops and logs "Failed to get a plan".

### Why the robot used to turn on the spot near shelves

With a goal behind a shelf, the robot drove to within 1–3 m of it, then stopped and turned on
the spot, sometimes several full turns, before it drove round. `test/scenarios.py rack_end`
reproduces this with the real move_base. Three settings combined:

- **The local inflation counted twice.** DWA scores a trajectory by the highest cost under the
  footprint's *outline*, but the inflation layer already measures from the robot's centre. With
  0.55 m local inflation, any body clearance under 0.55 m was costly, including the 0.33 m that
  Navfn's path kept. A short, slow trajectory reaches less of that cost, so DWA slowed down
  next to shelves and corners. Local inflation is now 0.30 m: following the path costs nothing,
  and DWA still keeps away from anything closer.
- **The dynamic window was too narrow to recover.** DWA only samples velocities reachable within
  one 0.1 s cycle. At 0.5 m/s², a robot that had slowed to a crawl could sample at most
  0.05 m/s, so turning on the spot always looked better. `acc_lim_x` is now 2.5 m/s², so every
  cycle can pick any speed. Unity's wheel drives still ramp physically.
- **The far end of a shelf was not in the global costmap.** Scans marked obstacles only within
  3 m, so Navfn first routed round the end it could see, then switched sides as more of the
  shelf appeared. A robot already turning on the spot cannot reverse the turn within one cycle
  (the minimum in-place rate is 0.2 rad/s), so it turned the long way round, up to several full
  turns. The global costmap now marks up to 6 m, so the path no longer switches. A larger
  `acc_lim_theta` would allow the reversal but makes DWA dither in front of narrow gaps.

Recovery clears the scan obstacles (`obstacle_layer`) and replans. move_base's default list also
spins the robot twice on the spot (`rotate_recovery`). With a 360 degree lidar a spin shows
nothing new, so it is left out. The clears name `obstacle_layer` explicitly: their default layer
name, `obstacles`, matches nothing in these costmaps, so the default clears did nothing.

Keep `marking`, `clearing`, and `inf_is_valid` enabled. Unity publishes positive
infinity for rays with no hit, allowing the obstacle layer to clear them. A hidden
obstacle cannot be cleared until a later ray observes free space behind its old
position. `observation_persistence: 0` is not an automatic cell-expiration timer.

The scanner reports ranges from its origin, ignores trigger volumes, and samples
the angle endpoints consistently. The wheel bridge uses the differential-drive
half-track formula and clamps positive and negative commands symmetrically.

`tf_odometry` derives planar velocity from Unity's `odom -> base_link` transforms.
It is simulation ground truth, not a real odometry estimator, and does not publish
another TF transform. If a teammate supplies `/odom`, launch with
`publish_sim_odom:=false`. Only SLAM should publish `map -> odom`; the warehouse
scene already overrides the Unity TF publisher to start at `odom`.

## Moving and labelled obstacles

With perception on, `predicted_obstacles` reads the fused tracks on `/obstacles` (box, class,
score, velocity in `odom`). A track's velocity is zero until the scan confirms that it moves
([obstacle_detection.md](obstacle_detection.md)): driving past a static box no longer makes it
look like it is moving, so its predicted path no longer blocks the robot's own route. A box
coming straight at the robot (or from behind) is confirmed too, within about 0.5 s. Ten times a
second, it publishes `/obstacles_predicted`: a 6 × 6 m, 5 cm grid around the robot.
- Each confident moving track (score ≥ 0.3, speed ≥ 0.15 m/s) sweeps its box outline along its
  velocity for 2 s. The cells swept in the first 0.8 s are lethal. Further along, the cost falls
  from 80 down to 30 (of 100): DWA may cross those cells but prefers not to.
- A class listed under `padding` gets that much extra clearance. It is marked even when it stands
  still, so a person (0.35 m) is passed wider than a box.
- Cells within 0.45 m of the robot are left free, so a prediction crossing the robot cannot
  invalidate every DWA trajectory. The guard covers that range.
- The grid is empty while `/obstacles` is older than 0.5 s.

`config/move_base_predicted.yaml`, loaded by the launch file only with perception, adds the grid
to the local costmap as a `StaticLayer` (`predicted_layer`, maximum with the scan obstacles,
before inflation). The layer replaces its whole grid on every message, so a prediction disappears
as soon as the track moves on. A scan obstacle layer would keep cells its rays happen to miss.
The global costmap and Navfn are unchanged: DWA steers around or waits for crossing traffic
along the existing path.

`cmd_vel_guard` also subscribes to `/obstacles`. It moves each confident moving track forward in
time alongside the simulated robot motion, and slows or stops when the box would enter the
robot's circle. A track that would reach the robot even if it stopped cannot be avoided by
braking, so it only counts while the command brings the robot closer to it than standing still:
turning and backing away stay allowed, driving on into its way does not. Before, such a track
was ignored, and DWA (which does not see predictions within `keep_out`) could drive straight
into a box crossing just ahead.

With perception, slam_toolbox maps `/scan_static` instead of `/scan`: `lidar_obstacles` blanks
the returns within 0.1 m (`static_scan_margin`) of each moving track. Otherwise a box driving
past the robot leaves a trail of occupied cells in `/map`, the global costmap's static layer
keeps them, and Navfn routes round a wall that is not there (`test/scenarios.py headon` with
slam_toolbox: 12 such cells in the middle of the aisle with `/scan`, at most 1 with
`/scan_static`). A box is still mapped while it stands still and in the 0.5 s before its track is
confirmed as moving. Scans that later see through that space can clear those cells, but
slam_toolbox needs many of them to outweigh a few hits. The costmaps always use the raw `/scan`.

Tune `predicted_obstacles` in `config/perception.yaml`:

| Setting | Initial value | Purpose |
|---|---:|---|
| `horizon` / `step` | 2 s / 0.2 s | How far ahead to predict (DWA `sim_time`) and how finely |
| `lethal_horizon` | 0.8 s | Lethal only where a track will be within this time |
| `graded_max` / `graded_min` | 80 / 30 | Cost after `lethal_horizon`, falling along the path. 80 is below DWA's inscribed cost, so these cells never block a trajectory |
| `min_speed` | 0.15 m/s | Slower tracks count as static |
| `min_confidence` | 0.3 | Fused scores can be lower than lidar-only ones |
| `padding` | `person: 0.35` m | Extra clearance per class; unlisted classes get none |
| `keep_out` | 0.45 m | No predicted cells this close to the robot centre |
| `grid_size` / `resolution` | 6 m / 0.05 m | Match the local costmap |

`min_speed`, `min_confidence` and `obstacle_timeout` are repeated as `cmd_vel_guard` parameters
in the launch file; keep them equal.

Limits:
- Constant velocity only. A track that turns or stops is re-predicted at the next scan (10 Hz),
  not anticipated. A box that turns back towards a robot already crossing its path can still
  reach it: DWA backs away only slowly (0.05 m/s, at most 0.15 m at a time) and the guard only
  stops it driving further in. `test/scenarios.py sweeper` shows this with a box sweeping back
  and forth across an aisle; it still reaches 0.00 m.
- The robot does not get out of the way of something faster coming from behind (`overtaken`,
  0.00 m). It is ignored by the guard (braking cannot help) and DWA does not plan to step aside.
- A track needs two scans to be confirmed, and its velocity settles over a few more. A fast
  object appearing at close range is handled by the scan and the guard first.
- Only what the 2D lidar sees gets a track. The camera adds labels, not new obstacles.
- If `predicted_obstacles` dies, the local costmap keeps its last grid. The launch file respawns
  the node.

## Assisted driving: hold W and let it steer

In Unity, press **P** to drive in first person (see
[obstacle_detection.md](obstacle_detection.md#4-in-unity-boxes-and-first-person-driving)).
Driving starts **assisted**: the keys go to ROS and the robot follows ROS `/cmd_vel`, so the ROS
side must be running. **O** switches to direct driving, where the keys drive the wheels and ROS
is ignored, and back again. The bottom-left help line shows the mode, and warns if no command
comes back from ROS.

Unity publishes the keys on `/cmd_vel_teleop` (0.5 m/s, 0.5 rad/s) and `teleop_assist` turns
them into `/cmd_vel_nav`, which `cmd_vel_guard` still checks:
- **Hold W:** the robot keeps the heading it had when W was pressed. In every direction within
  ±90° of the robot's nose, it measures how far a corridor as wide as the robot plus 0.2 m on
  each side is free, up to **10 m**. The corridor is checked against the scan and the predicted
  paths of moving tracks.
  - If the way ahead is clear for 10 m, it drives straight on.
  - If not, it steers to the clear direction closest to the held heading, keeping to the side it
    already chose.
  - Once past the obstacle, it swings back to the held heading.
  - It slows as it turns away from its nose or as the free corridor gets short, and turns in place
    when boxed in.
- **W with A/D:** you steer and the held heading follows you. It still slows before an obstacle
  straight ahead.
- **S, or A/D alone:** passed through. The guard still stops short of obstacles.
- The first key press cancels any navigation goal. When you release the keys (or leave P mode),
  `teleop_assist` goes quiet and navigation goals work again, also in the first-person view.
  In direct mode (**O**) navigation goals are ignored.

The settings are on the `teleop_assist` node in the launch file: `lookahead` (10 m), `margin`
(0.2 m), `max_turn` (0.70 rad/s in the Unity navigation launch), plus `span_deg`, `turn_gain`, `stop_distance`,
`slow_distance`, `deviation_weight` and `change_weight` (defaults in
`unity_slam_example/teleop_assist.py`). RViz's **Assist Heading** arrow shows the direction it
chose (`/teleop_assist/heading`).

Try it:
1. Put a cube (with a collider) a few metres ahead in an open area.
2. Press **P**, point the robot at the cube and hold **W**.
3. The robot should veer off before reaching it, pass it with clearance, and turn back to its
   original heading.
4. Press **O** and repeat: in direct mode it drives straight into the cube.

In a warehouse aisle, walls and shelves within 10 m also count. Driving at the end wall of an
aisle, the robot turns away from it early. Driving along an aisle wider than about 0.85 m, it
keeps going straight.

## Inspect detection separately from avoidance

Open a ROS shell: on macOS `docker exec -it -u ubuntu -e HOME=/home/ubuntu unity-nav2 bash`;
on Ubuntu / WSL a new terminal with `source /opt/ros/noetic/setup.bash && source ~/uc2_ws/devel/setup.bash`.

```bash
rostopic info /scan
rostopic echo /odom
# Ctrl+C stops an echo command.
rostopic echo /cmd_vel_dwa   # what move_base asks for
rostopic echo /cmd_vel_nav   # after reverse_limit
rostopic echo /cmd_vel       # what reaches Unity after cmd_vel_guard
rostopic hz /obstacles_predicted   # 10 Hz with perception on
rostopic echo /cmd_vel_teleop      # the keys while driving assisted (P)
```

RViz has **Local Obstacles**, **Global Costmap**, **Global Path**, **Local
Trajectory** and **Predicted Obstacles** (the predicted-path grid) displays. Red laser points only verify sensor input. Detection is
working when the local costmap marks the object and adds inflated costs around
it. Avoidance is working when the controller changes motion or stops in response.
The local trajectory display updates while a navigation goal is active.

## Repeatable Unity tests

Use a cube on the `Default` layer with a non-trigger `BoxCollider`. For example,
a 0.5 × 1 × 0.5 m cube with its centre 0.5 m above the floor intersects the laser
plane. A rendered object without a collider will not be detected by this sensor.
Make changes during Play mode for temporary tests, or save a separate test scene.

| Test | Procedure | Observe |
|---|---|---|
| Clear path | Send a goal a few metres away in visible free space | Robot reaches goal; `/odom` follows motion |
| Static obstacle | Put a cube on that route with room on either side | Costmap marks it; route/motion goes around it without contact |
| New obstacle | After a goal is active, place a cube ahead with ample stopping distance | Local costmap updates; robot changes trajectory or stops |
| Moving obstacle | Slowly move the cube across the route, then away | New position is marked; **Predicted Obstacles** shows a band ahead of the cube; robot yields or steers before the cube reaches its route; old marks clear |
| Blocked passage | Block the full corridor | Robot stops, runs its recovery behaviours, then reports failure rather than driving through |
| Removed obstacle | Move the object out of the laser's view after blocking the path | Local obstacle cells clear when free-space rays cross them |

### Moving boxes in Unity

Any scene with the robot gets a `MovingObstacleSpawner` in Play mode (bottom-right help line).
With the Game view focused:

| Key | Does |
|---|---|
| **B** | Picks what the other keys spawn: a box, worker, worker with cart, pallet jack, forklift or AMR in turn (shown on the help line) |
| **T** | Spawns it 3–15 m from the robot, roaming the whole warehouse |
| **M** | Spawns it crossing the robot's path 3 m ahead (a box at 0.4 m/s), entering from the side with more room, then going back and forth |
| **N** | Spawns it coming straight at the robot from up to 6 m ahead (a box at 0.3 m/s), turning back with its front 0.35 m short of where the robot centre was |
| **K** | Removes everything spawned |

To start with traffic already roaming, set `TrafficOnStart` on the spawner (select
`MovingObstacleSpawner` in the Hierarchy during Play). The spawner also holds speeds, distances,
keys and `YieldToRobot` (below).

A spawn spot must be clear of shelves and walls, and at least `SpawnClearance` (0.5 m) from the
robot and every other mover. For a mover that turns on the spot, the whole turning circle must be
clear. If no spot is free, the help line says so and nothing appears.

The box is 0.5 × 0.6 × 0.5 m (it crosses the lidar plane) and looks like the warehouse cartons,
so the camera labels it `box`.

#### Warehouse traffic

**B** also offers the traffic a warehouse robot meets. The prefabs are in
`UnityProject/Assets/Resources/WarehouseMovers` (materials in `Assets/Materials/WarehouseMovers`),
built from Unity primitives by `Assets/Editor/WarehouseMoverBuilder.cs`. To rebuild them after
editing that script, use **Tools ▸ Warehouse Movers ▸ Rebuild Prefabs**. Each one is solid
across the lidar plane (0.13 m above the floor).

| Prefab | Size (w × l × h, m) | Mass | Speed | What the lidar sees |
|---|---|---:|---:|---|
| `Worker` | 0.6 × 0.3 × 1.8 | 80 kg | 1.0 m/s | Two legs, swinging as they walk; stops at random about twice a minute |
| `WorkerWithCart` | 0.6 × 1.6 × 1.8 | 140 kg | 0.8 m/s | Cart deck (0.1–0.2 m), then the worker's legs |
| `PalletJack` | 0.8 × 2.2 × 1.8 | 500 kg | 0.8 m/s | Loaded pallet, pump unit, operator's legs |
| `Forklift` | 1.1 × 3.2 × 2.4 | 3500 kg | 1.2 m/s | Chassis, mast and forks at travel height carrying a loaded pallet |
| `AMR` | 0.6 × 0.8 × 0.6 | 200 kg | 1.0 m/s | Its 0.28 m body carrying a tote |

Everything spawned, the box included, is driven by `WarehouseMover`.

**Where it goes.** In `Roam` mode (**T**), it drives to a random reachable spot at least
`MinTrip` (8 m) away anywhere in the warehouse, pauses, then picks the next one. In `Route` mode
(**M**, **N**, or a prefab placed in a scene), it visits `Route` in order, then goes back
(`PingPong`), loops or stops. On the way back, vehicles with `ReverseOnReturn` reverse instead of
turning round. Paths come from a NavMesh that `WarehouseNavigation` builds from the scene's
colliders the first time each mover size needs one (well under a second for the warehouse). Each
path keeps `NavRadius` clear of shelves and walls, so a forklift needs a wider aisle than a worker.

**How it moves.** It accelerates and brakes (`Acceleration`), turns towards where it is going
(`TurnRate`) and drives only while roughly facing that way: no crabbing sideways. It pauses
`PauseSeconds` at each destination. Random stops (`StopsPerMinute`, `StopSeconds`) and roaming
destinations repeat for the same `Seed`.

**Physics.** The body is a real `Rigidbody`, not kinematic, with a real-world mass. It is driven
by velocity changes and held upright at its height, with frictionless colliders. Shelves, walls,
the robot and other movers block it the way the physics engine blocks any two bodies, so nothing
passes through anything. It also means a 3.5 t forklift would shove a 2.6 kg Waffle, so movers
try not to touch:
- **Avoiding.** Movers of the same size steer round each other with Unity's crowd avoidance
  (`AvoidancePriority`: others make way for a forklift first). The robot gets a `NavMeshObstacle`,
  so they steer round it too.
- **Keeping right.** For anything else in the lane ahead (a mover of another size, or the robot),
  a mover keeps right, as warehouse traffic does, and passes with a berth that grows with its
  length. If the NavMesh has no room on the right, it passes on the left. Two movers meeting
  head-on therefore both pass on their right. Behind something going the same way, it follows and
  keeps the gap.
- **Braking.** It keeps `Gap` to whatever is ahead and never swings its body into something
  alongside. If something is in front of it at contact, it stops pushing.
- **Giving way.** Blocked for `Patience` seconds (an aisle too narrow to pass, say), it gives
  way: a roaming mover goes somewhere else, a route mover turns back.

Turn off `YieldToRobot` (on the spawner, or per mover) for traffic that only steers round the
robot and does not brake for it. That traffic will run into a robot that does not get out of
its way, and push it: a harder test of the robot's own avoidance.

For a fixed set-up, drag a prefab into a test scene. Leave it on `Roam`, or set `Route` and add
world points. Select it to see its route, current path and footprint. The older `MovingObstacle`
component still moves any object back and forth, kinematically, ignoring everything in its way.

These are harder than a box. Check them against the limits in
[Moving and labelled obstacles](#moving-and-labelled-obstacles):
- They are faster than the 0.3–0.8 m/s that `test/scenarios.py` covers, they change speed, turn
  and stop. Prediction assumes constant velocity.
- The camera detector knows only `box`, `shelf` and `station`. These obstacles reach ROS as lidar
  tracks without a person or vehicle class, so the `person` padding in `perception.yaml` never
  applies to the worker. Their cartons may still be labelled `box`. Labelling them needs a
  retrained detector (`detection_training/`).
- The loaded forklift is 3.2 m long, and `lidar_obstacles` drops segments longer than
  `max_extent: 3.0` m as walls. Seen side-on, its chassis and forks usually split into separate
  segments, but check that it gets a track.
- A walking person shows the lidar two small leg segments that split and merge.

`Assets/Scripts/Tests/PlayMode/WarehouseMoverTests.cs` (Test Runner, PlayMode; no ROS needed)
checks each prefab:
- The lidar plane sees it from every side.
- It drives a route and comes back facing the right way.
- On open floor it gets past a robot-sized body with at least 0.15 m to spare, without moving it.
- In an aisle too narrow to pass, it stops at least 0.2 m short, without moving it.

It also checks that pairs meeting head-on get past each other without overlapping. Finally, it
runs five kinds roaming `SimpleWarehouseScene` around the idle robot for 90 s of simulation time:
none may overlap another or the robot, the robot must not be pushed, and each must cover at
least 15 m.

Try it: send a 2D Nav Goal 6–8 m ahead in an open area, then press **M** or **N** while the
robot drives, or **T** a few times for roaming traffic. RViz should show the box's track (**Obstacles (fused)**) and a band ahead of it
(**Predicted Obstacles**); the robot should wait for a crossing box or steer round an oncoming
one. Driving by hand (**P**, hold **W**) works the same way.

Start moving-obstacle trials slowly. Prediction assumes constant velocity (see
[Moving and labelled obstacles](#moving-and-labelled-obstacles)), and 2D lidar only
detects geometry intersecting the scan plane. Repeat each trial with `perception:=false`
(Ubuntu / WSL: `bash scripts/run_ros.sh perception:=false`) to compare against scan-only avoidance. A
blocked-route goal aborts after move_base's recovery behaviours (two costmap clears);
resend the goal once the passage is free. SLAM may retain a transient
object in `/map` even after the local obstacle layer clears it. For controlled
moving-obstacle evaluation, map the empty environment first and coordinate a
saved-map/localization workflow with the mapping teammate.

Record goal success/failure, contacts, closest robot-to-obstacle clearance,
detection delay, and time to goal for each scenario. Measure clearance from the
robot body boundary, not just laser range. Repeat with several obstacle positions
and speeds before claiming robust avoidance.

For ROS evidence, in a ROS shell:

```bash
rosbag record -O /tmp/avoidance_trial.bag /scan /odom /tf /tf_static /clock \
  /cmd_vel_dwa /cmd_vel_nav /cmd_vel /move_base/NavfnROS/plan /move_base/DWAPlannerROS/local_plan \
  /move_base/local_costmap/costmap /map
```

Stop recording with Ctrl+C. On macOS, export it before stopping Docker:

```bash
docker cp unity-nav2:/tmp/avoidance_trial.bag ./avoidance_trial.bag
```

ROS bags do not measure Unity contacts automatically; log those separately.
Record short trials to limit disk use.

## Automated ROS checks

Unit tests cover body-frame velocities, yaw wrap, stale/reset timestamps, the guard's
slow-down and stop logic including moving obstacles (`test/test_guard_math.py`), the reverse
budget (`test/test_reverse_limit.py`), and the prediction geometry and grid
(`test/test_avoidance_math.py`). `test/check_obstacle_costmap.py` runs the real Noetic move_base,
`reverse_limit`, `cmd_vel_guard`, `tf_odometry` and `predicted_obstacles` with synthetic TF, map,
scans and tracks. It checks obstacle marking and clearing, the predicted path of a moving track
being marked and then cleared, forward commands, holding short of a wall (the robot may back off
and follow it), and
the guard's stop when scans cease. Startup trials use headings of 0, 90 and 180 degrees and
model a motor deadband for very weak commands: each trial must produce useful motion commands
within 2 s and complete the goal. Finally it holds "W" towards a box 3 m ahead and checks that
`teleop_assist` steers around it without the body touching it, then turns back to its heading.
`test/test_teleop_math.py` covers the steering choice. Its simulated robot moves according to `/cmd_vel`, so the wall check fails if the
robot body (`robot_radius`) ever reaches the wall. It starts its own ROS master on port 11312,
so its synthetic scans never reach a live stack. These checks do not replace Unity physics trials.

On Ubuntu / WSL, from the repository root, after `bash scripts/run_ros.sh --build-only`:

```bash
source ~/uc2_ws/devel/setup.bash
cd catkin_ws/src/unity_slam_example
python3 -m pytest -q test/ && python3 test/check_obstacle_costmap.py
```

On macOS, from the repository root (no network, repo mounted read-only):

```bash
docker run --rm --network none -e HOME=/root -e ROS_HOSTNAME=localhost --entrypoint bash \
  -v "$PWD/catkin_ws/src:/src:ro" unity-robotics:noetic -c '
source /opt/ros/noetic/setup.bash
mkdir -p /tmp/ws && cp -a /src /tmp/ws/src && cd /tmp/ws
catkin_make > /tmp/build.log && source devel/setup.bash
cd src/unity_slam_example
python3 -m pytest -q test/ && python3 test/check_obstacle_costmap.py'
```

Expect fourteen `PASS:` lines. The twelfth reports how far short of the wall the robot held (it
may back off and follow the wall), the last how close the body came to the box.

### Scenario trials

`test/scenarios.py` runs whole navigation goals against the same real nodes plus
`lidar_obstacles` and `obstacle_fusion`, with a simulated robot (0.3 s motor lag, 1 cm range
noise) and boxes, some of them moving. Each trial publishes its own `/clock`, so a busy machine
slows it down without changing the result. Run it after the checks above, from
`catkin_ws/src/unity_slam_example` (all scenes once take about 20 minutes on 6 cores):

```bash
python3 test/scenarios.py                       # every scene once
python3 test/scenarios.py rack_end cross --runs 3
python3 test/scenarios.py busy --runs 5 --seed 0  # run k uses traffic seed 0 + k
python3 test/scenarios.py busy --slam             # slam_toolbox maps instead of a known map
```

`busy` is a warehouse with ten carts roaming its aisles; `--seed` picks the traffic, so the same
seed gives the same carts for every configuration. Each run's line adds *stall* (the longest the
robot stood still without traffic in its way), *wait* (the longest it stood still for traffic),
*movers* (closest to a moving box), and counts of three node-log warnings: *empty plan* ("Received
an empty transformed plan"), *no path* ("DWA planner failed to produce path") and *recoveries*
("Clearing both costmaps"). The summary per scene gives the worst run: longest time and stall,
closest clearance.

Results, 3 trials per scene, October 2026. Time is to the goal (or to giving up); *stopped*
includes the final turn to the goal heading (2–3 s); clearance is the closest the robot's
colliders came to a box (0: contact); *off goal* is where it ended (goal tolerance 0.25 m).

| Scene | What | Reached | Time | Stopped | Clearance | Off goal |
|---|---|---|---|---|---|---|
| `rack_end` | Goal behind a rack with uprights in front | 3/3 | 42 s | 4 s | 0.46 m | 0.21 m |
| `shelf_end` | Goal behind a deep shelf | 3/3 | 41 s | 4 s | 0.46 m | 0.21 m |
| `open_box` | Box on the route | 3/3 | 39 s | 2 s | 0.49 m | 0.20 m |
| `goal_at_box` | Goal 0.15 m in front of a box | 0/3, as intended | 15 s | 15 s | — | does not move |
| `post` | 5 cm post beside the route | 3/3 | 38 s | 2 s | 0.51 m | 0.20 m |
| `aisle_narrow` | Box in a 2.4 m aisle | 3/3 | 39 s | 2 s | 0.42 m | 0.20 m |
| `aisle_tight` | 0.70 m gaps either side of a box | 2/3 | up to 100 s | up to 62 s | 0.14 m | — |
| `cross` | Box crossing at 0.4 m/s | 3/3 | 42 s | 0 s | 1.24 m | 0.21 m |
| `cross_fast` | Box crossing at 0.8 m/s | 3/3 | 44 s | 2 s | 0.41 m | 0.20 m |
| `headon` | Box coming head-on in a 3 m aisle | 3/3 | 45 s | 2 s | 0.12 m | 0.20 m |
| `overtaken` | Faster box from behind (known limit) | 3/3 | 55 s | 10 s | 0 (contact) | 0.20 m |
| `sweeper` | Box sweeping across the aisle (known limit) | 3/3 | 73 s | 17 s | 0 (contact) | 0.21 m |

Compared with the previous commit: `rack_end` failed 1 trial in 3 and stalled for up to 74 s
with up to 1537° of turning on the spot; `cross_fast` ended in contact in 2 of 3 trials;
`goal_at_box` drove to a point 0.47 m from the goal and turned there for a minute until
move_base aborted. `aisle_tight` is a stress test: the 0.25 m robot circle leaves 0.10 m either
side, and the robot can still hesitate there, turning on the spot while Navfn chooses between
the two gaps. `overtaken` and `sweeper` are the limits listed under
[Moving and labelled obstacles](#moving-and-labelled-obstacles).

Results with the settings in this repository (tuned DWA + `reverse_limit`), 3 trials per scene,
October 2026:

| Scene | Reached | Time | Stopped | Stall | Wait | Clearance | Movers | Off goal |
|---|---|---|---|---|---|---|---|---|
| `shelf_end` | 3/3 | 41 s | 4 s | 0.0 s | 0.0 s | 0.47 m | — | 0.21 m |
| `rack_end` | 3/3 | 43 s | 4 s | 0.5 s | 0.0 s | 0.47 m | — | 0.21 m |
| `open_box` | 3/3 | 39 s | 2 s | 0.0 s | 0.0 s | 0.50 m | — | 0.20 m |
| `goal_at_box` | 0/3, as intended | 49 s | 49 s | 0.0 s | 0.0 s | — | — | does not move |
| `post` | 3/3 | 38 s | 2 s | 0.0 s | 0.0 s | 0.51 m | — | 0.20 m |
| `aisle_narrow` | 3/3 | 46 s | 6 s | 2.0 s | 0.0 s | 0.36 m | — | 0.19 m |
| `aisle_tight` | 3/3 | 87 s | 41 s | 12.8 s | 0.0 s | 0.14 m | — | 0.21 m |
| `cross` | 3/3 | 44 s | 1 s | 0.1 s | 0.3 s | 1.29 m | 1.29 m | 0.21 m |
| `cross_fast` | 3/3 | 43 s | 2 s | 0.0 s | 0.0 s | 0.66 m | 0.66 m | 0.21 m |
| `headon` | 3/3 | 44 s | 2 s | 0.0 s | 0.0 s | 0.12 m | 0.12 m | 0.20 m |
| `overtaken` | 3/3 | 54 s | 7 s | 2.5 s | 1.6 s | 0 (contact) | 0 (contact) | 0.20 m |
| `sweeper` | 3/3 | 74 s | 13 s | 6.7 s | 1.6 s | 0 (contact) | 0 (contact) | 0.21 m |
| `busy` | 3/3 | 125 s | 14 s | 5.0 s | 1.9 s | 0.38 m | 0.38 m | 0.21 m |

`aisle_tight` varies most from run to run, so it was also run 10 times per configuration: the
settings in the October 2026 table above reached 9/10 (closest 0.13 m), tuned DWA 8/10 (0.08 m),
and tuned DWA + `reverse_limit` 7/10 (0.14 m). `aisle_narrow` ×15 reached 15/15, but its closest
clearance was 0.34 m, with stalls up to 7.4 s (see below).

### Busy warehouse: choosing the local planner

Among roaming carts the robot sometimes stood still for 10 s or more. Two local planners were
compared in `busy` (10 carts, seeds 0-4, 5 runs each):

| Configuration | Reached | Time to goal | Longest stall | Closest to a cart |
|---|---|---|---|---|
| Settings in the October 2026 table | 5/5 | 103-209 s | 0.3-10.9 s | 0.16 m |
| Shared fixes only | 5/5 | 97-193 s | 0.9-2.7 s | 0.30 m |
| A: DWA + graded predicted cost | 5/5 | 90-173 s (mean 140) | 0.3-0.9 s | 0.16 m |
| B: TEB | 5/5 | 96-130 s (mean 107) | 0.2-1.7 s | 0.34 m |

The shared fixes, used by both candidates, are the 2 s patience and the 22 recoveries. A then
lost clearance in `aisle_narrow` (0.24-0.31 m in 3 of 5 runs, stalls of 4.1-5.5 s), because DWA
reversed at the box. Tracing it showed how: just before the box, a short reverse arc edged ahead
of the best forward trajectory by a few points; once DWA picked it, its oscillation suppression
locked out forward motion until the robot had moved `oscillation_reset_dist` (0.05 m); the turn
direction locked the same way, so the robot spun away from the goal and backed towards the box
before turning back. Without reversing there was no reverse arc to win, but `busy` then stalled
for 6.0 and 8.2 s. A slower reverse (`min_vel_x: -0.05`) and a 0.01 m lock fixed both:
`aisle_narrow` 15/15 at 0.41-0.43 m, stalls up to 1.3 s. In `busy`, seeds 0-4 twice and seeds
5-14 once, all 20 runs reached the goal in 99-185 s, closest to a cart 0.17 m; 1 of the 20 runs
had a 3.8 s stall, the others at most 2.0 s.

DWA won, although it does not pass every line:
- TEB cut the static clearance by 0.10-0.15 m (about 0.30 m in every static scene) and reached
  `aisle_tight` 0/3.
- The tuned DWA is about 10-30 % slower in `busy` (means 117-133 s against 107 s), but adds no
  dependency.

A slow reverse left one problem: with the goal behind it, DWA backed the whole way there, and the
180-degree startup check timed out (35 s) in 3 of 6 runs. `reverse_limit` keeps each reverse to
0.15 m, then turns in place: the check passes in 16.2-16.4 s (23.9 s with the October 2026
settings). It costs some of the tuning's gains:
- `busy`, seeds 0-14: 15/15 reached in 91-157 s (mean 119), closest to a cart 0.19 m, but 4 of
  15 runs stalled longer than 3 s (3.8, 4.7, 6.3 and 7.4 s).
- `aisle_narrow` ×15: 15/15, but the closest clearance fell to 0.34 m (0.05 m below 0.42 m would
  be 0.37 m), with stalls up to 7.4 s.
- A 0.3 m budget did no better: one 7.1 s stall in `busy`, and two `aisle_narrow` runs at 0.16 m.

The repository ships the 0.15 m budget: no contacts in `busy` or `aisle_narrow`, and the 3 s
stall line is missed in 4 of 15 runs. `overtaken` and `sweeper` still reach 0.00 m, the known
limits.

Unity confirmation: pending. Three sessions of about 10 minutes with about 10 `WorkerWithCart`,
measured with `test/unity_stall_monitor.py`, including container CPU, are still to be run.

### Open issue: lost route with SLAM

`busy --slam` reached 1/3: run 2 logged 173 "empty transformed plan" warnings, an 8.3 s stall and
then aborted; run 1 failed at once with "Failed to find a valid plan". This was measured before
the DWA tuning, and the cause is unconfirmed; the suspect is a jump in `map → odom`. Reproduce
with `python3 test/scenarios.py busy --slam --runs 3`. It is tracked separately; if the cause is in
`slam_toolbox.yaml` or `tf_odometry`, it goes to Đức Trí.

References: [costmap_2d obstacle layer (ROS wiki)](https://wiki.ros.org/costmap_2d/hydro/obstacles),
[dwa_local_planner](https://wiki.ros.org/dwa_local_planner) and
[move_base](https://wiki.ros.org/move_base).
