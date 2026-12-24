# Step 13 Simulator vs. ROS Motion Comparison

Generated: `2026-12-14T21:53:15Z`
Unity live calibration: `prefab_replay_only`

## Canonical Maneuvers (Python `WarehouseEnv` vs. Live ROS `cmd_vel_guard` + `tf_odometry`)

| Maneuver | Py final `(x, y, yaw)` | ROS final `(x, y, yaw)` | Abs dx (m) | Abs dy (m) | Abs dyaw (rad) | Py guard (s) | ROS guard (s) | ROS delay (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `straight` | (0.544, 0.000, 0.000) | (0.544, 0.000, 0.000) | 0.0 | 0.0 | 0.0 | None | None | 0.79 |
| `curved_left` | (0.365, 0.156, 0.816) | (0.365, 0.156, 0.816) | 0.0 | 0.0 | 0.0 | None | None | 0.75 |
| `curved_right` | (0.365, -0.156, -0.816) | (0.365, -0.156, -0.816) | 0.0 | 0.0 | 0.0 | None | None | 0.87 |
| `reverse` | (-0.186, 0.000, 0.000) | (-0.186, 0.000, 0.000) | 0.0 | 0.0 | 0.0 | None | None | 0.96 |
| `in_place_left` | (0.000, 0.000, 1.360) | (0.000, 0.000, 1.360) | 0.0 | 0.0 | 0.0 | None | None | 0.74 |
| `in_place_right` | (0.000, 0.000, -1.360) | (0.000, 0.000, -1.360) | 0.0 | 0.0 | 0.0 | None | None | 0.84 |
| `braking_guard_wall` | (2.987, 0.000, 0.000) | (2.987, 0.000, 0.000) | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.83 |

## Headless Unity guard replay

Three flat-floor prefab runs per maneuver were used for fitting and three fresh runs for validation.
Both used the same recorded ROS guard outputs. The limits were frozen at the largest fitting error plus the observed repeat spread, rounded up.
This measures repeatability on those commands. Live ROS-to-Unity transport and sensor feedback remain unverified.

| Maneuver | Peak position error (m) | Peak yaw error (rad) | Within limits |
|---|---:|---:|---|
| braking_guard_wall | 0.00313 | 0.01309 | True |
| curved_left | 0.00601 | 0.03766 | True |
| curved_right | 0.00819 | 0.0648 | True |
| in_place_left | 0.0021 | 0.02492 | True |
| in_place_right | 0.00517 | 0.02473 | True |
| reverse | 0.00169 | 0.0066 | True |
| straight | 0.00454 | 0.01548 | True |

After the first speed reduction Unity traveled 0.15597 m and Python predicted 0.15442 m.

The optional [motor profile](../../configs/unity_motor.json) changes the simulated response only. The default ROS model remains unchanged.
The prefab places base_scan 0.064 m behind the base. Use scan_offset_x=-0.064 for the prefab and zero for the ROS scenario runner.

## Recorded DWA Episode Replay (`sample_episode_cross_s0`)

- Steps replayed: `418`
- Final position error: `0.1167 m`, yaw error: `0.0027 rad`
- Velocity RMSE: `v=0.0035 m/s`, `w=0.0065 rad/s`
- Normalized scan sector RMSE: `0.0478`

## Unity `AGVController.cs` Sign & Scale Check

- `wheelRadius=0.033 m`, `trackWidth=0.288 m`, `ROSTimeout=0.5 s`
- Negates `rosAngular` for Unity left-handed frame (`RobotInput(rosLinear, -rosAngular)`): `True`
- `sign_verified`: `True`
- Wheel speeds (deg/s) `(wheel1, wheel2)`: `{"curve_left_(0.10,+0.30)": [98.62, 248.63], "forward_(0.20,0.0)": [347.25, 347.25], "reverse_(-0.05,0.0)": [-86.81, -86.81], "turn_left_(0.0,+0.50)": [-125.01, 125.01], "turn_right_(0.0,-0.50)": [125.01, -125.01]}`
