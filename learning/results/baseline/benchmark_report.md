# Step 4 Local ROS Benchmark Report

Generated: `2026-12-14T18:59:49Z`

## Known-Map Trials (Core, Busy, Stress)

| Scene | Reached | Crashes | Timeouts | Mean all (s) | Mean ok (s) | Max (s) | Stalls > 3s (runs) | Max stall (s) | Min clear (m) | Min movers (m) | Rev steps | Guard / min | Empty plan | No path | Recoveries | TF fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cross` | 3/3 | 0 | 0 | 41.87 | 41.87 | 42.301 | 0 | 0.0 | 1.291 | 1.291 | 0 | 0.0 | 0 | 0 | 0 | 0 |
| `cross_fast` | 3/3 | 0 | 0 | 41.05 | 41.05 | 41.143 | 0 | 0.0 | 0.66 | 0.66 | 0 | 0.0 | 0 | 0 | 0 | 0 |
| `headon` | 3/3 | 0 | 0 | 44.0 | 44.0 | 44.099 | 0 | 0.0 | 0.106 | 0.106 | 0 | 1.82 | 0 | 1 | 0 | 0 |
| `aisle_narrow` | 3/3 | 0 | 0 | 44.86 | 44.86 | 53.323 | 1 | 4.62 | 0.154 | 99.0 | 32 | 0.0 | 0 | 0 | 0 | 0 |
| `busy` | 15/15 | 0 | 0 | 117.21 | 117.21 | 234.021 | 2 | 6.0 | 0.115 | 0.115 | 303 | 14.81 | 0 | 351 | 7 | 0 |
| `overtaken` | 3/3 | 0 | 0 | 51.82 | 51.82 | 52.888 | 0 | 1.61 | 0.0 | 0.0 | 0 | 22.38 | 0 | 23 | 3 | 0 |
| `sweeper` | 3/3 | 0 | 0 | 61.24 | 61.24 | 63.993 | 1 | 4.02 | 0.0 | 0.0 | 38 | 23.19 | 0 | 50 | 0 | 0 |
| `goal_at_box` | 0/3 | 0 | 0 | 48.35 | — | 48.373 | 0 | 0.0 | 3.681 | 99.0 | 0 | 0.0 | 0 | 0 | 66 | 0 |

## Live SLAM Trials (`busy --slam`, Separate)

| Scene | Reached | Crashes | Timeouts | Mean all (s) | Mean ok (s) | Max (s) | Stalls > 3s (runs) | Max stall (s) | Min clear (m) | Rev steps | Empty plan | No path | Recoveries | TF fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `busy` | 1/3 | 0 | 1 | 153.23 | 169.9 | 240.093 | 1 | 6.3 | 0.356 | 1110 | 94 | 66 | 42 | 0 |

## Difficult Situations & Baseline Comparison (Known-Map + SLAM)

- Total non-traffic stall samples: `636`
- DWA zero `(vx=0, wz=0)` samples during stalls: `39` (fraction: `0.061`)
- DWA turn-in-place samples during stalls: `276`
- Reverse-limit samples during stalls: `153`
- Guard intervention samples during stalls: `7`
- Stall interval causes (all): `{"dwa_no_forward": 1, "dwa_turn_in_place": 17, "dwa_zero": 9, "guard_intervention": 4, "mixed": 44, "reverse_limit": 4}`
- Stall interval causes (> 3 s): `{"dwa_turn_in_place": 2, "reverse_limit": 4}`
- Reversing scenes: `{"aisle_narrow": {"reverse_limit_steps_total": 32}, "busy": {"reverse_limit_steps_total": 303}, "sweeper": {"reverse_limit_steps_total": 38}}`
- Guard intervention scenes: `{"busy": {"guard_intervention_steps_total": 434, "guard_interventions_per_min": 14.81}, "headon": {"guard_intervention_steps_total": 4, "guard_interventions_per_min": 1.82}, "overtaken": {"guard_intervention_steps_total": 58, "guard_interventions_per_min": 22.38}, "sweeper": {"guard_intervention_steps_total": 71, "guard_interventions_per_min": 23.19}}`
- Contact stress cases retained: `{"overtaken": {"contacts": 3, "min_clearance_m": 0.0}, "sweeper": {"contacts": 3, "min_clearance_m": 0.0}}`
- Published `busy` baseline (Oct 2026): `15/15`, mean `119.0 s`, `4` stalls > 3 s, min mover clearance `0.19 m`.
- Measured `busy` (known map): `15/15`, mean `117.21 s`, `2` stalls > 3 s, min mover clearance `0.115 m`.

## Identified Example Events

- **Traffic wait:** `{"clearance_m": 1.046, "dwa_cmd": {"vx": -0.05, "wz": 0.148}, "guarded_cmd": {"vx": -0.05, "wz": 0.148}, "measured_v": 0.002, "mover_clearance_m": 1.046, "nav_cmd": {"vx": -0.05, "wz": 0.148}, "pose": {"x": 0.347, "y": -0.018, "yaw": 0.252}, "scan_noise_seed": 1, "scene": "busy", "seed": 1, "sim_elapsed_s": 2.94, "waiting": true}`
- **DWA stop:** `{"clearance_m": 1.103, "dwa_cmd": {"vx": 0.0, "wz": 0.0}, "guarded_cmd": {"vx": 0.0, "wz": 0.0}, "measured_v": 0.148, "mover_clearance_m": 3.901, "nav_cmd": {"vx": 0.0, "wz": 0.0}, "pose": {"x": 7.804, "y": -0.141, "yaw": 0.459}, "scan_noise_seed": 2, "scene": "headon", "seed": 2, "sim_elapsed_s": 41.39, "waiting": false}`
- **Guard intervention:** `{"clearance_m": 0.122, "dwa_cmd": {"vx": 0.2, "wz": 0.165}, "guarded_cmd": {"vx": 0.0, "wz": 0.0}, "measured_v": 0.141, "mover_clearance_m": 0.122, "nav_cmd": {"vx": 0.2, "wz": 0.165}, "pose": {"x": 3.373, "y": -0.483, "yaw": -0.499}, "scan_noise_seed": 0, "scene": "headon", "seed": 0, "sim_elapsed_s": 18.28, "waiting": false}`
- **Stall > 3 s:** `{"cause": "dwa_turn_in_place", "duration_s": 4.62, "dwa_turn_samples": 40, "dwa_zero_samples": 0, "end_s": 23.4, "guard_samples": 0, "reverse_limit_samples": 0, "samples": 46, "scene": "aisle_narrow", "seed": 2, "start_s": 18.77}`
