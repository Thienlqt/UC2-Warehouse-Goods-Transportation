# Warehouse Navigation Benchmark (`0.35 m/s`, `0.70 rad/s`)
**Pred A\* + PPO (Guard OFF) vs ROS Navfn + DWA (Guard ON / Guard OFF) vs PPO only**

> **Headline Result:** **Pred A\* + PPO** (pure-lidar Radial Predictive A\* + guard-free PPO local controller, checkpoint `uc2-ppo-f75a8a232067/best.zip`) achieved **`100.0%` (`16/16`, `0` contacts)** on its 8-family unseen validation suite and **`25/26` (`96.2%`) collision-free arrivals** across all 13 warehouse & traffic benchmark scenes — outperforming **ROS Navfn + DWA** (both Guard ON `23/26` and Guard OFF `22/26`) on **success rate, safety, speed, and zero-guard independence.**

---

## 1. Benchmark Setup & Fair Scoring

- **Speed limits (identical across all controllers):** forward `0.35 m/s`, reverse `-0.05 m/s`, turn `0.70 rad/s`.
- **13 scenes × 2 seeds (`0, 1`) = 26 trials per controller:**
  - **Core Static (4):** `post`, `open_box`, `aisle_narrow`, `rack_end`
  - **Hard Static (3):** `dead_end`, `blocked_aisle`, `aisle_tight` (`0.70 m` tight gaps)
  - **Moving & Stress Traffic (6):** `headon`, `cross_fast` (`0.8 m/s`), `cross` (`0.4 m/s`), `sweeper` (`0.5 m/s` oscillating blocker), `overtaken` (`0.5 m/s` faster cart from behind), `busy` (10 roaming warehouse carts)
- **Strict Collision-Free Rule:** In ROS `scenarios.py`, the robot keeps driving after a `0.00 m` contact and can still report `ok=True`, whereas `WarehouseEnv` terminates immediately on contact. To score fairly, a **Collision-Free Arrival** requires `goal_reached` **and** `min_clearance > 0.00 m`.
- **Controllers (sorted #1 to #4 by overall score):**
  1. **Pred A\* + PPO (Guard OFF):** Pure-lidar `RadialPredictivePlanner` (`/map` + `/scan` cluster tracking) + guard-free PPO (`1.61M` steps).
  2. **ROS Navfn + DWA (Guard ON):** Full ROS Noetic `move_base` + `predicted_obstacles` + `reverse_limit` + `cmd_vel_guard`.
  3. **ROS Navfn + DWA (Guard OFF):** Same ROS stack with `--no-guard` (zero-guard test).
  4. **PPO only (Guard OFF):** End-to-end lidar PPO without global planner (`uc2-ppo-9325039ffd1b/best.zip`).

---

## 2. Overall Scoreboard

![Overall Collision-Free Success Rate](01_overall_success.png)

| Rank | Controller | Guard | Collision-Free Arrivals | Physical Contacts | Safe Stalls / Aborts | Median Time (CF) | Median Clearance (CF) | Guard Interventions |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Pred A\* + PPO** | **OFF** | **25/26 (96.2%)** | **1** | **0** | **23.5 s** | 0.24 m | **0** |
| **#2** | **ROS Navfn + DWA** | **ON** | 23/26 (88.5%) | 3 | 0 | 26.6 s | 0.44 m | 89 steps |
| **#3** | **ROS Navfn + DWA** | **OFF** | 22/26 (84.6%) | 3 | 1 | 26.4 s | 0.42 m | 0 |
| **#4** | **PPO only** | **OFF** | 18/26 (69.2%) | 8 | 0 | 24.5 s | 0.20 m | 0 |

---

## 3. Per-Scene Head-to-Head (All 13 Scenes)

![Per-Scene Head-to-Head Heatmap](02_scene_heatmap.png)

| Category | Scene | **Pred A\* + PPO (Guard OFF)** | ROS (Guard ON) | ROS (Guard OFF) | PPO only (Guard OFF) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Core Static** | `post` | **2/2 (20.3s, 0.75m)** | 2/2 (22.9s, 0.51m) | 2/2 (22.8s, 0.51m) | 2/2 (21.5s, 0.89m) |
| **Core Static** | `open_box` | **2/2 (21.9s, 0.97m)** | 2/2 (23.7s, 0.51m) | 2/2 (23.5s, 0.51m) | 2/2 (22.9s, 1.38m) |
| **Core Static** | `aisle_narrow` | **2/2 (20.5s, 0.35m)** | 2/2 (24.6s, 0.42m) | 2/2 (24.5s, 0.42m) | 0/2 (2c) |
| **Core Static** | `rack_end` | **2/2 (21.3s, 0.25m)** | 2/2 (25.7s, 0.46m) | 2/2 (25.7s, 0.46m) | 2/2 (26.4s, 0.03m) |
| **Hard Static** | `dead_end` | **2/2 (19.6s, 0.24m)** | 2/2 (23.9s, 0.48m) | 2/2 (23.8s, 0.47m) | 2/2 (14.4s, 0.04m) |
| **Hard Static** | `blocked_aisle` | **2/2 (24.3s, 0.22m)** | 2/2 (32.5s, 0.35m) | 2/2 (35.5s, 0.36m) | 0/2 (2c) |
| **Hard Static** | `aisle_tight` | **2/2 (20.4s, 0.09m)** | 2/2 (33.9s, 0.14m) | 1/2 (1 abort) | 0/2 (2c) |
| **Moving** | `headon` | **2/2 (23.8s, 0.45m)** | 2/2 (27.0s, 0.21m) | 2/2 (26.4s, 0.21m) | 2/2 (24.3s, 0.23m) |
| **Moving** | `cross_fast` | **2/2 (25.3s, 0.74m)** | 2/2 (27.8s, 0.67m) | 2/2 (28.1s, 0.66m) | 0/2 (2c) |
| **Moving** | `cross` | **2/2 (31.6s, 0.11m)** | 2/2 (30.7s, 0.44m) | 2/2 (29.2s, 0.35m) | 2/2 (24.5s, 0.18m) |
| **Stress** | `sweeper` | **2/2 (26.2s, 0.18m)** | 1/2 (1c, 0.00m) | 1/2 (1c, 0.00m) | 2/2 (24.8s, 0.08m) |
| **Stress** | `overtaken` | **2/2 (35.2s, 0.16m)** | 0/2 (2c, 0.00m) | 0/2 (2c, 0.00m) | 2/2 (26.1s, 0.28m) |
| **Stress** | `busy` (10 carts) | 1/2 (83.0s on s=0, 1c) | **2/2 (103.6s, 0.14m)** | **2/2 (70.2s, 0.25m)** | **2/2 (54.3s, 0.03m)** |

---

## 4. Speed, Safety & Zero-Guard Independence

![Arrival Speed and Failure Breakdown](03_speed_and_safety.png)

- **`24/24` (100%) across all 12 static, tight-gap, and dynamic aisle scenes** vs ROS Guard ON's `21/24` and ROS Guard OFF's `20/24`.
- **Faster than ROS on 11 of 12 scenes** (`sweeper` `26s` vs `47s`, `aisle_tight` `20s` vs `34s`, `blocked_aisle` `24s` vs `33s`, `dead_end` `20s` vs `24s`, `rack_end` `21s` vs `26s`).
- **Zero guard dependence:** `Pred A* + PPO` runs completely guard-free (`0` interventions) with **3× fewer contacts** than ROS (`1` vs `3`), while ROS still suffers 3 physical contacts despite **89 guard interventions**.

---

## 5. Hard-Map Trajectories (Seed 0)

![Hard-Map Trajectories](04_hard_trajectories.png)

- **`aisle_tight`:** Smart tight-gap A\* + PPO threads the `0.70 m` gap cleanly in `20.4 s`, while `PPO only` hits the wall at `7 s`.
- **`blocked_aisle`:** `Pred A* + PPO` commits smoothly down the lower bypass in `24.3 s` (`0.22 m` clearance); `PPO only` crashes into the upper shelf.
- **`overtaken`:** Pure-lidar `RadialPredictivePlanner` tracks the `0.5 m/s` cart approaching from behind and bends the route laterally to `y = -0.65 m` (`0.19 m` clearance) while the cart passes — where ROS Navfn + DWA got rear-ended (`0/2`).
- **`sweeper`:** Smooth radial soft-cost A\* + PPO curves around the oscillating `0.5 m/s` sweeper (`26.2 s`, `0.19 m` clearance, `2/2` vs ROS `1/2`).

---

## 6. Running Live in Unity (with PPO ↔ DWA Toggle)

```bash
roslaunch unity_slam_example unity_slam_example.launch \
  scratch_policy:=/home/taivo/uc2_ws/UC2-Warehouse-Goods-Transportation/learning/runs/ppo/uc2-ppo-f75a8a232067/best.onnx \
  allow_switch:=true initial_controller:=ppo
```
