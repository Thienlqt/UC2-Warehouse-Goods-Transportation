#!/usr/bin/env bash
# Launch live closed-loop Pred A* + PPO in ROS 1 + Unity (with live PPO <-> DWA switch).
# Extra arguments are forwarded to scripts/run_ros.sh / roslaunch (e.g. rviz:=false).
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
policy="$repo/catkin_ws/src/unity_slam_example/models/pred_astar_ppo.onnx"

exec bash "$repo/scripts/run_ros.sh" \
  "scratch_policy:=$policy" \
  allow_switch:=true \
  initial_controller:=ppo \
  "$@"
