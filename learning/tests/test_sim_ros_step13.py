"""Unit tests for Step 13 Python maneuver check, AGVController sign check, and episode replay."""

from pathlib import Path

import pytest

from uc2_learning.limits import LEGACY_VELOCITY_LIMITS
from uc2_learning.evaluation.sim_ros_check import (
    build_motion_comparison,
    inspect_agv_controller,
    render_motion_markdown,
    replay_recorded_episode,
    run_python_maneuvers,
)


def test_python_maneuvers_and_agv_controller_and_replay():
    py_res = run_python_maneuvers()
    assert py_res["straight"]["displacement_m"] > 0.5
    assert py_res["reverse"]["displacement_m"] > 0.17
    assert py_res["in_place_left"]["final_yaw"] > 1.0
    assert py_res["in_place_right"]["final_yaw"] < -1.0
    assert py_res["braking_guard_wall"]["first_guard_intervention_s"] is not None
    assert py_res["braking_guard_wall"]["final_guarded_v"] == pytest.approx(0.0, abs=1e-3)

    repo_root = Path(__file__).resolve().parents[2]
    agv_path = repo_root / "UnityProject" / "Assets" / "Scripts" / "AGVController.cs"
    agv_info = inspect_agv_controller(str(agv_path))
    assert agv_info["negates_ros_angular_for_unity_lhs"] is True
    assert agv_info["sign_verified"] is True
    assert agv_info["wheel_radius_m"] == pytest.approx(0.033)
    assert agv_info["track_width_m"] == pytest.approx(0.288)

    ep_dir = repo_root / "learning" / "runs" / "baseline" / "sample_episode_cross_s0"
    replay_res = replay_recorded_episode(str(ep_dir)) if ep_dir.is_dir() else None
    if replay_res is not None:
        assert replay_res["steps_replayed"] > 100
        assert replay_res["final_pos_error_m"] < 0.5

    report = build_motion_comparison(py_res, None, replay_res, agv_info)
    md = render_motion_markdown(report)
    assert "AGVController.cs" in md
    assert "braking_guard_wall" in md


def test_replay_compares_with_next_observation(monkeypatch):
    from uc2_learning.env.warehouse_env import WarehouseEnv
    from uc2_learning.evaluation import sim_ros_check

    env = WarehouseEnv(obs_mode="vector", scan_noise=0.0, guard_enabled=False,
                       velocity_limits=LEGACY_VELOCITY_LIMITS)
    env.reset(seed=0)
    _, _, _, _, info = env.step([1, 0])
    x, y, yaw = env.get_robot_pose()
    v, w = info["command"]["measured_velocity"]
    steps = [
        {"observation": {"odom": dict(x=0, y=0, yaw=0, vx=0, wz=0)},
         "command_stages": {"guarded_cmd_vel": dict(vx=0.2, wz=0)}},
        {"observation": {"odom": dict(x=x, y=y, yaw=yaw, vx=v, wz=w)}},
    ]
    meta = {"episode_id": "test", "scene": "empty_aisle"}
    monkeypatch.setattr(sim_ros_check, "load_episode", lambda path: (meta, steps, []))
    assert replay_recorded_episode("fixture")["v_rmse_mps"] == 0


def test_unity_response_validation_and_scan_offset():
    import json
    from uc2_learning.env.warehouse_env import WarehouseEnv
    from uc2_learning.evaluation.unity_response import load_runs, score

    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "configs/unity_motor.json").read_text())
    env = WarehouseEnv(scene="open_box", motor_response=model["response"],
                       scan_offset_x=-0.064, scan_noise=0.0,
                       velocity_limits=LEGACY_VELOCITY_LIMITS)
    env.reset(seed=11)
    assert env._last_scan[0] == pytest.approx(3.314)
    for _ in range(30):
        env.step([0, 1])
    assert env.get_robot_pose()[2] == pytest.approx(0.745, abs=0.05)
    folder = root / "results/sim_check"
    if folder.exists():
        runs = load_runs(folder / "unity_validation.csv", json.loads((folder / "guard.json").read_text()))
        results = score(runs, model)
        assert len(results) == 7 and all(row["passed"] for row in results.values())
