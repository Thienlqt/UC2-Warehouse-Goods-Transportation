"""Unit and integration tests for Step 10 continuous control scaling and safety guard."""

import math

import numpy as np
import pytest

from uc2_learning.env.control import apply_guard, safe_scale_action, scale_action
from uc2_learning.env.geometry import cast_scan
from uc2_learning.env.warehouse_env import WarehouseEnv


def test_action_scaling_clipping_and_invalid_rejection():
    # Canonical 5 examples from plan2.md Step 10
    v, w, _ = scale_action([1.0, 0.0])
    assert v == pytest.approx(0.35) and w == pytest.approx(0.0)

    v, w, _ = scale_action([0.5, 0.6])
    assert v == pytest.approx(0.175) and w == pytest.approx(0.42)

    v, w, _ = scale_action([0.0, -1.0])
    assert v == pytest.approx(0.0) and w == pytest.approx(-0.70)

    v, w, _ = scale_action([0.0, 1.0])
    assert v == pytest.approx(0.0) and w == pytest.approx(0.70)

    v, w, _ = scale_action([-1.0, 0.4])
    assert v == pytest.approx(-0.05) and w == pytest.approx(0.28)

    v, w, _ = scale_action([0.0, 0.0])
    assert v == 0.0 and w == 0.0

    # Clipping out-of-range commands
    v, w, clipped = scale_action([-3.0, 2.5])
    assert clipped.tolist() == [-1.0, 1.0]
    assert v == pytest.approx(-0.05) and w == pytest.approx(0.70)

    # Non-finite rejection before scaling
    for bad in ([float("nan"), 0.0], [0.0, float("inf")], [float("-inf"), 0.0]):
        with pytest.raises(ValueError):
            scale_action(bad)
        v_s, w_s, _, valid, reason = safe_scale_action(bad)
        assert (v_s, w_s) == (0.0, 0.0)
        assert valid is False
        assert "Non-finite" in reason


def test_reversing_beyond_0_15m_allowed_in_rl_and_guard_stops_at_wall():
    # Clear reverse for 5.0 s at -0.05 m/s -> moves > 0.20 m backward without forced in-place spin
    env = WarehouseEnv(scene="empty_aisle", obs_mode="vector", scan_noise=0.0, guard_enabled=True)
    env.reset(seed=0)
    for _ in range(50):
        _obs, _r, term, trunc, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
        assert not term and not trunc
        assert info["command"]["guarded_cmd"][0] == pytest.approx(-0.05)
        assert info["command"]["guarded_cmd"][1] == pytest.approx(0.0)
    rx, ry, ryaw = env.get_robot_pose()
    assert rx < -0.20
    assert abs(ry) < 1e-6 and abs(ryaw) < 1e-6

    # Guard stop before a wall & watchdog/cancellation checks
    wall_scan = cast_scan(0.0, 0.0, 0.0, [(0.30, 0.0, 0.05, 1.0)], noise=0.0)
    vg, wg, intervened, reason = apply_guard(0.20, 0.0, wall_scan, radius=0.25)
    assert intervened is True
    assert reason == "guard_limit"
    assert vg == 0.0 and wg == 0.0

    vg_c, wg_c, int_c, r_c = apply_guard(0.20, 0.0, np.full(360, np.inf), cancelled=True)
    assert (vg_c, wg_c, int_c, r_c) == (0.0, 0.0, True, "cancelled")

    vg_w, wg_w, int_w, r_w = apply_guard(0.20, 0.0, np.full(360, np.inf), watchdog_expired=True)
    assert (vg_w, wg_w, int_w, r_w) == (0.0, 0.0, True, "watchdog")


def test_invalid_action_is_safe_and_loggable():
    import json

    env = WarehouseEnv(obs_mode="vector")
    env.reset(seed=1)
    for action in ([None, 1], ["bad", 0], [float("nan"), 0], [0], [[1], 0]):
        command = env.step(action)[4]["command"]
        assert not command["action_valid"] and command["raw_action"] is None
        assert command["guarded_cmd"] == (0.0, 0.0)
        json.dumps(command, allow_nan=False)


def test_current_speed_wall_braking_and_turn_limits():
    from uc2_learning.evaluation.sim_ros_check import current_limit_maneuvers, run_python_maneuvers

    results = run_python_maneuvers(current_limit_maneuvers())
    assert results["straight"]["final_v"] == pytest.approx(.35, abs=.001)
    assert results["reverse"]["final_v"] == pytest.approx(-.05, abs=.001)
    assert results["in_place_left"]["final_w"] == pytest.approx(.70, abs=.001)
    assert results["in_place_right"]["final_w"] == pytest.approx(-.70, abs=.001)
    braking = results["braking_guard_wall"]
    assert not braking["contact"] and braking["min_body_clearance_m"] > 0
    assert braking["first_guard_intervention_s"] is not None
    assert braking["final_v"] < .02


def test_ros_unity_and_headless_navigation_caps_match():
    from pathlib import Path
    import re

    import yaml

    from uc2_learning.limits import VELOCITY_LIMITS

    repo = Path(__file__).resolve().parents[2]
    learning = repo / "learning"
    ros = repo / "catkin_ws/src/unity_slam_example/config"
    dwa = yaml.safe_load((ros / "move_base.yaml").read_text())["DWAPlannerROS"]
    rl = yaml.safe_load((ros / "learning.yaml").read_text())["rl_navigation"]
    assert dwa["max_vel_trans"] == VELOCITY_LIMITS["max_vel_x"]
    for config in ("ppo", "evaluation", "smoke", "world_model"):
        sim = yaml.safe_load((learning / "configs" / f"{config}.yaml").read_text())["simulator"]
        assert {k: sim[k] for k in VELOCITY_LIMITS} == VELOCITY_LIMITS
    assert {k: dwa[k] for k in VELOCITY_LIMITS} == {k: rl[k] for k in VELOCITY_LIMITS} == VELOCITY_LIMITS

    unity = (repo / "UnityProject/Assets/Scripts/AGVController.cs").read_text()
    for field, cap in zip(("RosMaxLinearSpeed", "RosMinLinearSpeed", "RosMaxRotationalSpeed"),
                          ("max_vel_x", "min_vel_x", "max_vel_theta")):
        assert float(re.search(rf"\b{field}\s*=\s*(-?[\d.]+)f", unity)[1]) == VELOCITY_LIMITS[cap]
