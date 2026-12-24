"""Unit and integration tests for Step 12 rewards, arrival rules, and episode endings."""

import math

import numpy as np
import pytest

from uc2_learning.env.rewards import ArrivalChecker, RewardCalculator
from uc2_learning.env.warehouse_env import WarehouseEnv


def test_arrival_checker_wrong_yaw_and_drive_through():
    chk = ArrivalChecker(pos_tol=0.25, yaw_tol=0.25, v_tol=0.02, w_tol=0.02, settle_steps=3)

    # Wrong yaw at goal position -> never arrives
    for _ in range(5):
        arrived, cnt = chk.update(pos_err=0.05, yaw_err=0.6, v_meas=0.0, w_meas=0.0)
        assert arrived is False and cnt == 0

    # Driving through goal too fast -> never arrives
    for _ in range(5):
        arrived, cnt = chk.update(pos_err=0.05, yaw_err=0.0, v_meas=0.15, w_meas=0.0)
        assert arrived is False and cnt == 0

    # Settled for 2 ticks -> not yet; 3rd tick -> arrives
    assert chk.update(0.10, 0.10, 0.01, 0.01) == (False, 1)
    assert chk.update(0.10, 0.10, 0.01, 0.01) == (False, 2)
    assert chk.update(0.10, 0.10, 0.01, 0.01) == (True, 3)


def test_simultaneous_collision_at_arrival_and_justified_wait_vs_stall():
    rc = RewardCalculator()
    rc.reset((0.0, 0.0))

    # Simultaneous arrival + contact -> contact (-100) wins, arrival (+100) NOT awarded
    tot, comp, _ = rc.step(
        elapsed_s=0.1,
        curr_xy=(1.0, 0.0),
        prev_geodesic=0.2,
        curr_geodesic=0.05,
        prev_pos_err=0.2,
        curr_pos_err=0.05,
        prev_yaw_err=0.1,
        curr_yaw_err=0.05,
        curr_action=(0.0, 0.0),
        min_clearance=0.0,
        v_meas=0.0,
        w_meas=0.0,
        w_req=0.0,
        traffic_wait=False,
        guard_intervened=False,
        contact=True,
        arrived=True,
    )
    assert comp["contact"] == -100.0
    assert comp["arrival"] == 0.0
    assert tot < -90.0

    # Justified traffic wait over 2 s is exempt from stall penalty
    rc.reset((0.0, 0.0))
    for k in range(20):
        _, c_wait, stalled = rc.step(
            elapsed_s=(k + 1) * 0.1,
            curr_xy=(0.0, 0.0),
            prev_geodesic=5.0,
            curr_geodesic=5.0,
            prev_pos_err=5.0,
            curr_pos_err=5.0,
            prev_yaw_err=0.0,
            curr_yaw_err=0.0,
            curr_action=(0.0, 0.0),
            min_clearance=0.8,
            v_meas=0.0,
            w_meas=0.0,
            w_req=0.0,
            traffic_wait=True,
            guard_intervened=False,
            contact=False,
            arrived=False,
        )
        assert stalled is False
        assert c_wait["stall"] == 0.0

    # Non-traffic lack of progress > 1 s with clear route triggers stall penalty (-1 * 0.1)
    rc.reset((0.0, 0.0))
    stall_penalties = []
    for k in range(20):
        _, c_stall, stalled = rc.step(
            elapsed_s=(k + 1) * 0.1,
            curr_xy=(0.0, 0.0),
            prev_geodesic=5.0,
            curr_geodesic=5.0,
            prev_pos_err=5.0,
            curr_pos_err=5.0,
            prev_yaw_err=0.0,
            curr_yaw_err=0.0,
            curr_action=(0.0, 0.0),
            min_clearance=0.8,
            v_meas=0.0,
            w_meas=0.0,
            w_req=0.0,
            traffic_wait=False,
            guard_intervened=False,
            contact=False,
            arrived=False,
        )
        if stalled:
            stall_penalties.append(c_stall["stall"])
    assert len(stall_penalties) >= 5
    assert stall_penalties[-1] == pytest.approx(-0.1)


def test_dead_end_reverse_escape_detour_and_time_limit_truncation():
    # In dead_end, robot faces +x wall at x=1.2; goal is at (-2.5, 2.5). Reversing (-1, 0) yields positive progress!
    env = WarehouseEnv(scene="dead_end", obs_mode="vector", scan_noise=0.0, guard_enabled=True)
    env.reset(seed=0)
    progress_sum = 0.0
    for _ in range(15):
        _obs, _rew, term, trunc, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
        assert not term and not trunc
        progress_sum += info["reward_components"]["progress"]
        assert info["reward_components"]["stall"] == 0.0
    assert progress_sum > 0.1

    # External time limit truncates with TimeLimit.truncated=True and terminated=False
    env_t = WarehouseEnv(scene="empty_aisle", obs_mode="full", time_limit=0.5, scan_noise=0.0)
    env_t.reset(seed=0)
    for k in range(5):
        obs, _r, term, trunc, info = env_t.step(np.array([0.0, 0.0], dtype=np.float32))
        if k < 4:
            assert not term and not trunc
        else:
            assert term is False
            assert trunc is True
            assert info["TimeLimit.truncated"] is True
            assert info["terminal_reason"] == "time_limit"
            assert obs["vector"].shape == (4, 128)


def test_moving_contact_wins_on_third_settle_decision():
    env = WarehouseEnv(scene="headon", obs_mode="vector")
    pose = (8.61, 0.0, 0.0)
    env.reset(seed=11, options={"start_pose": pose, "goal_pose": pose})
    for _ in range(2):
        assert not env.step([0, 0])[2]
    _, reward, terminated, truncated, info = env.step([0, 0])
    assert terminated and not truncated
    assert info["terminal_reason"] == "contact" and not info["arrived"]
    assert info["mover_clearance"] == 0.0 and reward < -99
    assert info["reward_components"]["arrival"] == 0.0
