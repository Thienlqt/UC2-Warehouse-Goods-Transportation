"""Unit and integration tests for Step 8 (robot/sensors/traffic) and Step 9 (goals/maps/reference)."""

import math
import random

import numpy as np
import pytest

from uc2_learning.env.geometry import (
    RADIUS,
    box_clearance,
    box_points,
    box_range,
    cast_scan,
    guard_twist,
    position_after,
    safe_time,
    scan_points,
    stall_report,
    traffic_blocking,
)
from uc2_learning.env.maps import GoalSampler, OccupancyMap
from uc2_learning.env.reference_controller import PythonApproxController, astar_path
from uc2_learning.env.traffic import SCENES, Traffic, overlap
from uc2_learning.env.warehouse_env import WarehouseEnv


def test_factored_geometry_and_cast_scan_match_original_fixtures():
    # Compare vectorized cast_scan against scalar box_range on open_box
    boxes = SCENES["open_box"]["boxes"]
    ranges_vec = cast_scan(0.0, 0.0, 0.3, boxes, noise=0.0)
    for i in range(360):
        ang = 0.3 + math.radians(i)
        hits = [d for d in (box_range(0.0, 0.0, ang, b) for b in boxes) if d is not None]
        expected = min(hits) if hits else float("inf")
        if math.isinf(expected):
            assert math.isinf(ranges_vec[i])
        else:
            assert ranges_vec[i] == pytest.approx(expected, abs=1e-11)

    # Original stall_report & traffic_blocking checks
    cart = box_points((2.0, 0.0, 0.3, 0.3))
    assert traffic_blocking(0, 0, 0.0, [cart])
    assert not traffic_blocking(0, 0, math.pi, [cart])
    assert stall_report([(0.0, 0.0, 0.0, 0.2, False), (1.0, 0.2, 0.0, 0.0, False), (5.5, 0.2, 0.0, 0.2, False)], (10.0, 0.0))["stalls_over_3s"] == 1

    # Original Traffic determinism & collision-free checks
    t1 = Traffic(3)
    t2 = Traffic(3)
    for _ in range(50):
        t1.step(0.1, (100.0, 100.0))
        t2.step(0.1, (100.0, 100.0))
    assert t1.boxes() == t2.boxes()
    assert not any(overlap(c, s) for c in t1.boxes() for s in SCENES["busy"]["boxes"])

    # Original guard_math checks
    assert position_after(0.2, 0.0, 1.0) == pytest.approx((0.2, 0.0))
    pts = scan_points([1.0, float("inf"), 0.05, 2.0], -math.pi / 2, math.pi / 2, 0.12, 3.5, x=0.1, yaw=math.pi / 2)
    assert pts.shape == (2, 2)
    assert safe_time(np.array([[0.41, y] for y in np.arange(-0.5, 0.51, 0.02)]), 0.2, 0.0, 0.22, 1.2, 0.1, 6) == pytest.approx(0.9)
    assert guard_twist(0.2, 0.0, np.array([[3.0, 0.0]] * 10)) == (0.2, 0.0)
    assert box_clearance(0.0, 0.0, (1.0, 0.0, 0.5, 0.5)) == pytest.approx(0.5)


def test_step8_deterministic_seed_replay_and_reset_isolation():
    for scene in ("empty_aisle", "open_box", "cross", "busy"):
        env_a = WarehouseEnv(scene=scene, obs_mode="full", map_mode="known")
        env_b = WarehouseEnv(scene=scene, obs_mode="full", map_mode="known")
        obs_a0, info_a0 = env_a.reset(seed=7)
        obs_b0, info_b0 = env_b.reset(seed=7)
        np.testing.assert_array_equal(obs_a0["vector"], obs_b0["vector"])
        np.testing.assert_array_equal(obs_a0["map"], obs_b0["map"])
        assert info_a0["privileged_labels"] == info_b0["privileged_labels"]

        actions = [np.array([0.8, 0.1], dtype=np.float32) for _ in range(15)]
        for act in actions:
            oa, ra, ta, tra, ia = env_a.step(act)
            ob, rb, tb, trb, ib = env_b.step(act)
            np.testing.assert_array_equal(oa["vector"], ob["vector"])
            np.testing.assert_array_equal(oa["map"], ob["map"])
            assert ra == rb
            assert ta == tb and tra == trb
            assert ia["contact"] == ib["contact"]
            assert ia["privileged_labels"] == ib["privileged_labels"]
            assert env_a.get_robot_pose() == env_b.get_robot_pose()

        # Reset after moving must clear velocity, elapsed time, and match fresh env
        obs_a_reset, _ = env_a.reset(seed=7)
        np.testing.assert_array_equal(obs_a_reset["vector"], obs_a0["vector"])
        assert env_a.get_robot_pose() == (0.0, 0.0, 0.0)


def test_step9_goal_modes_scan_map_and_reference_isolation():
    occ = OccupancyMap.from_boxes(SCENES["rack_end"]["boxes"], (-2.0, -4.0, 8.0, 6.0), resolution=0.1)
    rng = random.Random(42)

    s_b, g_b = GoalSampler.sample("behind", SCENES["empty_aisle"], occ_map=occ, rng=rng)
    assert math.hypot(g_b[0] - s_b[0], g_b[1] - s_b[1]) > 0.5
    # Behind means relative dx < 0 or initial yaw flipped away from goal
    dx, dy = g_b[0] - s_b[0], g_b[1] - s_b[1]
    assert (math.cos(s_b[2]) * dx + math.sin(s_b[2]) * dy) < 0.0

    s_s, g_s = GoalSampler.sample("across_shelf", SCENES["rack_end"], occ_map=occ, rng=rng)
    df = occ.compute_distance_field((g_s[0], g_s[1]), RADIUS)
    assert math.isfinite(occ.sample_distance(df, s_s[0], s_s[1]))

    s_blk, g_blk = GoalSampler.sample("blocked", SCENES["open_box"], occ_map=occ, rng=rng)
    assert (g_blk[0], g_blk[1]) == (3.5, 0.0)

    # Scan-built occupancy clears free space and marks walls
    scan_env = WarehouseEnv(scene="open_box", obs_mode="full", map_mode="scan_built", scan_noise=0.0)
    obs_scan, _ = scan_env.reset(seed=0)
    assert obs_scan["map"].shape == (4, 64, 64)
    assert np.any(obs_scan["map"][0] == 255)  # box face detected in scan-built map

    # Reference controller works independently without touching policy observations
    ref = PythonApproxController()
    assert ref.label == "Python approximation"
    clear_occ = OccupancyMap.from_boxes([], (-2.0, -2.0, 10.0, 2.0), resolution=0.1)
    clear_scan = cast_scan(0.0, 0.0, 0.0, [], noise=0.0)
    v_clear, _w_clear = ref.command(clear_occ, (0.0, 0.0, 0.0), (5.0, 0.0), clear_scan)
    assert v_clear > 0.05

    blocked_boxes = [(0.55, 0.0, 0.05, 1.5), (-0.55, 0.0, 0.05, 1.5), (0.0, 0.55, 0.6, 0.05), (0.0, -0.55, 0.6, 0.05)]
    blocked_occ = OccupancyMap.from_boxes(blocked_boxes, (-2.0, -2.0, 2.0, 2.0), resolution=0.1)
    assert astar_path(blocked_occ, (0.0, 0.0), (1.5, 0.0)) == []
    blocked_scan = cast_scan(0.0, 0.0, 0.0, blocked_boxes, noise=0.0)
    assert ref.command(blocked_occ, (0.0, 0.0, 0.0), (1.5, 0.0), blocked_scan) == (0.0, 0.0)

    # Disabling reference controller leaves WarehouseEnv observations identical
    env1 = WarehouseEnv(scene="open_box", obs_mode="full", map_mode="known")
    env2 = WarehouseEnv(scene="open_box", obs_mode="full", map_mode="known")
    o1, _ = env1.reset(seed=5)
    o2, _ = env2.reset(seed=5)
    _ = ref.command(env1.get_observable_map(), env1.get_robot_pose(), env1.get_goal_pose()[:2], np.full(360, np.inf))
    o1_next, _, _, _, _ = env1.step(np.array([0.5, 0.0], dtype=np.float32))
    o2_next, _, _, _, _ = env2.step(np.array([0.5, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(o1["vector"], o2["vector"])
    np.testing.assert_array_equal(o1_next["vector"], o2_next["vector"])
    np.testing.assert_array_equal(o1_next["map"], o2_next["map"])

    # High-resolution scan-built map clears open wedges without radial aliasing stripes
    hi_map = OccupancyMap(-10.0, -10.0, 600, 400, resolution=0.05, initial_value=-1)
    open_ranges = cast_scan(0.0, 0.0, 0.0, SCENES["open_box"]["boxes"], noise=0.0)
    hi_map.update_from_scan(0.0, 0.0, 0.0, open_ranges, max_ray_range=12.0)
    cx, cy = hi_map.world_to_cell(5.11, -0.72)
    assert np.all(hi_map.grid[cy - 3 : cy + 4, cx - 3 : cx + 4] == 0)
    sx, sy = hi_map.world_to_cell(5.5, 0.0)
    assert hi_map.grid[sy, sx] == -1  # occluded shadow behind (3.5, 0.0) box stays unknown
    fx, fy = hi_map.world_to_cell(3.25, 0.0)
    assert np.any(hi_map.grid[fy - 1 : fy + 2, fx - 1 : fx + 2] == 100)


def test_automatic_resets_advance_and_explicit_reseed_repeats():
    env = WarehouseEnv(goal_mode="random", time_limit=0.1, obs_mode="vector")

    def sequence():
        episodes = []
        for seed in (11, None, None):
            obs, info = env.reset(seed=seed)
            assert abs(info["start_pose"][1]) < 1.5 and abs(info["goal_pose"][1]) < 1.5
            episodes.append((info, obs.tobytes()))
            assert env.step([0, 0])[3]
        return episodes

    first = sequence()
    assert len({info["goal_pose"] for info, _ in first}) == 3
    assert first == sequence()
    _, info = env.reset(options={"traffic_seed": 100, "goal_seed": 300})
    assert info["traffic_seed"] == 100 and info["goal_seed"] == 300


def test_episode_map_override_and_restore():
    env = WarehouseEnv(map_mode="known", obs_mode="vector")
    env.reset(seed=11, options={"map_mode": "scan_built"})
    before = env.get_observable_map().grid
    for _ in range(15):
        env.step([1, 0])
    assert not np.array_equal(before, env.get_observable_map().grid)
    env.reset(seed=11)
    assert np.all(env.get_observable_map().grid >= 0)
    with pytest.raises(ValueError, match="map_mode"):
        env.reset(options={"map_mode": "typo"})


def test_geodesic_distances_and_reference_cannot_pass_through_blocked_corners():
    grid = OccupancyMap(0, 0, 12, 1, resolution=0.1, initial_value=0)
    d = grid.compute_distance_field((0.05, 0.05), inflation_radius=0)
    np.testing.assert_allclose(d[0], np.arange(12) * 0.1)
    grid = OccupancyMap(0, 0, 2, 2, resolution=1, initial_value=0)
    grid.grid[0, 1] = grid.grid[1, 0] = 100
    assert math.isinf(grid.compute_distance_field((1.5, 1.5))[0, 0])
    assert not astar_path(grid, (0.5, 0.5), (1.5, 1.5))


def test_ppo_seed_is_independent_of_traffic_partition():
    env = WarehouseEnv(scene="busy", obs_mode="vector", traffic_split="train")
    for seed in (11, None, None):
        _, info = env.reset(seed=seed)
        assert 100 <= info["traffic_seed"] <= 799
    with pytest.raises(ValueError, match="outside train"):
        env.reset(options={"traffic_seed": 900})


def test_small_box_inside_footprint_and_rotated_clearance():
    from uc2_learning.env.geometry import body_clearance

    assert body_clearance(0, 0, 0, [(-0.10, 0, 0.005, 0.005)]) == 0
    assert body_clearance(0, 0, math.pi / 2, [(0, 0.3, 0.1, 0.05)]) == pytest.approx(0.181)
    assert body_clearance(0, 0, 0, [(0, 0.2, 0.001, 0.047)]) == 0
