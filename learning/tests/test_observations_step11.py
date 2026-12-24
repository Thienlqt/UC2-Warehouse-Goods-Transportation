"""Unit and integration tests for Step 11 shared 128-D + 4x64x64 encoder and recording migration."""

import math
from pathlib import Path

import numpy as np
import pytest

from uc2_learning.data.episode import (
    EpisodeWriter,
    SCHEMA_VERSION_RL,
    classify_command_stages,
    make_command_stage,
    reconstruct_v2_from_v1_step,
)
from uc2_learning.data.manifest import build_run_manifest, default_repo_root, verify_manifest
from uc2_learning.data.replay import format_command_trace, load_episode, verify_episode
from uc2_learning.env.geometry import Track
from uc2_learning.env.maps import OccupancyMap, VisitMap
from uc2_learning.env.observations import (
    ObservationHistory,
    VectorNormalizer,
    encode_ego_map_4x64x64,
    encode_frame_128,
    encode_lidar_72,
)
from uc2_learning.env.warehouse_env import WarehouseEnv


def test_encode_128_and_ego_map_rotation_thin_walls_and_track_loss():
    # Unusable scans rejected, +inf treated as no-hit (1.0)
    with pytest.raises(ValueError):
        encode_lidar_72([])
    with pytest.raises(ValueError):
        encode_lidar_72([float("nan")] * 360)
    with pytest.raises(ValueError):
        encode_lidar_72([0.05] * 360)

    clear_scan = np.full(360, np.inf, dtype=np.float64)
    vec72 = encode_lidar_72(clear_scan)
    assert vec72.shape == (72,) and vec72.dtype == np.float32
    assert np.allclose(vec72, 1.0)

    # Goal rotation & odom->base track velocity rotation
    tracks_odom = [
        ("10", Track(x=2.0, y=3.0, yaw=0.0, length=1.0, width=0.5, vx=0.0, vy=0.5, label="obstacle", score=0.9)),
        ("2", Track(x=1.0, y=1.0, yaw=0.0, length=0.4, width=0.4, vx=0.4, vy=0.0, label="obstacle", score=0.8)),
    ]
    # Robot at (1, 1) facing +y (yaw = pi/2)
    vec = encode_frame_128(
        scan_ranges=clear_scan,
        odom_vx=0.15,
        odom_wz=-0.2,
        robot_pose_map=(1.0, 1.0, math.pi / 2),
        goal_pose_map=(1.0, 5.0, math.pi / 2),
        tracks_odom=tracks_odom,
        robot_pose_odom=(1.0, 1.0, math.pi / 2),
        prev_guarded_cmd=(0.1, -0.05),
    )
    assert vec.shape == (128,) and vec.dtype == np.float32 and np.all(np.isfinite(vec))
    # Goal is 4 m directly ahead in base_link (+x_base = 4, y_base = 0, yaw_err = 0 -> sin=0, cos=1)
    assert vec[72:74].tolist() == pytest.approx([0.15, -0.2], abs=1e-5)
    assert vec[74:78].tolist() == pytest.approx([4.0, 0.0, 0.0, 1.0], abs=1e-5)
    # Closest track is id "2" at (1, 1) -> dist 0 -> base (0, 0), vx_odom=0.4 rotated by -pi/2 -> (0, -0.4)
    assert vec[78:86].tolist() == pytest.approx([0.0, 0.0, 0.0, -0.4, 0.4, 0.4, 0.8, 1.0], abs=1e-5)
    # Second track is id "10" at (2, 3) -> rel_odom (1, 2) rotated by -pi/2 -> base (2, -1); vel (0, 0.5) -> base (0.5, 0)
    assert vec[86:94].tolist() == pytest.approx([2.0, -1.0, 0.5, 0.0, 1.0, 0.5, 0.9, 1.0], abs=1e-5)
    # Slots 3..6 zero-padded on track loss
    assert np.all(vec[94:126] == 0.0)
    assert vec[126:128].tolist() == pytest.approx([0.1, -0.05], abs=1e-5)

    # Frame stack clears on reset
    hist = ObservationHistory()
    s1 = hist.push(vec)
    assert s1.shape == (4, 128)
    np.testing.assert_array_equal(s1[0], s1[3])
    hist.reset()
    assert np.all(hist.stacked() == 0.0)

    # Normalizer fits on training vectors
    norm = VectorNormalizer().fit(np.stack([vec, vec * 2.0]))
    out_n = norm.transform(vec)
    assert out_n.shape == (128,) and np.all(np.isfinite(out_n))

    # Thin wall survival in conservative 4x64x64 ego map
    thin_wall_occ = OccupancyMap.from_boxes([(5.0, 0.0, 0.025, 2.0)], (-5.0, -5.0, 15.0, 5.0), resolution=0.05)
    vis = VisitMap.matching(thin_wall_occ)
    vis.mark(0.0, 0.0, increment=100)
    ego = encode_ego_map_4x64x64(
        thin_wall_occ.grid,
        (thin_wall_occ.origin_x, thin_wall_occ.origin_y),
        thin_wall_occ.resolution,
        vis.grid,
        (0.0, 0.0, 0.0),
        (10.0, 0.0),
        extent_m=40.0,
        size=64,
    )
    assert ego.shape == (4, 64, 64) and ego.dtype == np.uint8
    assert np.any(ego[0] == 255)  # 0.05 m wall survived 0.625 m/px downsampling!
    assert np.any(ego[2] == 255)  # goal pixel marked
    assert np.any(ego[3] == 100)  # visit pixel marked


def test_privileged_labels_do_not_change_env_observations():
    env_a = WarehouseEnv(scene="cross", obs_mode="full", scan_noise=0.0)
    env_b = WarehouseEnv(scene="cross", obs_mode="full", scan_noise=0.0)
    oa, ia = env_a.reset(seed=3)
    ob, ib = env_b.reset(seed=3)
    # Perturb returned label dicts (simulating changed privileged metadata)
    ia["privileged_labels"]["actors"][0]["x"] += 999.0
    np.testing.assert_array_equal(oa["vector"], ob["vector"])
    np.testing.assert_array_equal(oa["map"], ob["map"])


def test_recording_migration_legacy_replay_and_rl_schema(tmp_path):
    # Legacy v1.0 baseline episode still verifies & reconstructs v2 vector when complete
    sample_dir = Path(__file__).resolve().parents[1] / "runs" / "baseline" / "sample_episode_cross_s0"
    if sample_dir.is_dir():
        summary = verify_episode(str(sample_dir))
        assert summary["num_steps"] > 10
        _, steps, _ = load_episode(str(sample_dir))
        rec_ok = reconstruct_v2_from_v1_step(steps[10])
        assert rec_ok["reconstructed"] is True
        assert len(rec_ok["vector_128"]) == 128

    # Incomplete record (missing TF) is flagged baseline_only
    incomplete = {"observation": {"scan": {"ranges": [1.0] * 360}, "odom": {"vx": 0.0, "wz": 0.0}, "tf": {}}}
    rec_bad = reconstruct_v2_from_v1_step(incomplete)
    assert rec_bad["reconstructed"] is False
    assert rec_bad["baseline_only"] is True

    # v2.0 RL episode with absent DWA and Navfn messages verifies cleanly
    rl_dir = tmp_path / "rl_ep"
    writer = EpisodeWriter(
        str(rl_dir),
        {
            "episode_id": "rl_ep_1",
            "parent_scenario_id": "train_empty_100",
            "split": "train",
            "scene": "empty_aisle",
            "seed": 100,
            "scan_noise_seed": 0,
            "map": {"mode": "known", "resolution": 0.1},
            "source_simulator": "warehouse_env",
            "software_revision": "test",
            "model_hashes": {"ppo_policy": "abc", "world_model": ""},
            "decision_period_s": 0.1,
            "schema_version": SCHEMA_VERSION_RL,
            "navigation_mode": "rl",
        },
    )
    for k in range(4):
        t = 100.0 + k * 0.1
        rl_cmd = make_command_stage(0.20, 0.0, t - 0.01, 10.0 + k, t)
        grd_cmd = make_command_stage(0.20, 0.0, t - 0.005, 10.002 + k, t)
        cmd = classify_command_stages(
            dwa=None,
            selected=rl_cmd,
            nav=None,
            guarded=grd_cmd,
            decision_sim_time=t,
            navigation_mode="rl",
            raw_action=[1.0, 0.0],
            scaled_request=(0.20, 0.0),
        )
        assert cmd["match_ambiguous"] is False
        obs = {
            "scan": {"ranges": [float("inf")] * 360},
            "odom": {"x": k * 0.02, "y": 0.0, "yaw": 0.0, "vx": 0.2, "wz": 0.0},
            "route": None,
            "goal": {"x": 5.0, "y": 0.0, "yaw": 0.0},
            "tracked_boxes": [],
            "normalized_features": [1.0] * 128,
            "messages_meta": {
                "odom": {"acquisition_time": t - 0.005, "receipt_time": t - 0.002, "age": 0.005, "missing": False}
            },
        }
        writer.append_step(t, 1.0 + k * 0.1, obs, cmd, {"contact": False, "traffic_wait": False, "stall": False}, {"sim_robot_pose": {"x": k * 0.02}})
    writer.finalize(goal_result="succeeded", terminal_reason="goal_reached")

    rl_summary = verify_episode(str(rl_dir))
    assert rl_summary["navigation_mode"] == "rl"
    assert rl_summary["ambiguous_steps"] == 0
    _, rl_steps, _ = load_episode(str(rl_dir))
    assert "rl=(+0.200, +0.000)" in format_command_trace(rl_steps[0])

    # Manifest accepts navigation_mode="rl"
    rl_manifest = build_run_manifest(default_repo_root(), navigation_mode="rl")
    assert verify_manifest(rl_manifest, default_repo_root()) == []


def test_recorder_maps_reproduce_simulator_visits_and_reset_on_geometry_change():
    import base64
    import json
    import zlib
    from uc2_learning.data.map_record import EpisodeMaps, decode_ego_map

    env = WarehouseEnv(scene="open_box")
    obs, _ = env.reset(seed=11)
    grid = env.get_observable_map()
    payload = dict(frame_id="map", resolution=grid.resolution, width=grid.width, height=grid.height,
                   origin_xy=[grid.origin_x, grid.origin_y], grid=grid.grid)
    maps = EpisodeMaps()
    goal = dict(zip(("x", "y", "yaw"), env.get_goal_pose()))
    for i in range(5):
        pose = dict(zip(("x", "y", "yaw"), env.get_robot_pose()))
        update = json.loads(json.dumps(maps.record(payload, 1, pose, goal)))
        np.testing.assert_array_equal(decode_ego_map(update), obs["map"])
        assert ("grid_int8_zlib" in update) == (i == 0)
        if not i:
            assert zlib.decompress(base64.b64decode(update["grid_int8_zlib"])) == grid.grid.tobytes()
        obs = env.step([1, 0.3])[0]
    payload["origin_xy"][0] -= 0.5
    changed = maps.record(payload, 2, pose, goal)
    assert decode_ego_map(changed)[3].max() == 15
    assert "ego_map_zlib" not in maps.record(payload, 2, None, goal)
