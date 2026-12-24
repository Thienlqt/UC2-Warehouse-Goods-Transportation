"""Unit tests for Step 3 episode writing, ambiguity flagging, and replay verification."""

import json
import math

import pytest

from uc2_learning.data.episode import EpisodeWriter, classify_command_stages, make_command_stage
from uc2_learning.data.replay import (
    format_command_trace,
    load_episode,
    replay_episode,
    trace_command,
    verify_episode,
)


def _base_meta():
    return {
        "episode_id": "ep_test_001",
        "parent_scenario_id": "hist_cross_baseline",
        "split": "historical",
        "scene": "cross",
        "seed": 0,
        "scan_noise_seed": 0,
        "map": {"mode": "known_empty_grid", "resolution": 0.05},
        "source_simulator": "scenarios_py",
        "software_revision": "88d91af",
        "model_hashes": {"ppo_policy": "", "world_model": ""},
        "decision_period_s": 0.1,
    }


def test_episode_write_verify_and_replay(tmp_path):
    ep_dir = tmp_path / "ep_001"
    writer = EpisodeWriter(str(ep_dir), _base_meta())

    for k in range(5):
        t = 1000.0 + k * 0.1
        obs = {
            "observation_timestamp": t,
            "scan": {"ranges": [1.5, float("inf"), 2.0]},
            "odom": {"x": k * 0.02, "y": 0.0, "yaw": 0.0, "vx": 0.2 if k > 0 else 0.0, "wz": 0.0},
            "tf": {"map_to_odom": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "odom_to_base": {"x": k * 0.02, "y": 0.0, "yaw": 0.0}},
            "route": {"waypoints": [[0.0, 0.0], [8.0, 0.0]], "waypoint_1m": [1.0, 0.0]},
            "goal": {"x": 8.0, "y": 0.0, "yaw": 0.0},
            "tracked_boxes": [{"id": "7", "x": 4.0, "y": -2.0 + 0.04 * k, "vx": 0.0, "vy": 0.4, "length": 0.5, "width": 0.5, "label": "obstacle", "score": 0.9}],
            "normalized_features": [0.25, 1.0, 0.2],
            "messages_meta": {
                "scan": {"acquisition_time": t - 0.01, "receipt_time": t - 0.005, "age": 0.01, "missing": False},
                "odom": {"acquisition_time": t - 0.01, "receipt_time": t - 0.005, "age": 0.01, "missing": False},
            },
        }
        # Step 2 (k == 2) simulates a guard stop; Step 3 simulates an ambiguous inverted twist
        if k == 2:
            dwa = make_command_stage(0.2, 0.0, t - 0.015, 10.0 + k, t)
            nav = make_command_stage(0.2, 0.0, t - 0.010, 10.002 + k, t)
            grd = make_command_stage(0.0, 0.0, t - 0.005, 10.005 + k, t)
        elif k == 3:
            # Guard arrived before DWA (inverted order -> ambiguous)
            dwa = make_command_stage(0.2, 0.0, t - 0.015, 10.020 + k, t)
            nav = make_command_stage(0.2, 0.0, t - 0.010, 10.010 + k, t)
            grd = make_command_stage(0.2, 0.0, t - 0.005, 10.005 + k, t)
        else:
            dwa = make_command_stage(0.2, 0.0, t - 0.015, 10.0 + k, t)
            nav = make_command_stage(0.2, 0.0, t - 0.010, 10.002 + k, t)
            grd = make_command_stage(0.2, 0.0, t - 0.005, 10.005 + k, t)

        cmd = classify_command_stages(dwa, None, nav, grd, t)
        outcome = {
            "progress_m": 0.02,
            "reward_components": {"progress": 0.2},
            "clearance_m": 1.2,
            "mover_clearance_m": 1.2,
            "contact": False,
            "traffic_wait": k == 2,
            "stall": False,
            "recovery": 0,
            "goal_result": "in_progress",
            "terminal_reason": None,
        }
        label = {
            "sim_robot_pose": {"x": k * 0.02, "y": 0.0, "yaw": 0.0, "vx": 0.2, "wz": 0.0},
            "actors": [{"actor_id": "mover_0", "x": 4.0, "y": -2.0 + 0.04 * k, "hx": 0.25, "hy": 0.25}],
            "contact_events": [],
        }
        writer.append_step(t, 100.0 + k * 0.1, obs, cmd, outcome, label)

    writer.finalize(goal_result="succeeded", terminal_reason="goal_reached")

    # Verify strict JSON (no NaN/Infinity tokens in raw file) and separate label stream
    raw_obs = (ep_dir / "observations.jsonl").read_text(encoding="utf-8")
    assert "Infinity" not in raw_obs
    assert "NaN" not in raw_obs

    summary = verify_episode(str(ep_dir))
    assert summary["num_steps"] == 5
    assert summary["guard_intervention_steps"] == 1
    assert summary["ambiguous_steps"] == 1
    assert summary["traffic_wait_steps"] == 1

    meta, steps, labels = load_episode(str(ep_dir))
    assert math.isinf(steps[0]["observation"]["scan"]["ranges"][1])
    assert steps[2]["command_stages"]["guard_intervened"] is True
    assert steps[3]["command_stages"]["match_ambiguous"] is True
    assert steps[3]["command_stages"]["exclude_from_action_labels"] is True
    assert steps[0]["command_stages"]["measured_next_velocity"]["vx"] == pytest.approx(0.2)
    assert steps[-1]["command_stages"]["measured_next_velocity"]["missing"] is True
    assert len(labels[0]["future_states"]) >= 2

    replayed = list(replay_episode(str(ep_dir)))
    assert [s["decision_id"] for s, _ in replayed] == [1, 2, 3, 4, 5]
    trace = trace_command(replayed[2][0])
    assert trace["dwa_proposal"]["vx"] == pytest.approx(0.2)
    assert trace["guarded_cmd_vel"]["vx"] == pytest.approx(0.0)
    assert "GUARD_INTERVENED" in format_command_trace(replayed[2][0])


def test_episode_rejects_ground_truth_leakage(tmp_path):
    writer = EpisodeWriter(str(tmp_path / "ep_leak"), _base_meta())
    with pytest.raises(ValueError):
        writer.append_step(
            1000.0,
            1.0,
            {"scan": {"ranges": [1.0]}, "sim_robot_pose": {"x": 0.0}},
            classify_command_stages(None, None, None, None, 1000.0),
            {},
            {},
        )


def test_future_labels_use_simulation_time_when_decisions_are_irregular(tmp_path):
    writer = EpisodeWriter(str(tmp_path), _base_meta())
    for t in (0.0, 0.12, 0.32, 0.41, 0.61):
        writer.append_step(t, t, {}, classify_command_stages(None, None, None, None, t), {}, {})
    writer.finalize()
    labels = writer.labels[0]["future_states"]
    assert [(x["horizon_s"], x["dt_actual_s"]) for x in labels] == [(0.4, 0.41), (0.6, 0.61)]
