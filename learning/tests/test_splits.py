"""Unit tests for Step 2 evaluation split partitioning and leakage checks."""

import copy

import pytest

from uc2_learning.data.splits import (
    assert_no_ground_truth_in_observation,
    load_split_config,
    partition_for_traffic_seed,
    split_episodes_before_windowing,
    validate_episode_splits,
    validate_split_config,
)


def test_split_config_valid_and_disjoint():
    cfg = load_split_config()
    validate_split_config(cfg)

    seen = {}
    for seed in range(0, 15):
        seen[seed] = partition_for_traffic_seed(seed, cfg)
        assert seen[seed] == "historical"
    for seed in range(100, 800):
        seen[seed] = partition_for_traffic_seed(seed, cfg)
        assert seen[seed] == "train"
    for seed in range(800, 900):
        seen[seed] = partition_for_traffic_seed(seed, cfg)
        assert seen[seed] == "validation"
    for seed in range(900, 930):
        seen[seed] = partition_for_traffic_seed(seed, cfg)
        assert seen[seed] == "test"

    for gap_seed in (-1, 15, 50, 99, 930):
        with pytest.raises(ValueError):
            partition_for_traffic_seed(gap_seed, cfg)


def test_fixed_scenes_have_distinct_parameters_across_splits():
    cfg = load_split_config()
    variants = cfg["fixed_scene_variants"]
    hist_cross = [e for e in variants["historical"] if e["base_scene"] == "cross"][0]
    for split_name in ("train", "validation", "test"):
        other_cross = [e for e in variants[split_name] if e["base_scene"] == "cross"]
        assert other_cross
        for entry in other_cross:
            assert (entry["timing"], entry["speed"], entry["layout"]) != (
                hist_cross["timing"],
                hist_cross["speed"],
                hist_cross["layout"],
            )


def test_generalization_reserved_strictly_in_test():
    cfg = load_split_config()
    gen = cfg["generalization_reserved"]
    assert gen["unseen_aisle_geometry"]["split"] == "test"
    assert gen["unseen_cart_behavior"]["split"] == "test"

    broken = copy.deepcopy(cfg)
    broken["generalization_reserved"]["unseen_aisle_geometry"]["split"] = "train"
    with pytest.raises(ValueError):
        validate_split_config(broken)


def test_branched_episodes_share_split_and_reject_leakage():
    cfg = load_split_config()
    episodes = [
        {"episode_id": "ep_1_b0", "parent_scenario_id": "train_busy_100", "split": "train", "scene": "busy", "seed": 100},
        {"episode_id": "ep_1_b1", "parent_scenario_id": "train_busy_100", "split": "train", "scene": "busy", "seed": 100},
        {"episode_id": "ep_2", "parent_scenario_id": "val_busy_800", "split": "validation", "scene": "busy", "seed": 800},
        {"episode_id": "ep_3", "parent_scenario_id": "test_busy_900", "split": "test", "scene": "busy", "seed": 900},
    ]
    grouped = split_episodes_before_windowing(episodes, cfg)
    assert len(grouped["train"]) == 2
    assert len(grouped["validation"]) == 1
    assert len(grouped["test"]) == 1

    leaked = copy.deepcopy(episodes)
    leaked[1]["split"] = "validation"
    with pytest.raises(ValueError):
        validate_episode_splits(leaked, cfg)


def test_ground_truth_forbidden_in_observation():
    clean_obs = {
        "scan": {"ranges": [1.0, 2.0]},
        "odom": {"vx": 0.2, "wz": 0.0},
        "tracked_boxes": [{"id": "1", "x": 2.0, "y": 0.0}],
    }
    assert_no_ground_truth_in_observation(clean_obs)

    dirty_obs = {
        "scan": {"ranges": [1.0, 2.0]},
        "nested": {"actors": [{"id": 1}]},
    }
    with pytest.raises(ValueError):
        assert_no_ground_truth_in_observation(dirty_obs)
