"""Dataset split management, parent-scenario grouping, and ground-truth leakage guards (Step 2)."""

from __future__ import annotations

import json
import os

import yaml

VALID_SPLITS = ("historical", "train", "validation", "test")

POLICY_FORBIDDEN_KEYS = frozenset(
    {
        "sim_robot_pose",
        "actors",
        "contact_events",
        "future_states",
        "ground_truth",
        "labels",
    }
)


def default_splits_path():
    """Return path to learning/configs/splits.yaml."""
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "configs", "splits.yaml")
    )


def load_split_config(path=None):
    """Load and return the YAML split configuration."""
    target = path or default_splits_path()
    with open(target, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid split config in {target}")
    return data


def partition_for_traffic_seed(seed, config=None):
    """Map an integer traffic seed to its partition name, raising ValueError on unassigned seeds."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Traffic seed must be an integer, got {seed!r}")
    cfg = config if config is not None else load_split_config()
    partitions = cfg.get("traffic_seed_partitions", {})
    matches = []
    for name, bounds in partitions.items():
        if bounds["start"] <= seed <= bounds["end"]:
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Traffic seed {seed} matches multiple partitions: {matches}")
    raise ValueError(f"Traffic seed {seed} does not belong to any defined partition")


def canonical_parent_scenario_id(scene, seed=None, variant=None, split=None):
    """Construct a deterministic parent_scenario_id for seeded or fixed scenarios."""
    if variant:
        return str(variant)
    if seed is not None:
        part = split or partition_for_traffic_seed(seed)
        return f"{part}_{scene}_seed_{seed}"
    part = split or "historical"
    return f"{part}_{scene}_default"


def _signature_key(entry):
    return json.dumps(
        {
            "base_scene": entry.get("base_scene"),
            "timing": entry.get("timing", {}),
            "speed": entry.get("speed", {}),
            "layout": entry.get("layout", {}),
        },
        sort_keys=True,
    )


def validate_split_config(config=None):
    """Validate that traffic seed ranges, fixed-scene variants, and generalization sets do not leak."""
    cfg = config if config is not None else load_split_config()
    partitions = cfg.get("traffic_seed_partitions", {})

    expected_ranges = {
        "historical": (0, 14),
        "train": (100, 799),
        "validation": (800, 899),
        "test": (900, 929),
    }
    for name, (exp_start, exp_end) in expected_ranges.items():
        if name not in partitions:
            raise ValueError(f"Missing required partition: {name}")
        bounds = partitions[name]
        if (bounds.get("start"), bounds.get("end")) != (exp_start, exp_end):
            raise ValueError(
                f"Partition {name} range {(bounds.get('start'), bounds.get('end'))} "
                f"does not match expected {(exp_start, exp_end)}"
            )

    # Check pairwise disjointness across all partitions
    ranges = [(name, int(b["start"]), int(b["end"])) for name, b in partitions.items()]
    for i, (name_a, start_a, end_a) in enumerate(ranges):
        if start_a > end_a:
            raise ValueError(f"Invalid inverted seed range for {name_a}: {start_a}..{end_a}")
        for name_b, start_b, end_b in ranges[i + 1 :]:
            if max(start_a, start_b) <= min(end_a, end_b):
                raise ValueError(f"Overlapping seed ranges between {name_a} and {name_b}")

    seen_parent_ids = {}
    seen_signatures = {}

    fixed_variants = cfg.get("fixed_scene_variants", {})
    for split_name, entries in fixed_variants.items():
        if split_name not in partitions:
            raise ValueError(f"Unknown split in fixed_scene_variants: {split_name}")
        for entry in entries:
            pid = entry.get("parent_scenario_id")
            if not pid:
                raise ValueError(f"Missing parent_scenario_id in fixed_scene_variants.{split_name}")
            if pid in seen_parent_ids and seen_parent_ids[pid] != split_name:
                raise ValueError(
                    f"parent_scenario_id {pid!r} appears in both "
                    f"{seen_parent_ids[pid]} and {split_name}"
                )
            seen_parent_ids[pid] = split_name

            sig = _signature_key(entry)
            if sig in seen_signatures:
                prev_split, prev_pid = seen_signatures[sig]
                raise ValueError(
                    f"Duplicate fixed-scene parameter signature between "
                    f"{prev_split}:{prev_pid} and {split_name}:{pid}"
                )
            seen_signatures[sig] = (split_name, pid)

    gen = cfg.get("generalization_reserved", {})
    for required_key in ("unseen_aisle_geometry", "unseen_cart_behavior"):
        if required_key not in gen:
            raise ValueError(f"Missing reserved generalization scenario: {required_key}")
        entry = gen[required_key]
        if entry.get("split") != "test":
            raise ValueError(
                f"Generalization scenario {required_key} must belong to 'test', got {entry.get('split')!r}"
            )
        pid = entry.get("parent_scenario_id")
        if not pid:
            raise ValueError(f"Missing parent_scenario_id on generalization scenario {required_key}")
        if pid in seen_parent_ids and seen_parent_ids[pid] != "test":
            raise ValueError(
                f"Generalization parent_scenario_id {pid!r} collides with split {seen_parent_ids[pid]}"
            )
        seen_parent_ids[pid] = "test"


def validate_episode_splits(episodes, config=None):
    """Check that no seed or parent_scenario_id appears in more than one split."""
    cfg = config if config is not None else load_split_config()
    counts = {name: 0 for name in cfg.get("traffic_seed_partitions", {})}
    parent_to_split = {}
    seeded_scene_to_split = {}

    for ep in episodes:
        split = ep.get("split")
        if split not in counts:
            raise ValueError(f"Unknown episode split {split!r} in episode {ep.get('episode_id')!r}")
        parent_id = ep.get("parent_scenario_id")
        if not parent_id:
            raise ValueError(f"Episode {ep.get('episode_id')!r} missing parent_scenario_id")

        if parent_id in parent_to_split and parent_to_split[parent_id] != split:
            raise ValueError(
                f"Leakage: parent_scenario_id {parent_id!r} assigned to both "
                f"{parent_to_split[parent_id]!r} and {split!r}"
            )
        parent_to_split[parent_id] = split

        seed = ep.get("seed")
        scene = ep.get("scene")
        if seed is not None:
            expected_split = partition_for_traffic_seed(int(seed), cfg)
            if split != expected_split:
                raise ValueError(
                    f"Seed {seed} in episode {ep.get('episode_id')!r} belongs to "
                    f"{expected_split!r}, not {split!r}"
                )
            key = (scene, int(seed))
            if key in seeded_scene_to_split and seeded_scene_to_split[key] != split:
                raise ValueError(
                    f"Leakage: (scene, seed) {key} assigned to multiple splits"
                )
            seeded_scene_to_split[key] = split

        counts[split] += 1

    return counts


def split_episodes_before_windowing(episodes, config=None):
    """Group complete episodes by parent_scenario_id and partition before creating windows."""
    cfg = config if config is not None else load_split_config()
    validate_episode_splits(episodes, cfg)
    grouped = {name: [] for name in cfg.get("traffic_seed_partitions", {})}
    for ep in episodes:
        grouped[ep["split"]].append(ep)
    return grouped


def assert_no_ground_truth_in_observation(obs):
    """Recursively verify that an observation dict contains no forbidden ground-truth label keys."""
    if isinstance(obs, dict):
        for key, value in obs.items():
            if key in POLICY_FORBIDDEN_KEYS:
                raise ValueError(f"Ground-truth key {key!r} is forbidden in policy observations")
            assert_no_ground_truth_in_observation(value)
    elif isinstance(obs, (list, tuple)):
        for item in obs:
            assert_no_ground_truth_in_observation(item)
