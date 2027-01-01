import math

import pytest

from uc2_learning.rl import attack
from uc2_learning.rl.mixed import MixedWarehouse


def test_busy_needs_time_and_free_space():
    layout = dict(start=(0., 0., 0.), goal=(3., 0., 0.), boxes=[], movers=[], limit=2.,
                  traffic=dict(carts=1, yield_to_robot=False), scene_seed=5)
    assert not attack.fair(layout)
    layout.update(limit=15., boxes=[(1.5, 0., .2, 6.)])
    assert not attack.fair(layout)
    layout.update(boxes=[])
    assert attack.fair(layout)
    layout["traffic"]["yield_to_robot"] = True
    assert not attack.fair(layout)


def test_diagonal_speed_turn_and_lag_are_real_constraints():
    layout = dict(start=(0., 0., 0.), goal=(2., 2., 0.), boxes=[], limit=6.9,
                  movers=[(6., 0., .2, .2, 0., .5, 1., 4.)])
    assert not attack.fair(layout)
    layout.update(limit=12., motor_response=dict(lag=50.))
    assert not attack.fair(layout)
    layout.update(motor_response={}, start=(0., 0., math.pi))
    assert attack.fair(dict(layout, limit=20.))


@pytest.mark.parametrize("family,busy", [("warehouse", True), ("warehouse", False),
                                         ("crossing", False), ("aisle_traffic", False)])
def test_witness_replays_with_real_physics_and_seed(family, busy):
    from uc2_learning.rl.survival import witness

    accepted = 0
    for seed in range(24):
        record = attack.build(dict(attack.NEUTRAL, family=family, seed=seed), "validation")
        layout = record[2]
        if ("traffic" in layout) != busy:
            continue
        assert layout["scene_seed"] == record[1]
        assert layout["motor_response"] == record[3]
        actions = witness(layout)
        assert bool(actions) == attack.fair(layout)
        if not actions:
            continue
        env = MixedWarehouse("vector", 1, reward_version=13)
        env.reset(options={"case": record})
        for i, action in enumerate(actions):
            _, _, done, timeout, info = env.step(action)
            assert not timeout and not info["contact"]
            assert done == (i == len(actions) - 1)
        assert info["arrived"]
        env.close()
        accepted += 1
        if accepted == 2:
            break
    assert accepted == 2


def test_new_exam_freezes_non_yielding_setting_and_drops():
    from uc2_learning.rl import paired
    assert paired.PROTOCOL == "uc2_non_yield_v2"
    assert paired.REGISTRY_PATH.name == "final_non_yield_v2.json"
    assert paired.SUITES["final"]["seed_range"] == (1_500_000_000, 1_599_999_999)
    cfg = paired.suite_manifest("final", [])
    assert cfg["yield_to_robot"] is False
    assert cfg["screening"] == "cart-witness-v1"
    assert paired.drop_counts([dict(unfair_draws=4, ineffective_draws=1),
                               dict(unfair_draws=1, ineffective_draws=2)]) == {
        "kept": 2, "no_witness": 5, "unchanged": 3, "proposed": 10}


def test_real_final_manifest_is_frozen_without_running_a_policy():
    from uc2_learning.rl import paired

    draws = paired.cases("final")
    assert paired.suite_manifest("final", draws)["fingerprint"] == paired.FROZEN_FINGERPRINTS["final"]
    assert paired.drop_counts(draws) == dict(kept=1500, no_witness=16, unchanged=2, proposed=1518)
    assert sum("traffic" in attack.build(row["attack"], "test")[2] for row in draws) == 115
