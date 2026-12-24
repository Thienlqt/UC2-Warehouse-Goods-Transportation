"""Regressions for the mixed scratch environment and direct action path."""
import math

import numpy as np
import pytest

from uc2_learning.env.geometry import body_clearance
from uc2_learning.env.observations import wrap_angle
from uc2_learning.rl.mixed import FAMILIES, MixedWarehouse, case, fixed_suite


def test_mixed_cases_are_seeded_and_holdout_is_separate():
    training = [case("train", seed) for seed in range(40)]
    assert {record[0] for record in training} == set(FAMILIES)
    assert training == [case("train", seed) for seed in range(40)]
    validation = fixed_suite("validation")
    test = fixed_suite("test")
    assert {seed for _, seed in validation}.isdisjoint(seed for _, seed in test)
    for family in FAMILIES:
        assert case("validation", 800, family)[2] != case("test", 800, family)[2]
    assert len(case("test", 900, "crossing")[2]["movers"]) == 2


def test_tight_bay_can_be_left_without_turning_inside_it():
    for split, seed in (("validation", 809), ("test", 903), ("test", 915)):
        layout = case(split, seed, "bay")[2]
        x, y, yaw = layout["start"]
        boxes = layout["boxes"]
        assert body_clearance(x, y, yaw, boxes) > 0
        for direction in (-1, 1):
            assert body_clearance(x, y, yaw + direction*math.pi/4, boxes) == 0
        for distance in np.linspace(0., 1.7, 60):
            assert body_clearance(x-distance*math.cos(yaw), y-distance*math.sin(yaw), yaw, boxes) > 0
        x, y = x-1.7*math.cos(yaw), y-1.7*math.sin(yaw)
        assert body_clearance(x, y, yaw + math.pi/4, boxes) > 0


def test_scratch_policy_observes_scans_and_commands_drive_directly():
    env = MixedWarehouse("full", seed=11, reward_version=7)
    scene = dict(start=(0., 0., 0.), goal=(2., 0., 0.), boxes=[(1., 0., .10, 1.)], limit=8.)
    obs, _ = env.unwrapped.reset(seed=0, options={"layout": scene})
    assert obs["vector"].shape == (4, 128)
    assert obs["map"].shape == (4, 64, 64)
    assert obs["map"][1].max() == 255
    assert not np.any(obs["vector"][:, 78:126])
    assert env.unwrapped._dist_field is None
    for _ in range(80):
        _, _, done, truncated, info = env.unwrapped.step([1., 0.])
        command = info["command"]
        assert command["guarded_cmd"] == command["scaled_request"] == (.35, 0.)
        assert not command["guard_intervened"]
        if done or truncated:
            break
    assert done and info["terminal_reason"] == "contact"
    assert info["reward_components"]["contact"] == -30.
    env.close()


def test_v5_penalizes_waiting_without_making_contact_profitable():
    scene = dict(start=(0., 0., 0.), goal=(2., 0., 0.), boxes=[(1., 0., .10, 1.)], limit=50.)

    def roll(reward_version, action):
        env = MixedWarehouse("vector", seed=11, reward_version=reward_version).unwrapped
        env.reset(seed=0, options={"layout": scene})
        rewards, stall = [], []
        while True:
            _, reward, done, truncated, info = env.step(action)
            rewards.append(reward)
            stall.append(info["reward_components"]["stall"])
            if done or truncated:
                env.close()
                return rewards, stall, info["terminal_reason"]

    old, old_stall, _ = roll(4, [0., 0.])
    idle, idle_stall, idle_reason = roll(5, [0., 0.])
    crash, _, crash_reason = roll(5, [1., 0.])
    assert idle_reason == "time_limit" and crash_reason == "contact"
    assert not any(old_stall) and not any(idle_stall[:19])
    assert idle_stall[-1] == pytest.approx(-.045)
    assert sum(crash) < sum(idle) < sum(old)
    assert sum(r * .995**i for i, r in enumerate(crash)) < sum(r * .995**i for i, r in enumerate(idle))


def test_v5_credits_reverse_and_real_turns_but_detects_spinning_and_wiggling():
    scene = dict(start=(0., 0., 0.), goal=(-2., 0., 0.), boxes=[], limit=16.)
    env = MixedWarehouse("vector", seed=11, reward_version=5).unwrapped

    def rollout(actions):
        env.reset(seed=0, options={"layout": scene})
        stall = []
        for action in actions:
            _, _, done, truncated, info = env.step(action)
            assert not (done or truncated)
            stall.append(info["reward_components"]["stall"])
        return stall

    assert not any(rollout([[-1., 0.]] * 45))
    assert env.get_robot_pose()[0] < -.15
    turn = rollout([[0., 1.]] * 100)
    assert not any(turn[:45])
    assert turn[-1] == pytest.approx(-.045)
    wiggle = rollout([[0., 1. if i % 2 else -1.] for i in range(40)])
    assert wiggle[-1] == pytest.approx(-.045)
    env.close()


def test_v5_exempts_blocked_traffic_and_docking_and_softens_near_wall_stalls():
    scene = dict(start=(0., 0., 0.), goal=(2., 0., 0.), boxes=[], limit=8.)
    env = MixedWarehouse("vector", seed=11, reward_version=5).unwrapped
    cart = (.85, 0., .15, .15, 0., .1, 0., 1.3)
    env.reset(seed=0, options={"layout": dict(scene, movers=[cart])})
    for _ in range(35):
        _, _, done, _, info = env.step([0., 0.])
        assert not done and info["traffic_wait"]
        assert info["reward_components"]["stall"] == 0.

    env.reset(seed=0, options={"layout": dict(scene, boxes=[(.2, .28, .4, .10)])})
    for _ in range(25):
        _, _, done, _, info = env.step([0., 0.])
        assert not done
    assert -.045 < info["reward_components"]["stall"] < 0.

    env.reset(seed=0, options={"layout": dict(scene, goal=(0., 0., .7))})
    for _ in range(25):
        _, _, done, _, info = env.step([0., 0.])
        assert not done
    assert info["reward_components"]["stall"] == pytest.approx(-.045)
    env.reset(seed=0, options={"layout": dict(scene, goal=scene["start"])})
    for _ in range(3):
        _, _, done, _, info = env.step([0., 0.])
        assert info["reward_components"]["stall"] == 0.
    assert done and info["reward_components"]["arrival"] == 30.
    env.close()


def test_v6_adds_docking_starts_only_to_open_training_layouts():
    changed = 0
    for seed in range(60):
        old = case("train", seed, "open")[2]
        new = case("train", seed, "open", docking_starts=True)[2]
        assert old["goal"] == new["goal"]
        if new["start"] != old["start"]:
            changed += 1
            distance = math.dist(new["start"][:2], new["goal"][:2])
            yaw_error = abs(wrap_angle(new["start"][2] - new["goal"][2]))
            assert distance <= .65
            assert distance > .25 or yaw_error > .25
    assert 0 < changed < 60
    for split in ("validation", "test"):
        for family, seed in fixed_suite(split):
            assert case(split, seed, family) == case(split, seed, family, docking_starts=True)
    for family in FAMILIES[1:]:
        assert case("train", 11, family) == case("train", 11, family, docking_starts=True)


def test_v6_credits_goal_alignment_and_braking():
    env = MixedWarehouse("vector", seed=11, reward_version=6).unwrapped
    turn = dict(start=(0., 0., 1.), goal=(2., 0., 0.), boxes=[], limit=8.)
    env.reset(seed=0, options={"layout": turn})
    _, _, _, _, info = env.step([0., -.7])
    assert info["reward_components"]["approach"] > 0.
    _, _, _, _, info = env.step([0., -1.])
    assert info["reward_components"]["progress"] == 0.

    dock = dict(turn, start=(0., 0., 0.), goal=(.22, 0., 0.))
    env.reset(seed=0, options={"layout": dock})
    _, _, _, _, info = env.step([.6, 0.])
    assert info["reward_components"]["braking"] < 0.
    assert info["reward_components"]["progress"] == 0.
    _, _, _, _, info = env.step([0., 0.])
    assert info["reward_components"]["braking"] > 0.
    assert not info["arrived"]
    env.close()


@pytest.mark.parametrize("mode, features", [("vector", 42), ("full", 74)])
def test_goal_encoder_preserves_goal_direction_and_motion(mode, features):
    import torch
    from uc2_learning.rl.goal_encoder import GoalEncoder

    env = MixedWarehouse(mode, seed=11)
    obs, _ = env.reset()
    vector = obs["vector"] if isinstance(obs, dict) else obs
    vector[-1, 72:78] = [.175, -.35, 0., 2., 1., 0.]
    if isinstance(obs, dict):
        batch = {key: torch.from_numpy(value[None]).float() for key, value in obs.items()}
        batch["map"] /= 255
    else:
        batch = torch.from_numpy(obs[None])
    encoder = GoalEncoder(env.observation_space)
    encoded = encoder(batch).detach().numpy()
    assert encoded.shape == (1, features)
    np.testing.assert_allclose(encoded[0, :8], [0., .5, 0., 1., 1., 0., .5, -.5], atol=1e-6)
    env.close()


def test_scratch_logs_initial_goal_distance_through_episode():
    env = MixedWarehouse("vector", 11, fixed=("validation", "open", 800))
    _, reset = env.reset()
    _, _, _, _, info = env.step([0., 0.])
    expected = math.dist(reset["start_pose"][:2], reset["goal_pose"][:2])
    assert info["start_distance_m"] == pytest.approx(expected)
    assert not info["command"]["guard_intervened"]
    env.close()


def test_v8_reaches_on_position_alone_with_contact_priority():
    env = MixedWarehouse("vector", 11, reward_version=8).unwrapped
    scene = dict(start=(0., 0., 0.), goal=(.32, 0., math.pi), boxes=[], limit=8.)
    env.reset(seed=0, options={"layout": scene})
    for _ in range(20):
        _, _, done, truncated, info = env.step([1., 0.])
        assert not truncated
        if done:
            break
    assert done and info["arrived"] and info["pos_error"] <= .25
    assert abs(info["yaw_error"]) > 3 and info["command"]["measured_velocity"][0] > .1
    assert info["reward_components"]["arrival"] == 50.
    contact = dict(scene, goal=scene["start"], boxes=[(0., 0., .3, .3)])
    env.reset(seed=0, options={"layout": contact})
    _, _, done, _, info = env.step([0., 0.])
    assert done and info["contact"] and not info["arrived"]
    assert info["reward_components"]["contact"] == -15.
    env.close()


def test_v8_rewards_a_static_detour_and_keeps_the_tight_bay_reachable():
    env = MixedWarehouse("vector", 11, reward_version=8).unwrapped
    layout = dict(start=(0., 0., math.pi / 2), goal=(3., 0., 0.),
                  boxes=[(1.05, 0., .35, .70)], limit=8.)
    obs, _ = env.reset(seed=0, options={"layout": layout})
    assert not np.any(obs[:, 78:126])
    progress = 0.
    for _ in range(28):
        _, _, done, truncated, info = env.step([1., 0.])
        assert not (done or truncated)
        progress += info["reward_components"]["progress"]
    assert info["pos_error"] > 3. and progress > 0.
    bay = case("validation", 809, "bay")[2]
    env.reset(seed=0, options={"layout": bay})
    progress = 0.
    for _ in range(30):
        _, _, done, truncated, info = env.step([-1., 0.])
        assert not (done or truncated)
        progress += info["reward_components"]["progress"]
    assert progress > 0.
    env.close()


def test_v8_has_full_stall_cost_near_a_wall():
    env = MixedWarehouse("vector", 11, reward_version=8).unwrapped
    scene = dict(start=(0., 0., 0.), goal=(2., 0., 0.), boxes=[(0., .28, .4, .10)], limit=8.)
    env.reset(seed=0, options={"layout": scene})
    for _ in range(25):
        _, _, done, _, info = env.step([0., 0.])
        assert not done
    assert info["reward_components"]["stall"] == pytest.approx(-.08)
    env.close()


def test_v8_approach_prefers_turning_toward_the_goal_from_behind():
    env = MixedWarehouse("vector", 11, reward_version=8).unwrapped
    scene = dict(start=(0., 0., math.pi), goal=(2., 0., 0.), boxes=[], limit=8.)
    env.reset(seed=0, options={"layout": scene})
    _, _, _, _, info = env.step([0., .8])
    assert info["reward_components"]["approach"] > 0.
    assert info["reward_components"]["time"] == pytest.approx(-.015)
    env.close()


def test_v9_mixes_one_and_two_opposing_carts_without_changing_evaluation():
    cases = [case("train", seed, "crossing", opposing_crossings=True)[2] for seed in range(40)]
    assert {len(layout["movers"]) for layout in cases} == {1, 2}
    for layout in cases:
        if len(layout["movers"]) == 2:
            first, second = layout["movers"]
            assert np.dot(first[4:6], second[4:6]) < 0.
    for split in ("validation", "test"):
        for family, seed in fixed_suite(split):
            assert case(split, seed, family, opposing_crossings=True) == case(split, seed, family)


def test_v9_strengthens_clearance_and_contact_reward():
    env = MixedWarehouse("vector", 11).unwrapped
    scene = dict(start=(0., 0., 0.), goal=(2., 0., 0.), boxes=[(0., .28, .4, .10)], limit=8.)
    env.reset(seed=0, options={"layout": scene})
    _, _, done, _, info = env.step([0., 0.])
    assert not done and 0. < info["clearance"] < .25
    assert info["reward_components"]["clearance"] == pytest.approx(-.15 * (1. - info["clearance"] / .25))
    env.reset(seed=0, options={"layout": dict(scene, boxes=[(0., 0., .3, .3)])})
    _, _, done, _, info = env.step([0., 0.])
    assert done and info["reward_components"]["contact"] == -40.
    env.close()
