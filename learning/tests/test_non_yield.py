"""Non-yielding Traffic tests: constructor flag, legacy behavior, and MixedWarehouse configs."""

import inspect

import pytest

from uc2_learning.env.traffic import SCENES, Cart, Traffic
from uc2_learning.env.warehouse_env import WarehouseEnv
from uc2_learning.rl import attack as attacker
from uc2_learning.rl.mixed import MixedWarehouse, case


def _snapshot(traffic):
    return (
        traffic.boxes(),
        traffic.velocities(),
        [(c.start, c.end, c.progress, c.paused, c.blocked) for c in traffic.carts],
    )


def _find_busy_seed(split, start=0, limit=500):
    for seed in range(start, start + limit):
        rec = case(split, seed, "warehouse", include_warehouse=True, predictive_ft=True, opposing_crossings=True)
        if "traffic" in rec[2]:
            return seed, rec
    raise AssertionError(f"No busy-traffic warehouse seed found for split={split!r}")


def _single_cart_traffic(cart, *, seed=7, **kwargs):
    traffic = Traffic(seed, carts=0, stops_per_minute=0.0, **kwargs)
    traffic.carts = [cart]
    return traffic


def test_default_constructor_is_legacy_yielding():
    sig = inspect.signature(Traffic.__init__)
    assert "yield_to_robot" in sig.parameters
    assert sig.parameters["yield_to_robot"].default is True

    default_traffic = Traffic(11, carts=10)
    explicit_traffic = Traffic(11, carts=10, yield_to_robot=True)
    assert default_traffic.yield_to_robot is True
    assert explicit_traffic.yield_to_robot is True

    cart = Cart(start=(2.0, 0.0), end=(8.0, 0.0), progress=0.2)
    t_def = _single_cart_traffic(Cart(**vars(cart)))
    t_exp = _single_cart_traffic(Cart(**vars(cart)), yield_to_robot=True)
    ahead = t_def.strip_ahead(t_def.carts[0], t_def.box(t_def.carts[0]))
    robot_xy = (ahead[0], ahead[1])

    assert t_def.free(t_def.carts[0], ahead, robot_xy, 0.25) is False
    assert t_exp.free(t_exp.carts[0], ahead, robot_xy, 0.25) is False

    t_def.step(0.1, robot_xy, 0.25)
    t_exp.step(0.1, robot_xy, 0.25)
    assert t_def.carts[0].blocked == pytest.approx(0.1)
    assert t_def.carts[0].progress == pytest.approx(0.2)
    assert t_def.velocities() == [(0.0, 0.0)]
    assert _snapshot(t_def) == _snapshot(t_exp)


def test_non_yield_trajectories_identical_across_robot_positions():
    # Include both zero stops and frequent random stops.
    for stops_per_minute in (0.0, 60.0):
        baseline = Traffic(42, carts=10, stops_per_minute=stops_per_minute, yield_to_robot=False)
        assert baseline.yield_to_robot is False
        # Build probes that repeatedly sit on cart 0's box, strip ahead, and turn destination.
        variants = [
            Traffic(42, carts=10, stops_per_minute=stops_per_minute, yield_to_robot=False)
            for _ in range(3)
        ]
        saw_pause = False
        saw_block = False
        saw_turn = False
        prev_edges = [(c.start, c.end) for c in baseline.carts]
        for step_idx in range(120):
            c0 = baseline.carts[0]
            b0 = baseline.box(c0)
            s0 = baseline.strip_ahead(c0, b0)
            probe_positions = [
                (100.0, 100.0),
                (s0[0], s0[1]),
                (b0[0], b0[1]),
                (c0.end[0] + 0.5, c0.end[1]),
            ]
            baseline.step(0.1, probe_positions[0], 0.25)
            snap_base = _snapshot(baseline)
            for traffic, rxy in zip(variants, probe_positions[1:]):
                traffic.step(0.1, rxy, 0.25)
                assert _snapshot(traffic) == snap_base, (
                    f"Mismatch at step={step_idx}, stops={stops_per_minute}, robot={rxy}"
                )
            saw_pause |= any(c.paused > 0.0 for c in baseline.carts)
            saw_block |= any(c.blocked > 0.0 for c in baseline.carts)
            curr_edges = [(c.start, c.end) for c in baseline.carts]
            saw_turn |= any(a != b for a, b in zip(prev_edges, curr_edges))
            prev_edges = curr_edges

        assert saw_turn and saw_block
        if stops_per_minute > 0.0:
            assert saw_pause


def test_turn_blocking_and_patience_reversal_ignore_robot_but_preserve_cart_logic():
    # 1. Turning at progress >= 1.0
    turn_cart = Cart(start=(2.0, 0.0), end=(8.0, 0.0), progress=1.0)
    probe_legacy = _single_cart_traffic(Cart(**vars(turn_cart)), seed=19, yield_to_robot=True)
    probe_non_yield = _single_cart_traffic(Cart(**vars(turn_cart)), seed=19, yield_to_robot=False)
    probe_far = _single_cart_traffic(Cart(**vars(turn_cart)), seed=19, yield_to_robot=False)

    # Run probe_far to learn where RNG turns the cart.
    probe_far.step(0.1, (100.0, 100.0), 0.25)
    assert probe_far.carts[0].progress == 0.0
    turn_box = probe_far.box(probe_far.carts[0])
    robot_on_turn = (turn_box[0], turn_box[1])

    probe_legacy.step(0.1, robot_on_turn, 0.25)
    assert probe_legacy.carts[0].progress == 1.0
    assert probe_legacy.carts[0].blocked == pytest.approx(0.1)

    probe_non_yield.step(0.1, robot_on_turn, 0.25)
    assert _snapshot(probe_non_yield) == _snapshot(probe_far)

    # 2. Cart-cart blocking + patience reversal with robot in reverse path
    def make_pair(yield_to_robot, blocker_progress=0.30, reverse_blocker=False):
        lead = Cart(start=(2.0, 0.0), end=(8.0, 0.0), progress=blocker_progress, paused=10.0)
        follower = Cart(start=(2.0, 0.0), end=(8.0, 0.0), progress=0.05, blocked=5.0)
        carts = [lead, follower]
        if reverse_blocker:
            # Place a stopped cart on the opposite lane overlapping the reversed follower box.
            carts.append(Cart(start=(8.0, 0.0), end=(2.0, 0.0), progress=0.95, paused=10.0))
        t = Traffic(23, carts=0, stops_per_minute=0.0, patience=5.0, yield_to_robot=yield_to_robot)
        t.carts = carts
        return t

    ref_t = make_pair(False)
    follower_ref = ref_t.carts[1]
    rev_box = ref_t.box(Cart(follower_ref.end, follower_ref.start, 1.0 - follower_ref.progress))
    robot_on_rev = (rev_box[0], rev_box[1])

    # Robot blocks legacy reversal, does NOT block non-yield reversal.
    t_legacy = make_pair(True)
    t_non_yield = make_pair(False)
    t_legacy.step(0.1, robot_on_rev, 0.25)
    t_non_yield.step(0.1, robot_on_rev, 0.25)
    ref_t.step(0.1, (100.0, 100.0), 0.25)

    assert t_legacy.carts[1].start == (2.0, 0.0)
    assert t_legacy.carts[1].end == (8.0, 0.0)
    assert t_legacy.carts[1].blocked > 5.0

    assert t_non_yield.carts[1].start == (8.0, 0.0)
    assert t_non_yield.carts[1].end == (2.0, 0.0)
    assert t_non_yield.carts[1].blocked == 0.0
    assert _snapshot(t_non_yield) == _snapshot(ref_t)

    # Cart-cart blocking still prevents advancing and prevents reversing into another cart.
    t_cart_blocked = make_pair(False, reverse_blocker=True)
    t_cart_blocked.carts[1].blocked = 0.0
    t_cart_blocked.step(0.1, (100.0, 100.0), 0.25)
    assert t_cart_blocked.carts[1].blocked == pytest.approx(0.1)
    assert t_cart_blocked.velocities()[1] == (0.0, 0.0)

    t_cart_blocked.carts[1].blocked = 5.0
    t_cart_blocked.step(0.1, (100.0, 100.0), 0.25)
    assert t_cart_blocked.carts[1].start == (2.0, 0.0)
    assert t_cart_blocked.carts[1].end == (8.0, 0.0)
    assert t_cart_blocked.carts[1].blocked > 5.0


def test_scenes_busy_sets_yield_to_robot_false():
    assert SCENES["busy"]["traffic"]["yield_to_robot"] is False
    env = WarehouseEnv(scene="busy", obs_mode="vector")
    try:
        env.reset(seed=100)
        assert env._traffic is not None
        assert env._traffic.yield_to_robot is False
        c0 = env._traffic.carts[0]
        b0 = env._traffic.box(c0)
        assert env._traffic.free(c0, b0, (b0[0], b0[1]), 0.25) is True or any(
            abs(b0[0] - o[0]) < b0[2] + o[2] and abs(b0[1] - o[1]) < b0[3] + o[3]
            for other in env._traffic.carts
            if other is not c0
            for o in (env._traffic.box(other),)
        )
    finally:
        env.close()


@pytest.mark.parametrize("split", ("train", "validation", "test"))
def test_mixed_warehouse_normal_and_attack_build_non_yield_on_all_splits(split):
    seed, normal_rec = _find_busy_seed(split)
    assert normal_rec[2]["traffic"]["yield_to_robot"] is False

    # Normal MixedWarehouse reset on this split/seed.
    env = MixedWarehouse("vector", 0, reward_version=13, fixed=(split, "warehouse", seed))
    try:
        env.reset()
        assert env.layout["traffic"]["yield_to_robot"] is False
        t_env = env.unwrapped._traffic
        assert t_env is not None
        assert t_env.yield_to_robot is False
        c0 = t_env.carts[0]
        s0 = t_env.strip_ahead(c0, t_env.box(c0))
        expected_free = not any(
            abs(s0[0] - o[0]) < s0[2] + o[2] and abs(s0[1] - o[1]) < s0[3] + o[3]
            for other in t_env.carts
            if other is not c0
            for o in (t_env.box(other),)
        )
        assert t_env.free(c0, s0, (s0[0], s0[1]), 0.25) is expected_free

        # Stepping traffic with robot on cart 0's strip matches far-away robot exactly.
        scene_seed = normal_rec[1]
        t_near = Traffic(scene_seed, **normal_rec[2]["traffic"])
        t_far = Traffic(scene_seed, **normal_rec[2]["traffic"])
        for _ in range(20):
            ca = t_near.carts[0]
            sa = t_near.strip_ahead(ca, t_near.box(ca))
            t_near.step(0.1, (sa[0], sa[1]), 0.25)
            t_far.step(0.1, (100.0, 100.0), 0.25)
            assert _snapshot(t_near) == _snapshot(t_far)
    finally:
        env.close()

    # attack.build preserves yield_to_robot=False and adjusts carts.
    base_carts = normal_rec[2]["traffic"]["carts"]
    for delta in (-2, 0, 2):
        spec = dict(attacker.NEUTRAL, family="warehouse", seed=seed, carts=delta)
        attack_rec = attacker.build(spec, split=split)
        assert attack_rec[2]["traffic"]["yield_to_robot"] is False
        assert attack_rec[2]["traffic"]["carts"] == max(1, base_carts + delta)

        env_atk = MixedWarehouse("vector", 0, reward_version=13)
        try:
            env_atk.reset(options={"case": attack_rec})
            assert env_atk.layout["traffic"]["yield_to_robot"] is False
            t_atk = env_atk.unwrapped._traffic
            assert t_atk is not None
            assert t_atk.yield_to_robot is False
            c0 = t_atk.carts[0]
            b0 = t_atk.box(c0)
            s0 = t_atk.strip_ahead(c0, b0)
            expected_free = not any(
                abs(s0[0] - o[0]) < s0[2] + o[2] and abs(s0[1] - o[1]) < s0[3] + o[3]
                for other in t_atk.carts
                if other is not c0
                for o in (t_atk.box(other),)
            )
            assert t_atk.free(c0, s0, (s0[0], s0[1]), 0.25) is expected_free
        finally:
            env_atk.close()
