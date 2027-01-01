import math

from uc2_learning.rl.cart_policy import observe


def test_detects_crossing_and_rear_but_ignores_stationary_and_misses():
    pose = (0., 0., 0.)
    goal = (6., 0., 0.)
    def see(track):
        return observe(pose, goal, [track], 1.)
    assert see((1., -1.5, 0., .5, 1.)).kind == "cross"
    assert see((-1., .1, .65, 0., 1.)).kind == "lane"
    assert see((1., .1, -.5, 0., 1.)).kind == "lane"
    assert see((1., .1, 0., 0., 1.)) is None
    assert see((1., -1., 0., -.5, 1.)) is None
    assert see((1., -1., 0., .5, 0.)) is None
    assert observe(pose, goal, [], 1.) is None
    event = observe((0., 0., math.pi / 2), (0., 6., 0.), [(-1., 1., .5, 0., .7)], 1.)
    assert event.kind == "cross"


def test_pass_rule_requires_each_seed_and_protects_static_families():
    from uc2_learning.rl.cart_policy import passes
    parts = {k: dict(newly_failed=0) for k in ("bay_narrow", "open", "box", "racks")}
    carts = dict(n=750, net_gain=38, p_value=.049)
    static = dict(n=750, newly_failed=0)
    result = dict(groups=dict(carts=carts, static=static), families=parts)
    assert passes(result)
    for field, value in (("net_gain",37), ("p_value",.05), ("n",150)):
        old = carts[field]
        carts[field] = value
        assert not passes(result)
        carts[field] = old
    static["newly_failed"] = 12
    assert not passes(result)
    static["newly_failed"] = 0
    parts["bay_narrow"]["newly_failed"] = 1
    assert not passes(result)


def test_macro_control_learns_returns_without_action_labels():
    from uc2_learning.rl.cart_policy import Control
    policy = Control()
    assert policy.greedy("cross") == "ppo"
    policy.learn([("cross", "wait", 1.), ("lane", "side", 50.)])
    policy.learn([("cross", "ppo", -10.), ("lane", "wait", -35.)])
    assert policy.greedy("cross") == "wait"
    assert policy.greedy("lane") == "side"
    assert policy.values["cross"]["wait"] == [1, 51.]
    policy.learn([("cross", "wait", -15.)])
    assert policy.values["cross"]["wait"] == [2, 36.]


def test_only_cart_train_failures_replayed_and_no_holdout_leak():
    import pytest
    from uc2_learning.rl.cart_rl import replay
    row = dict(failed=True, split="train", attack=dict(family="crossing"))
    assert replay([row, dict(row, failed=False)]) == [row["attack"]]
    for bad in (dict(row, split="validation"), dict(row, attack=dict(family="open")), {}):
        with pytest.raises(ValueError):
            replay([bad])


def test_no_motion_uses_original_and_options_expire():
    import numpy as np
    from uc2_learning.rl.cart_policy import Control, Driver
    p = Control()
    p.learn([("cross", "wait", 10.)])
    d = Driver(p)
    pose, goal = (0.,0.,0.), (5.,0.,0.)
    base = np.array([.9, .1])
    assert d.act(base, pose, goal, [], 0.) is base
    track = (1., -1.5, 0., .5, 1.)
    np.testing.assert_array_equal(d.act(base, pose, goal, [track], 1.), [0., 0.])
    assert d.act(base, pose, goal, [], 8.) is base


def test_policy_file_binds_parent_and_refuses_overwrite(tmp_path, monkeypatch):
    import pytest
    from uc2_learning.rl import cart_rl
    from uc2_learning.rl.cart_policy import Control
    parent = tmp_path/"parent.zip"
    parent.write_bytes(b"test source")
    monkeypatch.setattr(cart_rl, "PARENT", parent)
    dest = tmp_path/"policy.json"
    cart_rl.save_policy(Control(), dest)
    assert cart_rl.load_policy(dest).decisions() == {"cross":"ppo", "lane":"ppo"}
    with pytest.raises(FileExistsError):
        cart_rl.save_policy(Control(), dest)
    parent.write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent"):
        cart_rl.load_policy(dest)


def test_mining_filters_non_effective_and_counts_drops():
    import numpy as np
    from uc2_learning.rl import cart_rl, paired
    draws, counts = cart_rl.draw(np.random.default_rng(10), 12, True)
    assert len(draws) == 12 and counts["proposed"] >= 12
    assert all(x["family"] in paired.CART_FAMILIES and paired.is_effective(x,"train") for x in draws)
    plain, counts = cart_rl.draw(np.random.default_rng(10), 16, False)
    assert len(plain) == 16
    assert {x["family"] for x in plain} == set(paired.STATIC_FAMILIES + paired.CART_FAMILIES)


def test_evaluation_executes_learned_policy(monkeypatch):
    from uc2_learning.rl import attack
    from uc2_learning.rl.cart_policy import Control, Driver
    from types import SimpleNamespace
    model = SimpleNamespace(pilot={"mode":"vector", "reward_version":13},
                            predict=lambda obs, deterministic: ([1.,0.],None))
    spec = dict(attack.NEUTRAL, seed=4, family="crossing")
    driver = Driver(Control())
    monkeypatch.setattr(driver, "act", lambda *args: (0., 0.))
    row = attack.run_attack(model, spec, driver=driver)
    assert row["reason"] == "time_limit"


def test_release_requires_all_three_seeds_and_both_validations():
    import pytest
    from uc2_learning.rl.cart_exam import eligible, pick

    def result(gain, lost=0):
        return dict(groups=dict(carts=dict(net_gain=gain), static=dict(newly_failed=lost)))

    assert pick([result(4), result(4)]) == 2
    assert pick([result(5), result(4)]) == 1
    with pytest.raises(ValueError):
        pick([result(4), result(5, 1)])
    with pytest.raises(ValueError):
        pick([result(5)])
    good = {s: (result(1), result(1)) for s in (11, 22, 33)}
    assert eligible(good)
    assert not eligible({11:good[11],22:good[22]})
    for invalid in [(result(0), result(2)), (result(5), result(-1)), (result(1),result(1,1))]:
        assert not eligible({**good,33:invalid})


def test_exam_deduplicates_and_locks_before_any_results(tmp_path, monkeypatch):
    import pytest
    from uc2_learning.rl import cart_exam
    paths = {}
    for name, content in [("a", "first"), ("b", "second"), ("c", "first")]:
        paths[name] = tmp_path/name
        paths[name].write_text(content)
    calls = []
    def fake(suite, checkpoint, out, workers, release):
        assert suite == "final" and release and (tmp_path/"final-lock.json").exists()
        calls.append(checkpoint)
    monkeypatch.setattr(cart_exam.paired, "run_suite", fake)
    outputs = cart_exam.batch(tmp_path, "final", paths, 1)
    assert outputs["a"] == outputs["c"]
    assert outputs["a"] != outputs["b"]
    assert calls == [paths["a"],paths["b"]]
    with pytest.raises(FileExistsError):
        cart_exam.batch(tmp_path, "final", paths, 1)


def test_probe_only_uses_validation_and_flattens_only_scans():
    import numpy as np
    import pytest
    from uc2_learning.rl.cart_probe import flatten_history, probe
    obs = np.arange(512).reshape((4,128))
    flat = flatten_history(obs)
    assert not np.shares_memory(obs, flat)
    np.testing.assert_array_equal(flat[:,72:], obs[:,72:])
    for frame in flat:
        np.testing.assert_array_equal(frame[:72], obs[-1,:72])
    with pytest.raises(ValueError):
        probe({"split":"test"})


def test_busy_mid_episode_closure_is_detected():
    from uc2_learning.rl.attack import fair
    from uc2_learning.env.traffic import Traffic
    # A single cart travels west directly towards this enclosed corridor start.
    traffic = dict(carts=1, yield_to_robot=False, stops_per_minute=0.)
    for seed in range(500):
        t = Traffic(seed, **traffic)
        cart = t.carts[0]
        if cart.start == (8., 0.) and cart.end == (2., 0.) and cart.progress < .4:
            break
    else:
        raise AssertionError("No westbound cart")
    layout = dict(traffic=traffic, scene_seed=seed, start=(3., .5, 0.), goal=(7.5,.5,0.),
                  boxes=[(5.,.95,5.,.1),(5.,.05,5.,.1),(2.5,.5,.1,.5)], limit=18.)
    assert not fair(layout)
    assert fair(dict(layout, traffic=dict(traffic, carts=0)))
