"""Taught bay escape: the teacher's labels and an actor-only fit."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from uc2_learning.rl.attack import label
from uc2_learning.rl.mixed import MixedWarehouse
from uc2_learning.rl.teach import teach, teacher

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "pred_astar_ppo.zip"


def test_teacher_backs_straight_out_of_narrow_bays_only():
    own = np.array([.3, .2], np.float32)
    seen = set()
    for seed in range(12):
        env = MixedWarehouse("vector", 0, fixed=("train", "bay", seed), reward_version=13)
        env.reset()
        kind, lesson = label("bay", env.layout), teacher("bay", env.layout)
        seen.add(kind)
        action = lesson(env.env.get_robot_pose(), own)
        if kind == "bay_wide":
            assert action is own
            continue
        start = env.layout["start"]
        for _ in range(500):  # reverse is only 0.05 m/s
            if action is own:
                break
            assert action[0] == -1. and abs(action[1]) <= .2
            info = env.step(action)[4]
            assert not info["contact"]
            action = lesson(env.env.get_robot_pose(), own)
        x, y, _ = env.env.get_robot_pose()
        assert action is own and np.hypot(x - start[0], y - start[1]) > .9
        assert lesson(start, own) is own  # once out, the policy keeps control
    assert seen == {"bay_narrow", "bay_wide"}
    assert teacher("crossing", env.layout)(env.layout["start"], own) is own


def test_teach_fits_only_the_actor_and_keeps_the_source(tmp_path):
    from stable_baselines3 import PPO

    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="source"):
        teach(CHECKPOINT, CHECKPOINT, episodes=4, steps=5)
    teach(CHECKPOINT, tmp_path / "taught.zip", workers=2, episodes=8, steps=20)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == digest
    source, taught = (PPO.load(path, device="cpu") for path in (CHECKPOINT, tmp_path / "taught.zip"))
    before, after = source.policy.state_dict(), taught.policy.state_dict()
    actor = ("features_extractor.", "pi_features_extractor.",  # SB3 aliases the first
             "mlp_extractor.policy_net.", "action_net.")
    changed = [name for name in before if not before[name].equal(after[name])]
    assert changed and all(name.startswith(actor) for name in changed)
    assert taught.pilot == dict(source.pilot, taught=True)
    np.testing.assert_allclose(taught.predict(taught.probe_obs, deterministic=True)[0],
                               taught.probe_action, atol=1e-5, rtol=1e-4)
