"""Replay validation contacts to diagnose scan sensitivity and the reward for waiting."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from uc2_learning.rl import attack, paired
from uc2_learning.rl.cart_policy import observe
from uc2_learning.rl.cart_rl import PARENT
from uc2_learning.rl.mixed import MixedWarehouse


def flatten_history(obs):
    flat = obs.copy()
    flat[:, :72] = obs[-1, :72]
    return flat


def probe(row):
    if row["split"] != "validation" or row["family"] not in paired.CART_FAMILIES:
        raise ValueError("Only validation cart scenes")
    model = attack._model
    env = MixedWarehouse("vector", 0, reward_version=13)
    obs, _ = env.reset(options={"case": attack.build(row["attack"], "validation")})
    sim = env.unwrapped
    steps = round(row["elapsed_s"] * 10)
    seen = False
    deltas, history = [], []
    held = None
    for i in range(steps):
        encounter = observe(sim.get_robot_pose(), sim.get_goal_pose(),
                            env._predictive_planner._prev_tracks, sim._elapsed_s)
        if encounter and steps - i >= 15:
            seen = True
        if steps - i == 20:
            held = copy.deepcopy(env)
        action = model.predict(obs, deterministic=True)[0]
        if 15 <= steps - i <= 30:
            alternative = model.predict(flatten_history(obs), deterministic=True)[0]
            deltas.append(float(np.max(np.abs(action - alternative))))
        obs, reward, done, timeout, info = env.step(action)
        history.append(reward)
        if done or timeout:
            break
    if len(history) != steps or info["terminal_reason"] != row["reason"]:
        raise RuntimeError("Replay diverged")
    result = dict(family=row["family"], seed=row["attack"]["seed"], seen=seen,
                  failed=row["failed"], mover=info["mover_clearance"] <= 0.,
                  delta=max(deltas, default=0.))
    if result["mover"] and held is not None:
        total = stall = 0.
        i = 0
        while True:
            action = (0., 0.) if i < 35 else model.predict(obs, deterministic=True)[0]
            obs, reward, done, timeout, info = held.step(action)
            total += reward
            if i < 35:
                stall += info["reward_components"]["stall"]
            if done or timeout:
                break
            i += 1
        result.update(saved=info["arrived"], stall=stall, gain=total - sum(history[-20:]))
    if held is not None:
        held.close()
    env.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = [r for r in map(json.loads, args.rows.read_text().splitlines())
            if r["family"] in paired.CART_FAMILIES]
    with attack._pool(PARENT, args.workers) as pool:
        for result in pool.map(probe, rows):
            print(json.dumps(result))
