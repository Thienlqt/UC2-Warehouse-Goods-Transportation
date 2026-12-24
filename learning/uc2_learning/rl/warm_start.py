"""Initialize the policy on empty-aisle demonstrations before PPO collects rollouts."""
import math

import numpy as np
import torch

from uc2_learning.rl.curriculum import PilotEnv, practice, scenario


def demonstration_action(obs):
    x, y, sin_yaw, cos_yaw = (obs["vector"] if isinstance(obs, dict) else obs)[-1, 74:78]
    distance = math.hypot(x, y)
    if distance <= .20:
        return np.array([0., np.clip(3. * math.atan2(sin_yaw, cos_yaw), -.9, .9)], np.float32)
    bearing = math.atan2(y, x)
    drive = min(.95, 7. * (distance - .17)) * max(0., (math.cos(bearing) - .85) / .15)
    return np.array([drive, np.clip(3. * bearing, -.9, .9)], np.float32)


def warm_start(model, mode, reward_version, seed, limits):
    """Fit actions on successful demos and on states visited by the learned policy."""
    rng = np.random.default_rng(seed + 32000)
    env = PilotEnv(obs_mode=mode, traffic_split="train", reward_version=reward_version,
                   velocity_limits=limits)
    observations, actions = [], []
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=.001)
    transitions, successful_demos = 0, 0
    training_log = []

    for episodes, use_policy in ((128, 0.), (48, .75), (48, .90)):
        for i in range(episodes):
            stage = ("1B", "1C", "1D", "all")[i % 4]
            opts = scenario(1, rng) if stage == "all" else practice(stage, rng)
            env.motor_response["lag"] = float(rng.uniform(.24, .36))
            obs, _ = env.reset(seed=int(rng.integers(2**32)), options=opts)
            episode_obs, episode_actions = [], []
            while True:
                action = demonstration_action(obs)
                episode_obs.append(obs)
                episode_actions.append(action)
                if use_policy and rng.random() < use_policy:
                    action = model.predict(obs, deterministic=True)[0]
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    transitions += len(episode_actions)
                    # Initial data should show completed maneuvers. Correction data
                    # also includes failures so recovery actions can be learned.
                    reached = info["terminal_reason"] == "goal_reached"
                    if reached and not use_policy:
                        successful_demos += 1
                    if reached or use_policy:
                        observations.extend(episode_obs)
                        actions.extend(episode_actions)
                    break
        if not actions:
            raise RuntimeError("The empty-aisle teacher produced no successful demonstrations")
        labels = np.asarray(actions)
        inputs = np.stack(observations)
        for _ in range(14):
            for idx in np.array_split(rng.permutation(len(labels)), math.ceil(len(labels) / 256)):
                tensor, _ = model.policy.obs_to_tensor(inputs[idx])
                targets = torch.as_tensor(labels[idx], device=model.device)
                predicted = model.policy.get_distribution(tensor).mode()
                loss = torch.nn.functional.smooth_l1_loss(predicted, targets, beta=.10)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.)
                optimizer.step()
        training_log.append(float(loss.item()))
    env.close()
    # Sample from every phase, including recovery states. Keep the initialized
    # policy's own predictions so rehearsal preserves the behavior we validate.
    sample = rng.choice(len(labels), size=min(2048, len(labels)), replace=False)
    mentor_obs = inputs[sample]
    with torch.no_grad():
        mentor_tensor, _ = model.policy.obs_to_tensor(mentor_obs)
        mentor_actions = model.policy.get_distribution(mentor_tensor).mode().cpu().numpy()
    model.rehearsal_data = (mentor_obs, mentor_actions)
    return dict(transitions=transitions, successful_demonstrations=successful_demos,
                rehearsal_examples=len(sample), loss=training_log)


def rehearse(model, seed, data=None):
    """Keep practiced actions available during PPO updates."""
    obs, actions = model.rehearsal_data if data is None else data
    rng = np.random.default_rng(seed + model.num_timesteps)
    indices = rng.permutation(len(actions))[:1024]
    return float(np.mean([
        imitation_update(model, obs[batch], actions[batch], model.policy.optimizer)
        for batch in np.array_split(indices, min(8, len(indices)))
    ]))


def warm_start_detours(model, seed, limits):
    """Teach detours from safe trajectories while retaining the empty-aisle actions."""
    from collections import Counter
    from uc2_learning.rl.detours import DetourTeacher, short_detour

    rng = np.random.default_rng(seed + 61000)
    env = PilotEnv(obs_mode="vector", traffic_split="train", velocity_limits=limits)
    mentor_obs, mentor_actions = model.rehearsal_data
    observations, actions = [], []
    successful = Counter()
    attempted = Counter()
    transitions = 0
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=.00045)

    try:
        for episodes, correction in ((48, False), (24, True)):
            for i in range(episodes):
                short = i % 2 == 0
                opts = short_detour(rng) if short else scenario(2, rng, i//2)
                # Full layouts use randomized training positions as well as headings.
                if not short:
                    offset = float(rng.uniform(-.12, .12))
                    opts["layout"]["boxes"] = [
                        (x + (offset if hx < 2 else 0), y, hx, hy)
                        for x, y, hx, hy in opts["layout"]["boxes"]]
                env.motor_response["lag"] = float(rng.uniform(.24, .36))
                obs, _ = env.reset(seed=int(rng.integers(2**32)), options=opts)
                teacher = DetourTeacher(env)
                kind = "short_box" if short else opts["scene"]
                attempted[kind] += 1
                if not teacher.waypoints:
                    continue
                episode_obs, episode_actions = [], []
                # Recovery data follows the learned actor on some steps. The reference
                # replans periodically, so its labels still describe a safe way out.
                blocked_ticks = ticks = 0
                while True:
                    if correction and (blocked_ticks >= 10 or ticks % 40 == 0):
                        teacher = DetourTeacher(env)
                        if not teacher.waypoints:
                            break
                    label = teacher.action(env.get_robot_pose())
                    action = model.predict(obs, deterministic=True)[0] if correction and rng.random() < .65 else label
                    episode_obs.append(obs)
                    episode_actions.append(label)
                    obs, _, done, timeout, info = env.step(action)
                    ticks += 1
                    blocked_ticks = blocked_ticks + 1 if info["command"]["guard_intervened"] else 0
                    if done or timeout:
                        reached = info["terminal_reason"] == "goal_reached"
                        if reached and not correction:
                            successful[kind] += 1
                        # Preserve demonstration quality. Recovery states are allowed.
                        if reached or correction:
                            # A long timeout should not drown out the turns in other episodes.
                            take = rng.choice(len(episode_actions), min(320, len(episode_actions)), replace=False)
                            observations.extend(episode_obs[j] for j in take)
                            actions.extend(episode_actions[j] for j in take)
                        break
                transitions += ticks
            if not successful["short_box"] or not successful["open_box"]:
                raise RuntimeError("No successful box-detour demonstrations. Check the training layouts.")
            inputs, targets = np.stack(observations), np.asarray(actions)
            for _ in range(20 if not correction else 12):
                for idx in np.array_split(rng.permutation(len(targets)), math.ceil(len(targets)/192)):
                    retain = rng.integers(len(mentor_actions), size=64)
                    obs_batch = np.concatenate((inputs[idx], mentor_obs[retain]))
                    actions_batch = np.concatenate((targets[idx], mentor_actions[retain]))
                    imitation_update(model, obs_batch, actions_batch, optimizer)
    finally:
        env.close()

    sample = rng.choice(len(targets), size=min(2048, len(targets)), replace=False)
    model.detour_data = (inputs[sample], targets[sample])
    # The actor changed outside PPO. Avoid using momentum from its old objective.
    model.policy.optimizer.state.clear()
    return dict(transitions=transitions, attempts=dict(attempted), successful=dict(successful),
                rehearsal_examples=len(sample))


def imitation_update(model, obs, actions, optimizer):
    tensor, _ = model.policy.obs_to_tensor(obs)
    target = torch.as_tensor(actions, device=model.device)
    prediction = model.policy.get_distribution(tensor).mode()
    loss = torch.nn.functional.smooth_l1_loss(prediction, target, beta=.10)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
    optimizer.step()
    return loss.item()


def warm_start_escapes(model, seed, limits):
    """Teach the new maneuver while distilling both previously validated skills."""
    from collections import Counter
    from uc2_learning.rl.escapes import EscapeTeacher, escape_layout

    rng = np.random.default_rng(seed + 83000)
    env = PilotEnv(obs_mode="vector", traffic_split="train", velocity_limits=limits)
    # Store targets from the policy entering Level 3. The original buffers were
    # labeled earlier in training, before that checkpoint learned its final policy.
    mentors = []
    with torch.no_grad():
        for obs, _ in (model.rehearsal_data, model.detour_data):
            tensor, _ = model.policy.obs_to_tensor(obs)
            targets = model.policy.get_distribution(tensor).mode().cpu().numpy()
            mentors.append((obs, targets))
    model.rehearsal_data, model.detour_data = mentors
    observations, actions = [], []
    attempted, successful = Counter(), Counter()
    transitions = 0
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=.0004)

    try:
        for episodes, correction in ((40, False), (16, True)):
            for i in range(episodes):
                short = i % 2 == 0
                kind = "short_escape" if short else "dead_end"
                if not short and i % 4 == 1:
                    opts = scenario(3, rng, i)
                else:
                    opts = escape_layout(rng, short=short)
                env.motor_response["lag"] = float(rng.uniform(.24, .36))
                obs, _ = env.reset(seed=int(rng.integers(2**32)), options=opts)
                teacher = EscapeTeacher(env)
                attempted[kind] += 1
                demo_obs, demo_actions = [], []
                for tick in range(750):
                    if correction and tick % 40 == 0:
                        teacher = EscapeTeacher(env)
                    label = teacher.action(env.get_robot_pose())
                    action = model.predict(obs, deterministic=True)[0] if correction and rng.random() < .6 else label
                    demo_obs.append(obs)
                    demo_actions.append(label)
                    obs, _, done, timeout, info = env.step(action)
                    if done or timeout:
                        break
                transitions += len(demo_actions)
                reached = info["terminal_reason"] == "goal_reached"
                if reached and not correction:
                    successful[kind] += 1
                if reached or correction:
                    take = rng.choice(len(demo_actions), min(384, len(demo_actions)), replace=False)
                    observations.extend(demo_obs[j] for j in take)
                    actions.extend(demo_actions[j] for j in take)
            if not all(successful[kind] for kind in ("short_escape", "dead_end")):
                raise RuntimeError("No successful demonstrations for one of the dead-end layouts")
            inputs, targets = np.stack(observations), np.asarray(actions)
            for _ in range(22 if not correction else 14):
                for idx in np.array_split(rng.permutation(len(targets)), math.ceil(len(targets)/160)):
                    batches = [(inputs[idx], targets[idx])]
                    for old_obs, old_targets in mentors:
                        keep = rng.integers(len(old_targets), size=48)
                        batches.append((old_obs[keep], old_targets[keep]))
                    imitation_update(model, np.concatenate([x for x, _ in batches]),
                                     np.concatenate([y for _, y in batches]), optimizer)
    finally:
        env.close()
    sample = rng.choice(len(targets), size=min(2048, len(targets)), replace=False)
    model.escape_data = (inputs[sample], targets[sample])
    model.policy.optimizer.state.clear()
    return dict(transitions=transitions, attempts=dict(attempted), successful=dict(successful),
                rehearsal_examples=len(sample))
