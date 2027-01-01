"""Guard-free PPO from random initialization on a fixed mixture of tasks."""
from collections import Counter
from functools import partial
import json
import math
import random
import resource
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from uc2_learning.env.geometry import DT_DECISION
from uc2_learning.env.scratch_inputs import OBSERVATION_VERSION
from uc2_learning.limits import VELOCITY_LIMITS
from uc2_learning.rl import SCRATCH_REWARD_VERSION, attack
from uc2_learning.rl.diagnostics import Trace, write_traces
from uc2_learning.rl.goal_encoder import GoalEncoder
from uc2_learning.rl.mixed import (
    FAMILIES,
    GENERATOR_VERSION,
    PLANNER_FAMILIES,
    PLANNER_WEIGHTS,
    PREDICTIVE_FAMILIES,
    PREDICTIVE_WEIGHTS,
    WEIGHTS,
    MixedWarehouse,
    fixed_suite,
)

EVAL_INTERVAL = 32768
# Checkpoint selection for adversarial runs: knob attacks on the validation split.
HARD_PER_FAMILY, HARD_SEED, HARD_WORKERS, HARD_INTERVAL = 30, 4242, 4, 98304
# Adversarial PPO: larger updates than the parent run, and the critic alone for the first few.
ADVERSARIAL = dict(n_steps=2048, batch_size=512, n_epochs=5, learning_rate=1.5e-4, clip_range=.2, target_kl=.02)
FREEZE_UPDATES = 5
DIAGNOSTICS = ("std", "entropy_loss", "value_loss", "explained_variance",
               "approx_kl", "clip_fraction", "learning_rate")


def worker(mode, seed, reward_version, attacks=None, attack_fraction=0.):
    return Monitor(MixedWarehouse(mode, seed, reward_version=reward_version,
                                  attacks=attacks, attack_fraction=attack_fraction))


def failed_attacks(path):
    with open(path) as stream:
        rows = [json.loads(line) for line in stream]
    if any(row.get("split", "train") != "train" for row in rows):
        raise ValueError("Train only on attacks from the train split; other rows are held out")
    failed = [row["attack"] for row in rows if row["failed"]]
    if not failed:
        raise ValueError(f"No failed attacks in {path}")
    return failed


def evaluate(model, mode, split, folder, controller, save_traces):
    from uc2_learning.rl.pilot import direct, event

    started = time.monotonic()
    cases = []
    rv = model.pilot["reward_version"]
    predictive_ft = rv == 13
    include_warehouse = rv in (11, 13)
    families = PREDICTIVE_FAMILIES if predictive_ft else (PLANNER_FAMILIES if include_warehouse else FAMILIES)
    for family, seed in fixed_suite(split, include_warehouse=include_warehouse, predictive_ft=predictive_ft):
        env = MixedWarehouse(mode, seed, fixed=(split, family, seed),
                             reward_version=rv)
        obs, _ = env.reset()
        trace = Trace(env.unwrapped)
        terminated = truncated = False
        while not (terminated or truncated):
            act = direct(obs) if controller == "direct" else model.predict(obs, deterministic=True)[0]
            obs, _, terminated, truncated, info = env.step(act)
            trace.record(env.unwrapped, info)
        row = trace.finish(seed, family, info)
        row["minimum_clearance_m"] = trace.minimum_clearance
        row["guard_interventions"] = trace.guard_interventions
        if save_traces:
            write_traces(folder, model.num_timesteps, split, controller, [
                dict(row, path=trace.path, goals=trace.goals, boxes=env.layout.get("boxes", []),
                     movers=env.layout.get("movers", []))])
        env.close()
        cases.append(row)
    outcomes = Counter(row["reason"] for row in cases)
    arrivals = [row["elapsed_s"] for row in cases if row["reason"] == "goal_reached"]
    metrics = dict(suite=split, controller=controller, outcomes=dict(outcomes),
                   success=len(arrivals)/len(cases), contacts=outcomes["contact"],
                   entered=sum(row["inside_s"] > 0 for row in cases),
                   median_closest_m=float(np.median([row["closest"] for row in cases])),
                   mean_arrival_s=float(np.mean(arrivals)) if arrivals else None,
                   mean_speed_mps=sum(row["distance_travelled"] for row in cases)
                   / sum(row["elapsed_s"] for row in cases),
                   mean_reverse_m=float(np.mean([row["reverse_m"] for row in cases])),
                   guard_interventions=sum(row["guard_interventions"] for row in cases),
                   by_family={family: dict(Counter(row["reason"] for row in cases if row["scene"] == family))
                              for family in families},
                   seconds=time.monotonic() - started)
    event(folder, "validation", step=model.num_timesteps, cases=cases, **metrics)
    return metrics


def run(args, folder, checkpoint):
    from uc2_learning.rl.pilot import Metrics, event, save

    torch.set_num_threads(1)
    cmd, mode, seed = (args[key] for key in ("command", "mode", "seed"))
    device = args["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    workers, rollout = args["workers"], args["rollout"]
    batch_steps = workers * rollout
    parallel = args.get("parallel_envs", False) and workers > 1
    model = PPO.load(checkpoint, device=device) if checkpoint else None
    reward_version = SCRATCH_REWARD_VERSION
    saved_version = getattr(model, "pilot", {}).get("reward_version")
    two_cart_only = args.get("two_cart_only", False)
    fine_tune = args.get("fine_tune", False)
    predictive_ft = (fine_tune and saved_version == 11) or saved_version == 13
    attacks, fraction = None, 0.
    if args.get("attacks"):
        if cmd != "train" or saved_version != 13 or fine_tune:
            raise ValueError("Adversarial training needs train resuming a V13 checkpoint")
        attacks, fraction = failed_attacks(args["attacks"]), args.get("attack_fraction", .3)
        rollout = ADVERSARIAL["n_steps"]
        args, batch_steps = dict(args, rollout=rollout), workers * rollout
    elif cmd == "train" and getattr(model, "pilot", {}).get("adversarial"):
        raise ValueError("This checkpoint comes from adversarial training; resume it with --adversarial ROWS.jsonl")
    global_planner = args.get("global_planner", False) or saved_version in (11, 13) or predictive_ft
    if two_cart_only and (cmd != "train" or saved_version != 8):
        raise ValueError("Two-cart-only training requires a scratch V8 checkpoint")
    if (global_planner and not predictive_ft) and (two_cart_only or fine_tune):
        raise ValueError("Global-planner PPO starts fresh or resumes an existing matching job")
    if predictive_ft:
        reward_version = 13
    elif global_planner:
        reward_version = 11
    elif two_cart_only or saved_version == 10:
        reward_version = 10
    elif model is not None and cmd == "evaluate":
        if saved_version in (4, 5, 6, 7, 8):
            reward_version = saved_version
    if fine_tune and (cmd != "train" or model is None or reward_version not in (9, 13)):
        raise ValueError("Fine-tuning requires a scratch V8 (to V9) or V11 (to predictive fine-tune) checkpoint")
    contract = dict(recipe="scratch", curriculum="none", reward_version=reward_version,
                    observation_version=OBSERVATION_VERSION, generator_version=GENERATOR_VERSION,
                    guard_enabled=False, velocity_limits=VELOCITY_LIMITS, mode=mode, seed=seed)
    if global_planner:
        contract["global_planner"] = True
    if predictive_ft:
        contract["predictive_planner"] = True
    mixture = (dict(zip(PREDICTIVE_FAMILIES, PREDICTIVE_WEIGHTS)) if predictive_ft
               else (dict(zip(PLANNER_FAMILIES, PLANNER_WEIGHTS)) if global_planner
                     else dict(zip(FAMILIES, WEIGHTS))))
    if checkpoint:
        if fine_tune and reward_version == 13:
            expected = {k: v for k, v in contract.items() if k != "predictive_planner"}
            expected["reward_version"] = 11
        elif fine_tune or two_cart_only:
            expected = dict(contract, reward_version=8)
        else:
            expected = contract
        if any(getattr(model, "pilot", {}).get(k) != v for k, v in expected.items()):
            raise ValueError("Scratch checkpoint differs from the current training contract")
        probe = model.predict(model.probe_obs, deterministic=True)[0]
        np.testing.assert_allclose(probe, model.probe_action, atol=1e-5, rtol=1e-4)
        if (cmd == "train" and not fine_tune
                and ((not attacks and model.n_steps != rollout) or len(model.streams) != workers)):
            raise ValueError("Resume with the original workers and rollout")
    initial = model.num_timesteps if model else 0
    start = time.monotonic()
    cpu_start = time.process_time()
    validation_seconds = 0.
    optimizer_steps = 0
    target = initial + args["steps"]
    event(folder, "start", step=initial, **contract, mixture=mixture)
    if cmd == "evaluate":
        for controller in ("ppo", "direct"):
            metrics = evaluate(model, mode, args["split"], folder, controller, save_traces=True)
            validation_seconds += metrics["seconds"]
        step = initial
    else:
        factories = [partial(worker, mode, seed + i, reward_version, attacks, fraction) for i in range(workers)]
        vec = SubprocVecEnv(factories, start_method="spawn") if parallel else DummyVecEnv(factories)
        try:
            if model is None or fine_tune or attacks:
                source = model
                model = PPO(
                    "MultiInputPolicy" if mode == "full" else "MlpPolicy", vec, device=device,
                    seed=seed, n_steps=rollout,
                    batch_size=min(128, batch_steps),
                    n_epochs=4 if predictive_ft else 5,
                    learning_rate=.00006 if predictive_ft else .0002,
                    clip_range=.15 if predictive_ft else .2,
                    gamma=.997, gae_lambda=.97,
                    target_kl=.012 if predictive_ft else .02,
                    use_sde=False,
                    ent_coef=.001 if predictive_ft else (.003 if global_planner else .001),
                    policy_kwargs=dict(features_extractor_class=GoalEncoder, share_features_extractor=False,
                                       net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-.5),
                ) if not attacks else PPO(
                    source.policy_class, vec, device=device, seed=seed, gamma=.997, gae_lambda=.97,
                    use_sde=False, ent_coef=.001, policy_kwargs=source.policy_kwargs, **ADVERSARIAL)
                model.pilot = dict(contract, best=None)
                if attacks:
                    model.policy.load_state_dict(source.policy.state_dict())
                    model.num_timesteps = initial
                    model.pilot = dict(source.pilot, best=None, adversarial=True)
                    for i, stream in enumerate(source.streams):
                        vec.env_method("restore_stream", stream, indices=i)
                elif fine_tune:
                    if predictive_ft:
                        # V13 keeps V11's exact reward scale, so transfer BOTH actor and critic!
                        model.policy.load_state_dict(source.policy.state_dict())
                    else:
                        for name in ("pi_features_extractor", "action_net"):
                            getattr(model.policy, name).load_state_dict(getattr(source.policy, name).state_dict())
                        model.policy.mlp_extractor.policy_net.load_state_dict(
                            source.policy.mlp_extractor.policy_net.state_dict())
                        with torch.no_grad():
                            model.policy.log_std.copy_(source.policy.log_std)
                    probe = model.predict(source.probe_obs, deterministic=True)[0]
                    np.testing.assert_allclose(probe, source.probe_action, atol=1e-5, rtol=1e-4)
                    model.num_timesteps = initial
                    model.pilot["fine_tuned_from"] = args.get("parent")
                    event(folder, "fine_tune", step=initial, source_reward_version=saved_version,
                          entropy_coefficient=model.ent_coef)
            else:
                model.set_env(vec)
                if two_cart_only:
                    model.pilot = dict(contract, best=None)
                    event(folder, "two_cart_only", step=initial, source_reward_version=8,
                          entropy_coefficient=model.ent_coef)
                for i, stream in enumerate(model.streams):
                    vec.env_method("restore_stream", stream, indices=i)
                py, np_state, cpu, gpu = model.random_states
                random.setstate(py)
                np.random.set_state(np_state)
                torch.set_rng_state(cpu.cpu())
                if gpu and device == "cuda":
                    torch.cuda.set_rng_state_all([s.cpu() for s in gpu[:torch.cuda.device_count()]])
            model.set_logger(configure(format_strings=[]))
            callback = Metrics(folder)

            def count_step(*_):
                nonlocal optimizer_steps
                optimizer_steps += 1

            model.policy.optimizer.register_step_post_hook(count_step)
            step = initial

            def hard_validation():
                nonlocal validation_seconds
                began = time.monotonic()
                rows = attack.survey(folder/"latest.zip", HARD_PER_FAMILY, HARD_SEED, HARD_WORKERS,
                                     split="validation")
                success = sum(not row["failed"] for row in rows) / len(rows)
                contacts = sum(row["reason"] == "contact" for row in rows)
                seconds = time.monotonic() - began
                validation_seconds += seconds
                event(folder, "hard_validation", step=step, success=success, contacts=contacts,
                      cases=len(rows), seconds=seconds, families=attack.summarize(rows))
                return [success, -contacts]

            if attacks:
                # The stored best is on another scale, so the starting policy is the one to beat.
                save(model, vec, folder, False)
                validation_seconds += evaluate(model, mode, "validation", folder, "ppo",
                                               save_traces=False)["seconds"]
                model.pilot["best"] = hard_validation()
                save(model, vec, folder, True)
            actor = [*model.policy.pi_features_extractor.parameters(),
                     *model.policy.mlp_extractor.policy_net.parameters(),
                     *model.policy.action_net.parameters(), model.policy.log_std] if attacks else []
            interval = HARD_INTERVAL if attacks else EVAL_INTERVAL
            updates = 0
            while step < target:
                for parameter in actor:
                    parameter.requires_grad_(updates >= FREEZE_UPDATES)
                updates += 1
                callback.samples = []
                model.learn(batch_steps, callback=callback, reset_num_timesteps=False)
                previous, step = step, model.num_timesteps
                data = np.asarray(callback.samples)
                stats = {field: float(model.logger.name_to_value["train/"+field]) for field in DIAGNOSTICS}
                stats = {field: value if math.isfinite(value) else None for field, value in stats.items()}
                event(folder, "update", step=step, ppo=stats, guard=float(data[:, 0].mean()),
                      contacts=int(data[:, 1].sum()), reverse_m=float(data[:, 2].sum()),
                      angular_speed=float(data[:, 3].mean()), goal_error=float(data[:, 4].mean()),
                      saturation=data[:, 5:].mean(axis=0).tolist())
                finished = step >= target or time.monotonic() - start >= args["seconds"]
                due = step // interval > previous // interval
                if cmd == "train" and (due or finished):
                    if due or attacks:
                        save(model, vec, folder, False)
                    validation = evaluate(model, mode, "validation", folder, "ppo", save_traces=finished)
                    validation_seconds += validation["seconds"]
                    # Use approach quality to break ties while arrivals are rare.
                    rank = [validation["success"], -validation["contacts"],
                            -(validation["mean_arrival_s"] or 0.), validation["entered"],
                            -validation["median_closest_m"]]
                    if attacks:
                        rank = hard_validation()
                    best = model.pilot["best"] is None or rank > model.pilot["best"]
                    if best:
                        model.pilot["best"] = rank
                    save(model, vec, folder, best)
                if finished:
                    break
        finally:
            vec.close()
    elapsed = time.monotonic() - start
    transitions = step - initial
    throughput = transitions / max(elapsed - validation_seconds, 1e-9)
    return dict(arguments=args, **contract, mixture=mixture,
                start_step=initial, step=step, transitions=transitions, optimizer_steps=optimizer_steps,
                seconds=elapsed, steps_per_second=throughput,
                hours_per_million=1e6/throughput/3600 if throughput else None,
                validation_seconds=validation_seconds, budget_reached=transitions >= args["steps"],
                parallel_envs=parallel, episode_rate_hz=round(1/DT_DECISION),
                cpu_core_percent=100*(time.process_time() - cpu_start)/elapsed,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (2**20 if sys.platform == "darwin" else 1024),
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
