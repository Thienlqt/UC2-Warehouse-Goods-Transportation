"""Bounded SB3 updates, deterministic validation and resumable headless runs."""
from collections import Counter
import copy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import shutil
import time
import zipfile

import numpy as np
import torch
from torch import nn
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from uc2_learning.env.warehouse_env import WarehouseEnv
from uc2_learning.rl.curriculum import PilotEnv, TrainingEnv, scenario, practice, advance, STAGES
from uc2_learning.rl.detours import compare_controllers
from uc2_learning.rl.diagnostics import Trace, write_traces, render
from uc2_learning.rl.warm_start import rehearse, warm_start, warm_start_detours, warm_start_escapes
from uc2_learning.limits import LEGACY_VELOCITY_LIMITS, VELOCITY_LIMITS

ROOT = Path(__file__).resolve().parents[2]


class Encoder(BaseFeaturesExtractor):
    def __init__(self, space):
        super().__init__(space, features_dim=128)
        self.vector = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.Tanh(),
                                    nn.Linear(128, 128), nn.Tanh())
        if hasattr(space, "spaces"):
            self.image = nn.Sequential(nn.Conv2d(4, 16, 5, 3), nn.ReLU(),
                                       nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
                                       nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, 128))

    def forward(self, obs):
        if isinstance(obs, dict):
            return self.vector(obs["vector"]) + self.image(obs["map"])
        return self.vector(obs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(folder, name, **fields):
    row = json.dumps(dict(event=name, **fields), allow_nan=False)
    with (folder / "progress.jsonl").open("a") as stream:
        print(row, file=stream)
    if name != "episode":
        if name == "validation":
            print(json.dumps({k:v for k,v in fields.items() if k != "cases"}), flush=True)
        else:
            print(row, flush=True)


class Metrics(BaseCallback):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.last = time.monotonic()

    def _on_rollout_end(self):
        self.rollout_finished = time.monotonic()

    def _on_step(self):
        for idx, info in enumerate(self.locals["infos"]):
            v, w = info["command"]["measured_velocity"]
            self.samples.append([info["command"]["guard_intervened"], info["contact"],
                                 max(-v, 0)*.1, abs(w), info["pos_error"],
                                 *list(np.abs(self.locals["actions"][idx]) >= 1)])
            if self.locals["dones"][idx]:
                start = {"start_distance_m": info["start_distance_m"]} if "start_distance_m" in info else {}
                event(self.folder, "episode", step=self.num_timesteps, worker=idx,
                      difficulty=info["difficulty"], level=info["case_level"],
                      reason=info["terminal_reason"], error=info["pos_error"],
                      seconds=info["elapsed_s"], reward=float(info["episode"]["r"]), **start)
        if time.monotonic() - self.last >= 60:
            event(self.folder, "heartbeat", step=self.num_timesteps)
            self.last = time.monotonic()
        return True


def direct(obs):
    frame = (obs["vector"] if isinstance(obs, dict) else obs)[-1]
    x, y, s, c = frame[74:78]
    distance = math.hypot(x, y)
    angle = math.atan2(y, x) if distance > .20 else math.atan2(s, c)
    return np.clip([min(1., 3*distance) if distance > .20 and abs(angle)<.4 else 0.,
                    2*angle if abs(angle) > .06 else 0.], -1., 1.)


def evaluate(model, mode, level, cases, controller="ppo", *, stage=None, folder=None):
    start = time.monotonic()
    version = model.pilot.get("reward_version", 1)
    limits = model.pilot.get("velocity_limits", LEGACY_VELOCITY_LIMITS)
    env_options = dict(obs_mode=mode, traffic_split="validation", velocity_limits=limits)
    env = PilotEnv(**env_options, reward_version=version) if version >= 2 else WarehouseEnv(**env_options)
    rows, traces = [], []
    suite = stage or f"level-{level}"
    for i in range(cases):
        seed = 800 + i
        rng = np.random.default_rng(seed+10000)
        if model.pilot.get("recipe") == "assisted" and stage in ("1C", "1D", "1E", "1F"):
            # Pair opposite headings at the same radius, map mode and sensor seed.
            pair = min(i, 9 - i)
            seed = 800 + pair
            opts = practice(stage, np.random.default_rng(seed+10000), pair)
            if i > 4:
                x, y, yaw = opts["goal_pose"]
                opts["goal_pose"] = (x, -y, -yaw)
        else:
            opts = practice(stage, rng, i) if stage else scenario(level, rng, i)
        obs, _ = env.reset(seed=seed, options=dict(opts, traffic_seed=seed))
        trace = Trace(env)
        while True:
            if controller == "ppo":
                action = model.predict(obs, deterministic=True)[0]
            else:
                action = direct(obs) if controller == "direct" else [0, 0]
            obs, r, done, timeout, info = env.step(action)
            trace.record(env, info)
            if done or timeout:
                row = trace.finish(seed, opts["scene"], info)
                rows.append(row)
                traces.append(dict(**row, path=trace.path, goals=trace.goals))
                break
    env.close()
    if folder:
        write_traces(folder, model.num_timesteps, suite, controller, traces)
    arrivals = [r["elapsed_s"] for r in rows if r["reason"] == "goal_reached"]
    return dict(level=level, suite=suite, controller=controller, cases=rows,
                mean_arrival_s=sum(arrivals)/len(arrivals) if arrivals else None,
                mean_speed_mps=sum(r["distance_travelled"]/r["elapsed_s"] for r in rows)/cases,
                mean_reverse_m=sum(r["reverse_m"] for r in rows)/cases,
                outcomes=dict(Counter(r["outcome"] for r in rows)),
                entered=sum(r["inside_s"] > 0 for r in rows)/cases,
                success=sum(r["reason"]=="goal_reached" for r in rows)/cases,
                contacts=sum(r["reason"]=="contact" for r in rows),
                reward=sum(r["reward"] for r in rows)/cases, seconds=time.monotonic()-start)


def make_env(mode, seed, level, stage, reward_version, limits, escape_curriculum=False):
    return Monitor(TrainingEnv(mode, seed, level, stage, reward_version, velocity_limits=limits,
                               escape_curriculum=escape_curriculum))


def save(model, vec, folder, best, stage_best=None):
    # Retain an inference probe for checking restores across jobs and devices.
    probe = vec.observation_space
    model.probe_obs = probe.sample()
    model.probe_action = model.predict(model.probe_obs, deterministic=True)[0]
    model.streams = [rng.bit_generator.state for rng in vec.get_attr("stream")]
    model.random_states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                           torch.cuda.get_rng_state_all() if model.device.type == "cuda" else [])
    tmp = folder / "pending.zip"
    model.save(tmp)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or not {"policy.pth", "policy.optimizer.pth", "data"} <= set(z.namelist()):
            raise IOError("Invalid PPO checkpoint")
    tmp.replace(folder / "latest.zip")
    for name in (("best.zip" if best else None), stage_best):
        if name:
            shutil.copyfile(folder/"latest.zip", tmp)
            tmp.replace(folder/name)


def checkpoint_rank(state, val, assisted):
    # Rank comparable suites by arrivals before using arrival time or distance.
    if not assisted:
        return [state["level"], -val["contacts"], val["success"], val["reward"]]
    stage = state["stage"]
    stage_index = STAGES.index(stage) if stage in STAGES else 0
    if stage is None and ((state.get("detour_curriculum") and state["level"] == 2)
                          or (state.get("escape_curriculum") and state["level"] == 3)):
        stage_index = 1
    rate = val["entered"] if stage == "1A" else val["success"]
    error = sum(case["error"] for case in val["cases"]) / len(val["cases"])
    arrivals = [case["elapsed_s"] for case in val["cases"] if case["reason"] == "goal_reached"]
    arrival_time = sum(arrivals) / len(arrivals) if arrivals else 0.
    return [state["level"], -val["contacts"], stage_index, rate, val["success"], -arrival_time, -error]


def run(a, folder, checkpoint=None):
    torch.set_num_threads(1)
    cfg = yaml.safe_load((ROOT/"configs/ppo.yaml").read_text())
    params = cfg["ppo"]
    limits = {key: cfg["simulator"][key] for key in VELOCITY_LIMITS}
    if limits != VELOCITY_LIMITS:
        raise ValueError("PPO simulator speed settings differ from the action scaler")
    split = yaml.safe_load((ROOT/"configs/splits.yaml").read_text())
    device = a["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    cmd, mode, seed = a["command"], a["mode"], a["seed"]
    n, rollout = a["workers"], a["rollout"]
    batch = min(params["batch_size"], n*rollout)
    if n*rollout % batch:
        raise ValueError("Rollout size must be divisible by minibatch size")
    gradual = a.get("curriculum", "original") == "gradual"
    recipe = a.get("recipe", "legacy")
    assisted = recipe == "assisted"
    if assisted and (not gradual or a.get("reward_version") != 2 or mode != "vector"):
        raise ValueError("The assisted recipe uses vector observations, V2 and the gradual curriculum")
    policy_kwargs = dict(features_extractor_class=Encoder, net_arch=[])
    if assisted:
        policy_kwargs.update(share_features_extractor=False, log_std_init=-1.4)
    else:
        policy_kwargs["log_std_init"] = -.8
    state = dict(reward_version=a.get("reward_version", 2), curriculum=a.get("curriculum", "original"),
                 recipe=recipe, velocity_limits=limits, stage="1A" if gradual else None, next_practice=8192, level=1, streak=0, best=None, next_eval=params["eval_interval_steps"], seed=seed,
                 mode=mode, schema=cfg["feature_schema"], splits=split, device=device)
    previous = None
    start_detours = False
    start_escapes = False
    if checkpoint:
        # Rebind the notebook-defined encoder locally. Pickled Python bytecode
        # from another interpreter version can crash on the first forward pass.
        previous = PPO.load(checkpoint, device=device, custom_objects={
            "policy_kwargs": policy_kwargs,
        })
        np.testing.assert_allclose(previous.predict(previous.probe_obs, deterministic=True)[0],
                                   previous.probe_action, atol=1e-4, rtol=1e-4)
        old = previous.pilot
        old_limits = old.get("velocity_limits", LEGACY_VELOCITY_LIMITS)
        if cmd == "train" and limits != old_limits:
            raise ValueError("Checkpoint speed limits differ. Start a fresh run at the new limits.")
        if cmd == "train" and (old.get("reward_version") not in (2, 3)
                               or old["reward_version"] != state["reward_version"]
                               or old.get("curriculum", "original") != state["curriculum"]
                               or old.get("recipe", "legacy") != recipe):
            raise ValueError("Reward, recipe or curriculum mismatch. Start a fresh pilot.")
        for key in ("schema", "splits", "seed"):
            if old[key] != state[key]:
                raise ValueError(f"Checkpoint mismatch in {key}")
        if old["mode"] != mode and not (old["mode"]=="vector" and mode=="full" and cmd=="train"):
            raise ValueError("Incompatible observation modes")
        state = copy.deepcopy(old)
        event(folder, "restore", step=previous.num_timesteps, old_device=old["device"], device=device)
        state["device"] = device
        state["velocity_limits"] = old_limits
        if cmd == "train" and a.get("detour_curriculum") and not state.get("detour_curriculum"):
            if (not assisted or state["stage"] != "1G" or state["streak"] < 1
                    or not hasattr(previous, "rehearsal_data")):
                raise ValueError("Detour training requires an assisted Stage 1G checkpoint with a passing round")
            start_detours = True
            state.update(level=2, stage="2A", streak=0, best=None, practice_best={},
                         next_practice=previous.num_timesteps + 8192, detour_curriculum=True)
            state.pop("best_practice_step", None)
        if cmd == "train" and a.get("escape_curriculum") and not state.get("escape_curriculum"):
            if (not assisted or state["level"] != 3 or state["stage"] is not None
                    or not state.get("detour_curriculum") or not hasattr(previous, "rehearsal_data")
                    or not hasattr(previous, "detour_data")):
                raise ValueError("Escape training requires an assisted Level 3 entry checkpoint with detour rehearsal")
            start_escapes = True
            state.update(stage="3A", streak=0, best=None, practice_best={},
                         next_practice=previous.num_timesteps + 8192, escape_curriculum=True)
            state.pop("best_practice_step", None)
    detour_curriculum = state.get("detour_curriculum", False)
    escape_curriculum = state.get("escape_curriculum", False)
    factories = [partial(make_env, mode, seed+i, state["level"], state.get("stage"),
                         state.get("reward_version", 2), state["velocity_limits"], escape_curriculum)
                 for i in range(n)]
    parallel = a.get("parallel_envs", False) and n > 1 and cmd != "evaluate"
    vec = SubprocVecEnv(factories, start_method="spawn") if parallel else DummyVecEnv(factories)
    if previous and state["mode"] == mode:
        model = previous
        if cmd == "train" and (model.n_steps != rollout or len(model.streams) != n):
            raise ValueError("Resume with the original workers and rollout")
        if cmd == "train":
            model.set_env(vec)
            for i, stream in enumerate(model.streams):
                vec.env_method("restore_stream", stream, indices=i)
            py, np_state, cpu, gpu = model.random_states
            random.setstate(py)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu.cpu())
            if gpu and device == "cuda":
                torch.cuda.set_rng_state_all([s.cpu() for s in gpu[:torch.cuda.device_count()]])
    else:
        hyperparameters = {k:params[k] for k in ("learning_rate", "n_epochs", "gamma",
                                                   "gae_lambda", "clip_range")}
        if assisted:
            hyperparameters.update(learning_rate=.0001, n_epochs=4, target_kl=.012)
        model = PPO("MultiInputPolicy" if mode=="full" else "MlpPolicy", vec,
                    policy_kwargs=policy_kwargs,
                    seed=seed, device=device, n_steps=rollout, batch_size=batch,
                    **hyperparameters)
        if previous:
            model.policy.load_state_dict(previous.policy.state_dict(), strict=False)
            model.num_timesteps = previous.num_timesteps
            state.update(mode=mode, best=None, streak=0)
    model.pilot = state
    demonstration = None
    if assisted and cmd == "train" and previous is None:
        start_demonstration = time.monotonic()
        demonstration = warm_start(model, mode, state["reward_version"], seed, limits)
        demonstration["seconds"] = time.monotonic() - start_demonstration
        event(folder, "demonstration", **demonstration)
        for stage in (None, "1B", "1A"):
            val = evaluate(model, mode, 1, 10, folder=folder, stage=stage)
            event(folder, "validation", step=0, **val)
        state["best"] = checkpoint_rank(state, val, True)
        state["practice_best"] = {"1A": state["best"]}
        state["best_practice_step"] = 0
        save(model, vec, folder, True, "best-1A.zip")
    if start_detours:
        start_demonstration = time.monotonic()
        demonstration = warm_start_detours(model, seed, limits)
        demonstration["seconds"] = time.monotonic() - start_demonstration
        event(folder, "detour_demonstration", step=model.num_timesteps, **demonstration)
        save(model, vec, folder, False)
    if start_escapes:
        start_demonstration = time.monotonic()
        demonstration = warm_start_escapes(model, seed, limits)
        demonstration["seconds"] = time.monotonic() - start_demonstration
        event(folder, "escape_demonstration", step=model.num_timesteps, **demonstration)
        save(model, vec, folder, False)
    cpu_start = time.process_time()
    start = time.monotonic()
    initial = model.num_timesteps
    benchmark = cmd=="benchmark"
    target = initial + a["steps"]
    metrics = Metrics(folder)
    updates = 0
    rollout_time = optimization_time = eval_time = 0.

    def count_optimizer_step(*_):
        nonlocal updates
        updates += 1

    if benchmark:
        model.learn(n*rollout)
        initial = model.num_timesteps
        target = initial + a["steps"]
        cpu_start = time.process_time()
        start = time.monotonic()
    def advance_with_retention(validation):
        nonlocal eval_time
        retained = True
        previous_levels = ()
        if detour_curriculum and state["level"] == 2:
            previous_levels = (1,)
        if escape_curriculum and state["level"] == 3:
            previous_levels = (1, 2)
        if validation["success"] >= .9 and not validation["contacts"]:
            for level in previous_levels:
                earlier = evaluate(model, mode, level, 10, folder=folder)
                eval_time += earlier["seconds"]
                event(folder, "validation", step=model.num_timesteps, **earlier)
                retained &= earlier["success"] >= .9 and earlier["contacts"] == 0
        advance(state, validation, retention=retained)

    optimizer_hook = model.policy.optimizer.register_step_post_hook(count_optimizer_step)
    full_validation = None
    while cmd != "evaluate" and model.num_timesteps < target:
        metrics.samples = []
        update_start = time.monotonic()
        model.learn(n*rollout, callback=metrics, reset_num_timesteps=False)
        rehearsal_loss = None
        detour_loss = escape_loss = None
        practicing_escape = escape_curriculum and state["level"] == 3
        practicing_detour = detour_curriculum and state["level"] == 2
        if assisted and hasattr(model, "rehearsal_data"):
            if state["level"] == 1 or practicing_detour or practicing_escape:
                rehearsal_loss = rehearse(model, seed)
            if practicing_detour or practicing_escape:
                detour_loss = rehearse(model, seed + 1, model.detour_data)
            if practicing_escape:
                escape_loss = rehearse(model, seed + 2, model.escape_data)
        update_end = time.monotonic()
        rollout_time += metrics.rollout_finished - update_start
        optimization_time += update_end - metrics.rollout_finished
        step = model.num_timesteps
        values = np.array(metrics.samples)
        stats = {}
        for field in ("std", "entropy_loss", "value_loss", "explained_variance", "approx_kl",
                      "clip_fraction", "learning_rate"):
            value = float(model.logger.name_to_value["train/"+field])
            stats[field] = value if math.isfinite(value) else None
        event(folder, "update", step=step, stage=state.get("stage"), ppo=stats, rehearsal_loss=rehearsal_loss, detour_loss=detour_loss, escape_loss=escape_loss, level=state["level"], guard=float(values[:,0].mean()),
              contacts=int(values[:,1].sum()), reverse_m=float(values[:,2].sum()),
              angular_speed=float(values[:,3].mean()), goal_error=float(values[:,4].mean()),
              saturation=values[:,5:].mean(axis=0).tolist(), loss=float(model.logger.name_to_value["train/loss"]))
        best = False
        stage_best = None
        due = step >= state["next_eval"]
        stage = state.get("stage")
        practice_due = stage and stage != "1G" and step >= state["next_practice"]
        finished = step >= target or time.monotonic() - start >= a["seconds"]
        practice_stage = bool(stage and stage != "1G")
        if not benchmark and (due or (finished and not detour_curriculum)):
            val = evaluate(model, mode, state["level"], 10 if due else 2, folder=folder)
            eval_time += val["seconds"]
            event(folder, "validation", step=step, **val)
            if due:
                full_validation = (step, state["level"], val)
                state["next_eval"] += params["eval_interval_steps"]
                if not assisted or not practice_stage:
                    rank = checkpoint_rank(state, val, assisted)
                    if state["best"] is None or rank > state["best"]:
                        state["best"], best = rank, True
                if not practice_stage:
                    advance_with_retention(val)
        if not benchmark and practice_stage and (practice_due or finished):
            val = evaluate(model, mode, state["level"], 10 if practice_due or assisted else 2,
                           stage=stage, folder=folder)
            eval_time += val["seconds"]
            event(folder, "validation", step=step, **val)
            if assisted:
                rank = checkpoint_rank(state, val, True)
                practice_best = state.setdefault("practice_best", {})
                if stage not in practice_best or rank > practice_best[stage]:
                    practice_best[stage] = rank
                    stage_best = f"best-{stage}.zip"
                if state["best"] is None or rank > state["best"]:
                    state["best"], best = rank, True
                    state["best_practice_step"] = step
            if practice_due:
                state["next_practice"] = step + 8192
                advance_with_retention(val)
        if not benchmark:
            if due or practice_due:
                vec.env_method("set_difficulty", state["level"], state.get("stage"))
            if not assisted or best or stage_best or due or practice_due or finished or step % 8192 == 0:
                save(model, vec, folder, best, stage_best)
        if time.monotonic() - start >= a["seconds"]:
            break
    optimizer_hook.remove()
    if cmd == "train" and not finished:
        # A validation round can push a job over its wall-time budget.
        save(model, vec, folder, False)
    elapsed = time.monotonic() - start
    cpu_seconds = time.process_time() - cpu_start
    vec.close()
    comparisons = []
    detour_target_met = escape_target_met = None
    if detour_curriculum and cmd in ("train", "evaluate"):
        for level in ((1, 2, 3) if escape_curriculum else (1, 2)):
            if full_validation and full_validation[:2] == (model.num_timesteps, level):
                policy_result = full_validation[2]
            else:
                policy_result = evaluate(model, mode, level, 10, folder=folder)
                eval_time += policy_result["seconds"]
                event(folder, "validation", step=model.num_timesteps, **policy_result)
            baseline_result = evaluate(model, mode, level, 10, "direct", folder=folder)
            eval_time += baseline_result["seconds"]
            event(folder, "validation", step=model.num_timesteps, **baseline_result)
            comparisons.append(compare_controllers(policy_result, baseline_result))
        empty_aisle, mixed_obstacles = comparisons[:2]
        detour_target_met = (empty_aisle["ppo_arrivals"] >= 9 and empty_aisle["ppo_contacts"] == 0
                             and mixed_obstacles["ppo_arrivals"] >= 9 and mixed_obstacles["ppo_contacts"] == 0
                             and mixed_obstacles["winner"] == "ppo")
        if escape_curriculum:
            dead_end = comparisons[2]
            escape_target_met = (detour_target_met and dead_end["ppo_arrivals"] >= 9
                                 and dead_end["ppo_contacts"] == 0)
    elif benchmark or cmd == "evaluate":
        for controller in ("ppo", "stop", "direct"):
            val = evaluate(model, mode, state["level"], 10 if cmd=="evaluate" else 2, controller, folder=folder)
            event(folder, "validation", step=model.num_timesteps, **val)
            eval_time += val["seconds"]
        if cmd == "evaluate" and state.get("stage") not in (None, "1G"):
            val = evaluate(model, mode, 1, 10, stage=state["stage"], folder=folder)
            event(folder, "validation", step=model.num_timesteps, **val)
            eval_time += val["seconds"]
    steps = model.num_timesteps - initial
    speed = steps / max(elapsed, 1e-9)
    return dict(arguments=a, curriculum=state.get("curriculum", "original"), stage=state.get("stage"),
                recipe=recipe, velocity_limits=state["velocity_limits"], detour_curriculum=detour_curriculum,
                escape_curriculum=escape_curriculum, escape_target_met=escape_target_met,
                baseline_comparisons=comparisons, detour_target_met=detour_target_met, best_practice_step=state.get("best_practice_step"), demonstration=demonstration,
                rollout_seconds=rollout_time, optimization_seconds=optimization_time,
                streak=state["streak"], reward_version=state.get("reward_version", 1), start_step=initial, step=model.num_timesteps, level=state["level"],
                cpu_core_percent=100*cpu_seconds/elapsed if steps else None,
                parallel_envs=parallel,
                peak_worker_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024 if parallel else None,
                transitions=steps, optimizer_steps=updates, seconds=elapsed, steps_per_second=speed,
                hours_per_million=1e6/speed/3600 if speed else None, validation_seconds=eval_time,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                budget_reached=model.num_timesteps >= target)


def execute(args, folder, checkpoint=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if checkpoint and digest(Path(checkpoint)) != args["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    scratch = args.get("recipe") == "scratch"
    if scratch:
        from uc2_learning.rl.scratch import run as run_scratch
        summary = run_scratch(args, folder, checkpoint)
    else:
        summary = run(args, folder, checkpoint)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (folder/"progress.jsonl").read_text().splitlines()]
    updates = [row for row in rows if row["event"] == "update"]
    episodes = [row for row in rows if row["event"] == "episode"]
    summary["training_outcomes"] = {
        key: dict(Counter(r["reason"] for r in episodes if r["difficulty"] == key))
        for key in sorted({r["difficulty"] for r in episodes})}
    summary["validation"] = [
        {k:r[k] for k in ("step", "suite", "controller", "outcomes", "success", "contacts",
                         "entered", "mean_arrival_s", "mean_speed_mps", "mean_reverse_m",
                         "by_family", "guard_interventions", "median_closest_m") if k in r}
        for r in rows if r["event"] == "validation"]
    if (folder/"trajectories.jsonl.gz").exists():
        if scratch:
            from uc2_learning.rl.scratch_plots import render_paths
            render_paths(folder)
        else:
            render(folder)
    if updates:
        fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharex=False, layout="constrained")
        steps = [r["step"] for r in updates]
        for ax, field in zip(axes.flat, ("goal_error", "guard", "contacts", "std", "entropy_loss",
                                        "value_loss", "explained_variance", "approx_kl", "clip_fraction",
                                        "learning_rate")):
            ax.plot(steps, [r[field] if field in r else r["ppo"][field] for r in updates], marker=".")
            ax.set_title(field.replace("_", " ").capitalize())
        ax = axes[-1, 1]
        for i, name in enumerate(("Drive", "Turn")):
            ax.plot(steps, [r["saturation"][i] for r in updates], marker=".", label=name)
        ax.set_title("Action saturation")
        ax.legend()
        ax = axes[-1, 2]
        for label, counts in summary["training_outcomes"].items():
            ax.bar(label, counts.get("goal_reached", 0)/sum(counts.values()))
        ax.set_title("Training arrival fraction by difficulty")
        ax.tick_params(axis="x", labelrotation=40)
        for ax in axes[-1, :2]:
            ax.set_xlabel("Transitions")
        fig.savefig(folder/"metrics.png")
        plt.close(fig)
    summary["artifacts"] = {f.name:digest(f) for f in folder.iterdir()
                            if (f.name in ("progress.jsonl", "latest.zip", "best.zip", "metrics.png",
                                           "validation.pdf", "trajectories.jsonl.gz")
                                or f.name in {f"best-{s}.zip" for s in (*STAGES, "2A", "3A")})}
    (folder/"report.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    import sys
    execute(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3] or None)
