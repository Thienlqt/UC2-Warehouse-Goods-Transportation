"""End-to-end PPO fine-tuning with zero-init lidar tracks and static retention penalty."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import copy
import json
import math
from multiprocessing import get_context
from pathlib import Path
import random
import tempfile
import time
import zipfile

import gymnasium as gym
import numpy as np

from uc2_learning.rl import attack, cart_rl, paired
from uc2_learning.rl.mixed import MixedWarehouse

PARENT = cart_rl.PARENT
PARENT_SHA256 = "92d8c8bb8f6a07b950bfcc220e9ada8305544d9e08c53f906c1d08bb06d18c11"
DEFAULT_BASELINE = paired.RUNS_ROOT / "adversarial/non-yield/select-taught"
SEEDS = (11, 22, 33)
LOOPS = 3
SEARCH_BUDGET = 144
NEUTRAL_POOL_SIZE = 480
MINED_FRACTION = 0.4
ROLLOUT_STEPS = 8192
STEPS_PER_LOOP = 48 * ROLLOUT_STEPS
STATIC_BANK_SIZE = 4096
NARROW_BANK_SIZE = 1024
DRIFT_BATCH_SIZE = 256
DRIFT_NARROW_FRAC = 0.25
DRIFT_COEF = 2.0
MAX_STATIC_PER_CHUNK = 128
MAX_NARROW_PER_CHUNK = 64

PPO_HYPERPARAMS = dict(
    learning_rate=2e-5,
    clip_range=0.12,
    gamma=0.997,
    gae_lambda=0.97,
    target_kl=0.012,
    batch_size=256,
    n_epochs=5,
    ent_coef=0.0005,
    use_sde=False,
    # The hook clips actor and critic apart. One joint clip lets the critic's far larger
    # gradient shrink the actor's PPO signal to nothing next to the drift penalty.
    max_grad_norm=1e9,
)
MAX_GRAD_NORM = .5
BUFFER_FIELDS = (
    "observations", "actions", "rewards", "episode_starts",
    "values", "log_probs", "advantages", "returns",
)
STRICT_DIAGNOSTICS = (
    "entropy_loss", "policy_gradient_loss", "value_loss",
    "approx_kl", "clip_fraction", "std", "loss",
)


def raw_actor_means(policy, obs_tensor):
    features = policy.pi_features_extractor(obs_tensor)
    latent = policy.mlp_extractor.forward_actor(features)
    return policy.action_net(latent)


def _state_dict_to_numpy(state_dict):
    return {k: v.detach().cpu().numpy().copy() for k, v in state_dict.items()}


def _numpy_to_state_dict(np_dict):
    import torch

    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in np_dict.items()}


class _DummyEnv(gym.Env):
    def __init__(self, obs_space, action_space):
        super().__init__()
        self.observation_space = obs_space
        self.action_space = action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype), 0.0, False, False, {}


def _make_dummy_vec(obs_space, action_space, n_envs):
    from stable_baselines3.common.vec_env import DummyVecEnv

    return DummyVecEnv([lambda: _DummyEnv(obs_space, action_space) for _ in range(n_envs)])


def build_student_model(parent, seed, loop_index, parent_sha, n_steps, n_envs, hyperparams=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from uc2_learning.rl.track_encoder import OBSERVATION_VERSION, TRACK_END, TRACK_START, TrackEncoder

    if parent.pilot.get("mode") != "vector" or hasattr(parent.observation_space, "spaces"):
        raise ValueError("neural_ppo requires a vector-mode parent checkpoint")
    hp = dict(PPO_HYPERPARAMS, **(hyperparams or {}))
    policy_kwargs = dict(parent.policy_kwargs, features_extractor_class=TrackEncoder)
    dummy_vec = _make_dummy_vec(parent.observation_space, parent.action_space, n_envs)
    student = PPO(
        "MlpPolicy",
        dummy_vec,
        device="cpu",
        seed=int(seed),
        n_steps=int(n_steps),
        policy_kwargs=policy_kwargs,
        **hp,
    )
    parent_sd = {k: v.detach().clone() for k, v in parent.policy.state_dict().items()}
    incompatible = student.policy.load_state_dict(parent_sd, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected keys from parent checkpoint: {incompatible.unexpected_keys}")
    expected_missing = {"pi_features_extractor.tracks.weight", "vf_features_extractor.tracks.weight"}
    allowed_missing = expected_missing | {"features_extractor.tracks.weight"}
    missing_set = set(incompatible.missing_keys)
    if not expected_missing <= missing_set or not missing_set <= allowed_missing:
        raise ValueError(f"Unexpected missing keys when loading parent weights: {incompatible.missing_keys}")
    # SB3 orthogonal init overwrites TrackEncoder's __init__ zeroing.
    with torch.no_grad():
        student.policy.pi_features_extractor.tracks.weight.zero_()
        student.policy.vf_features_extractor.tracks.weight.zero_()

    for name, param in student.policy.named_parameters():
        param.requires_grad_(True)

    probe_obs = np.asarray(parent.probe_obs, dtype=np.float32).copy()
    probe_nz = probe_obs.copy()
    probe_nz[:, TRACK_START:TRACK_END] = np.linspace(-0.5, 0.7, TRACK_END - TRACK_START, dtype=np.float32)

    parent.policy.eval()
    student.policy.eval()
    with torch.no_grad():
        for arr in (probe_obs, probe_nz):
            obs_t = torch.as_tensor(arr[None])
            torch.testing.assert_close(
                raw_actor_means(student.policy, obs_t),
                raw_actor_means(parent.policy, obs_t),
                atol=1e-6, rtol=1e-5,
            )
            torch.testing.assert_close(
                student.policy.predict_values(obs_t),
                parent.policy.predict_values(obs_t),
                atol=1e-6, rtol=1e-5,
            )
            np.testing.assert_allclose(
                student.predict(arr, deterministic=True)[0],
                parent.predict(arr, deterministic=True)[0],
                atol=1e-6, rtol=1e-5,
            )
        torch.testing.assert_close(student.policy.log_std, parent.policy.log_std, atol=1e-7, rtol=0.0)

    base_steps = int(parent.num_timesteps)
    student.num_timesteps = base_steps
    student.pilot = dict(
        copy.deepcopy(parent.pilot),
        observation_version=OBSERVATION_VERSION,
        protocol=paired.PROTOCOL,
        seed=int(seed),
        loop=int(loop_index),
        parent_sha256=str(parent_sha),
        base_num_timesteps=base_steps,
        additional_steps=0,
    )
    student.probe_obs = probe_nz
    student.probe_action = student.predict(student.probe_obs, deterministic=True)[0].astype(np.float32)
    student.set_logger(configure(format_strings=[]))
    verify_finite(student)
    return student


def verify_finite(model, extra_scalars=None):
    import torch

    for name, param in model.policy.named_parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError(f"Non-finite parameter: {name}")
    if extra_scalars:
        for key, value in extra_scalars.items():
            if value is not None and not math.isfinite(float(value)):
                raise FloatingPointError(f"Non-finite metric {key}={value!r}")


def _actor_named_params(policy):
    # SB3 registers the actor's encoder first as features_extractor, and named_parameters drops the pi_ alias.
    prefixes = ("features_extractor.", "mlp_extractor.policy_net.", "action_net.", "log_std")
    return [(n, p) for n, p in policy.named_parameters() if n.startswith(prefixes)]


def _snapshot_actor(policy):
    return {n: p.detach().clone() for n, p in _actor_named_params(policy)}


def _actor_delta_norms(policy, init_snapshot):
    import torch

    sq = 0.0
    for n, p in _actor_named_params(policy):
        diff = p.detach() - init_snapshot[n]
        sq += float(diff.square().sum().item())
    tracks_pi = float(torch.linalg.vector_norm(policy.pi_features_extractor.tracks.weight.detach()).item())
    tracks_vf = float(torch.linalg.vector_norm(policy.vf_features_extractor.tracks.weight.detach()).item())
    return math.sqrt(sq), tracks_pi, tracks_vf


class StaticRetentionBank:
    def __init__(self, max_static=STATIC_BANK_SIZE, max_narrow=NARROW_BANK_SIZE):
        self.max_static = int(max_static)
        self.max_narrow = int(max_narrow)
        self._static_obs = None
        self._static_tgt = None
        self._narrow_obs = None
        self._narrow_tgt = None

    @staticmethod
    def _append(old_obs, old_tgt, new_obs, new_tgt, cap):
        obs = new_obs if old_obs is None else np.concatenate((old_obs, new_obs), axis=0)
        tgt = new_tgt if old_tgt is None else np.concatenate((old_tgt, new_tgt), axis=0)
        if len(obs) > cap:
            obs = obs[-cap:]
            tgt = tgt[-cap:]
        return obs, tgt

    def add(self, obs_batch, is_narrow_batch, parent_policy):
        import torch

        if obs_batch is None or len(obs_batch) == 0:
            return
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        narrow_mask = np.asarray(is_narrow_batch, dtype=bool)
        if len(narrow_mask) != len(obs_arr):
            raise ValueError("static_obs and is_narrow_batch length mismatch")
        if not np.all(np.isfinite(obs_arr)):
            raise FloatingPointError("Non-finite static observation added to retention bank")
        parent_policy.eval()
        with torch.no_grad():
            tgt_arr = raw_actor_means(parent_policy, torch.as_tensor(obs_arr)).cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(tgt_arr)):
            raise FloatingPointError("Non-finite parent target in retention bank")
        self._static_obs, self._static_tgt = self._append(
            self._static_obs, self._static_tgt, obs_arr, tgt_arr, self.max_static
        )
        if np.any(narrow_mask):
            self._narrow_obs, self._narrow_tgt = self._append(
                self._narrow_obs, self._narrow_tgt,
                obs_arr[narrow_mask], tgt_arr[narrow_mask], self.max_narrow,
            )

    @property
    def sizes(self):
        return (
            0 if self._static_obs is None else len(self._static_obs),
            0 if self._narrow_obs is None else len(self._narrow_obs),
        )

    def sample(self, batch_size, rng, narrow_frac=DRIFT_NARROW_FRAC):
        import torch

        n_static, n_narrow = self.sizes
        if n_static == 0:
            return None, None
        n_pick_narrow = 0
        if n_narrow > 0 and narrow_frac > 0.0:
            n_pick_narrow = min(batch_size, max(1, int(round(batch_size * narrow_frac))))
        n_pick_static = batch_size - n_pick_narrow
        obs_parts, tgt_parts = [], []
        if n_pick_narrow > 0:
            idx = rng.integers(0, n_narrow, size=n_pick_narrow)
            obs_parts.append(self._narrow_obs[idx])
            tgt_parts.append(self._narrow_tgt[idx])
        if n_pick_static > 0:
            idx = rng.integers(0, n_static, size=n_pick_static)
            obs_parts.append(self._static_obs[idx])
            tgt_parts.append(self._static_tgt[idx])
        obs_np = np.concatenate(obs_parts, axis=0)
        tgt_np = np.concatenate(tgt_parts, axis=0)
        return torch.as_tensor(obs_np, dtype=torch.float32), torch.as_tensor(tgt_np, dtype=torch.float32)

    def measure_drift(self, policy, max_samples=512):
        import torch

        def _mse(obs_arr, tgt_arr):
            if obs_arr is None or len(obs_arr) == 0:
                return None
            if len(obs_arr) > max_samples:
                idx = np.linspace(0, len(obs_arr) - 1, max_samples, dtype=np.int64)
                obs_arr, tgt_arr = obs_arr[idx], tgt_arr[idx]
            with torch.no_grad():
                pred = raw_actor_means(policy, torch.as_tensor(obs_arr, dtype=torch.float32))
                tgt = torch.as_tensor(tgt_arr, dtype=torch.float32)
                val = float(((pred - tgt) ** 2).mean().item())
            if not math.isfinite(val):
                raise FloatingPointError(f"Non-finite measured drift: {val}")
            return val

        return _mse(self._static_obs, self._static_tgt), _mse(self._narrow_obs, self._narrow_tgt)


def make_drift_pre_hook(model, bank, rng, drift_coef, batch_size, narrow_frac, recorded_losses):
    import torch

    actor = [p for _, p in _actor_named_params(model.policy)]
    critic = [p for p in model.policy.parameters() if not any(p is a for a in actor)]

    def _hook(optimizer, args, kwargs):
        obs_t, tgt_t = bank.sample(batch_size, rng, narrow_frac=narrow_frac)
        if obs_t is not None:
            pred = raw_actor_means(model.policy, obs_t)
            drift_loss = ((pred - tgt_t) ** 2).mean()
            if not torch.isfinite(drift_loss):
                raise FloatingPointError(f"Non-finite drift loss: {drift_loss.item()}")
            (drift_coef * drift_loss).backward()
            recorded_losses.append(float(drift_loss.item()))
        torch.nn.utils.clip_grad_norm_(actor, MAX_GRAD_NORM)
        torch.nn.utils.clip_grad_norm_(critic, MAX_GRAD_NORM)

    return _hook


class SamplingMixedEnv(gym.Env):
    def __init__(self, mode, seed, reward_version, mined_specs, neutral_specs, mined_fraction):
        super().__init__()
        from uc2_learning.rl.track_encoder import TrackObsWrapper

        if not neutral_specs:
            raise ValueError("neutral_specs must be non-empty")
        if not (0.0 <= mined_fraction <= 1.0):
            raise ValueError("mined_fraction must be in [0, 1]")
        self.base_env = MixedWarehouse(mode, int(seed), reward_version=reward_version)
        self.env = TrackObsWrapper(self.base_env)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._rng = np.random.default_rng(int(seed))
        self._mined_specs = list(mined_specs)
        self._neutral_specs = list(neutral_specs)
        self._mined_fraction = float(mined_fraction)
        self._current_source = "neutral"
        self._current_family = ""
        self._current_is_static = False
        self._current_is_narrow = False
        self._episode_return = 0.0
        self._resets = {"mined": 0, "neutral": 0}

    def drain_resets(self):
        out = dict(self._resets)
        self._resets["mined"] = 0
        self._resets["neutral"] = 0
        return out

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        use_mined = bool(self._mined_specs) and self._rng.random() < self._mined_fraction
        if use_mined:
            spec = self._mined_specs[int(self._rng.integers(len(self._mined_specs)))]
            source = "mined"
        else:
            spec = self._neutral_specs[int(self._rng.integers(len(self._neutral_specs)))]
            source = "neutral"
        obs, info = self.env.reset(options={"case": attack.build(spec, "train")})
        self._current_source = source
        self._current_family = spec["family"]
        self._current_is_static = spec["family"] in paired.STATIC_FAMILIES
        self._current_is_narrow = attack.label(spec["family"], self.base_env.layout) == "bay_narrow"
        self._episode_return = 0.0
        self._resets[source] += 1
        return obs, dict(
            info,
            source=self._current_source,
            family=self._current_family,
            is_static=self._current_is_static,
            is_narrow=self._current_is_narrow,
        )

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._episode_return += float(reward)
        extra = dict(
            source=self._current_source,
            family=self._current_family,
            is_static=self._current_is_static,
            is_narrow=self._current_is_narrow,
        )
        if terminated or truncated:
            extra["episode_return"] = float(self._episode_return)
        return obs, reward, terminated, truncated, dict(info, **extra)

    def close(self):
        self.env.close()


def init_local_collector(sampling_env, state_dict, steps_per_worker, policy_kwargs, worker_seed, hyperparams=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(1)
    random.seed(int(worker_seed))
    np.random.seed(int(worker_seed) % (2**32))
    torch.manual_seed(int(worker_seed))
    hp = dict(PPO_HYPERPARAMS, **(hyperparams or {}))
    hp["batch_size"] = min(int(hp["batch_size"]), int(steps_per_worker))
    vec = DummyVecEnv([lambda: sampling_env])
    local = PPO(
        "MlpPolicy",
        vec,
        device="cpu",
        seed=int(worker_seed),
        n_steps=int(steps_per_worker),
        policy_kwargs=policy_kwargs,
        **hp,
    )
    sd = _numpy_to_state_dict(state_dict) if isinstance(next(iter(state_dict.values())), np.ndarray) else state_dict
    local.policy.load_state_dict(sd)
    local._last_obs = vec.reset()
    local._last_episode_starts = np.ones((1,), dtype=bool)
    local.ep_info_buffer = deque(maxlen=100)
    local.ep_success_buffer = deque(maxlen=100)
    return local


def collect_chunk(local_ppo, steps_per_worker, rng=None):
    from stable_baselines3.common.callbacks import BaseCallback

    static_obs, static_narrow, narrow_obs, episodes = [], [], [], []

    class _ChunkCallback(BaseCallback):
        def _on_step(self):
            info = self.locals["infos"][0]
            if info.get("is_static"):
                obs_before = local_ppo._last_obs[0].copy()
                if info.get("is_narrow"):
                    narrow_obs.append(obs_before)
                else:
                    static_obs.append(obs_before)
                    static_narrow.append(False)
            if self.locals["dones"][0]:
                reason = info["terminal_reason"]
                episodes.append(
                    dict(
                        reason=reason,
                        failed=reason != "goal_reached",
                        source=info["source"],
                        family=info["family"],
                        is_narrow=bool(info["is_narrow"]),
                        episode_return=float(info["episode_return"]),
                    )
                )
            return True

    cb = _ChunkCallback()
    cb.init_callback(local_ppo)
    local_ppo.collect_rollouts(local_ppo.env, cb, local_ppo.rollout_buffer, int(steps_per_worker))
    sampling_env = local_ppo.env.envs[0]
    resets = sampling_env.drain_resets()

    if len(static_obs) > MAX_STATIC_PER_CHUNK:
        pick = np.linspace(0, len(static_obs) - 1, MAX_STATIC_PER_CHUNK, dtype=np.int64)
        static_obs = [static_obs[int(i)] for i in pick]
        static_narrow = [static_narrow[int(i)] for i in pick]
    if len(narrow_obs) > MAX_NARROW_PER_CHUNK:
        pick = np.linspace(0, len(narrow_obs) - 1, MAX_NARROW_PER_CHUNK, dtype=np.int64)
        narrow_obs = [narrow_obs[int(i)] for i in pick]
    all_static = static_obs + narrow_obs
    all_narrow = static_narrow + [True] * len(narrow_obs)

    buf = local_ppo.rollout_buffer
    obs_shape = buf.observations.shape[1:]
    chunk = {field: getattr(buf, field).copy() for field in BUFFER_FIELDS}
    chunk["static_obs"] = (
        np.asarray(all_static, dtype=np.float32)
        if all_static else np.zeros((0,) + obs_shape[1:], dtype=np.float32)
    )
    chunk["static_is_narrow"] = np.asarray(all_narrow, dtype=bool)
    chunk["episodes"] = episodes
    chunk["resets"] = resets
    return chunk


_WORKER = {}


def _worker_init(seed_w, mode, reward_version, mined_specs, neutral_specs,
                 mined_fraction, steps_per_worker, policy_kwargs, init_state_np, hyperparams):
    env = SamplingMixedEnv(mode, seed_w, reward_version, mined_specs, neutral_specs, mined_fraction)
    local = init_local_collector(env, init_state_np, steps_per_worker, policy_kwargs, seed_w, hyperparams)
    _WORKER["local"] = local
    _WORKER["env"] = env
    _WORKER["steps"] = int(steps_per_worker)


def _worker_collect(state_np):
    local = _WORKER["local"]
    local.policy.load_state_dict(_numpy_to_state_dict(state_np))
    return collect_chunk(local, _WORKER["steps"])


def load_chunks_into_buffer(model, chunks):
    buf = model.rollout_buffer
    buf.reset()
    for field in BUFFER_FIELDS:
        arr = np.concatenate([chunk[field] for chunk in chunks], axis=1)
        if arr.shape[0] != buf.buffer_size or arr.shape[1] != buf.n_envs:
            raise ValueError(
                f"Buffer field {field} shape {arr.shape} does not match "
                f"expected ({buf.buffer_size}, {buf.n_envs}, ...)"
            )
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"Non-finite rollout buffer field: {field}")
        setattr(buf, field, arr)
    buf.pos = buf.buffer_size
    buf.full = True
    buf.generator_ready = False
    added = buf.buffer_size * buf.n_envs
    model.num_timesteps += added
    model.pilot["additional_steps"] = int(model.pilot.get("additional_steps", 0)) + added
    return added


def train_step(model):
    model._current_progress_remaining = 1.0
    model.train()
    values = model.logger.name_to_value
    stats = {}
    for field in STRICT_DIAGNOSTICS:
        val = float(values[f"train/{field}"])
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite PPO diagnostic train/{field}={val!r}")
        stats[field] = val
    ev = float(values["train/explained_variance"])
    stats["explained_variance"] = ev if math.isfinite(ev) else None
    stats["learning_rate"] = float(model.lr_schedule(model._current_progress_remaining))
    stats["n_updates"] = int(values["train/n_updates"])
    verify_finite(model, {k: v for k, v in stats.items() if k != "explained_variance"})
    return stats


def save_checkpoint(model, path, *, loop_index):
    path = Path(path)
    model.pilot["loop"] = int(loop_index)
    model.probe_action = model.predict(model.probe_obs, deterministic=True)[0].astype(np.float32)
    verify_finite(model)
    if not np.all(np.isfinite(model.probe_action)):
        raise FloatingPointError("Non-finite probe action before save")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        model.save(tmp_path)
        with zipfile.ZipFile(tmp_path) as zf:
            if zf.testzip() or not {"policy.pth", "policy.optimizer.pth", "data"} <= set(zf.namelist()):
                raise IOError(f"Invalid PPO checkpoint archive: {path}")
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return paired._sha256_file(path)


def _write_rows(path, rows):
    with Path(path).open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def _search_index(index, ckpt_path, rng, workers, folder, emit):
    ckpt_path = Path(ckpt_path).resolve()
    ckpt_sha = paired._sha256_file(ckpt_path)
    specs, counts = cart_rl.draw(rng, SEARCH_BUDGET, True)
    with attack._pool(ckpt_path, workers) as pool:
        rows = attack._run(pool, [(spec, 0) for spec in specs], "train")
    _write_rows(folder / f"search-{index}.jsonl", rows)
    failures = cart_rl.replay(rows)
    emit(
        "search",
        index=int(index),
        checkpoint=str(ckpt_path),
        checkpoint_sha256=ckpt_sha,
        episodes=len(rows),
        failed=len(failures),
        draws=counts,
    )
    return failures


def _select_summary(metrics):
    fam_out = {}
    for name, item in metrics["families"].items():
        fam_out[name] = dict(
            n=item["n"],
            baseline_failures=item["baseline"]["failures"],
            candidate_failures=item["candidate"]["failures"],
            fixed=item["fixed"],
            newly_failed=item["newly_failed"],
            net_gain=item["net_gain"],
            p_value=item["p_value"],
        )
    grp_out = {}
    for name in ("static", "carts", "cart_plain", "cart_attack"):
        item = metrics["groups"][name]
        grp_out[name] = dict(
            n=item["n"],
            baseline_failures=item["baseline"]["failures"],
            candidate_failures=item["candidate"]["failures"],
            fixed=item["fixed"],
            newly_failed=item["newly_failed"],
            net_gain=item["net_gain"],
            p_value=item["p_value"],
        )
    return grp_out, fam_out


def run_neural_ppo(seed, out, workers=8, baseline=DEFAULT_BASELINE):
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed!r}")
    if workers < 1 or ROLLOUT_STEPS % workers != 0:
        raise ValueError(f"workers must be >= 1 and divide {ROLLOUT_STEPS}, got {workers!r}")
    if STEPS_PER_LOOP % ROLLOUT_STEPS != 0:
        raise ValueError(f"STEPS_PER_LOOP ({STEPS_PER_LOOP}) must be divisible by ROLLOUT_STEPS ({ROLLOUT_STEPS})")

    parent_path = Path(PARENT).resolve()
    if not parent_path.is_file():
        raise FileNotFoundError(f"Parent checkpoint not found: {parent_path}")
    parent_sha = paired._sha256_file(parent_path)
    if parent_sha != PARENT_SHA256:
        raise ValueError(f"Parent SHA mismatch: {parent_sha} != pinned {PARENT_SHA256}")

    folder = paired._validate_out_dir(out)
    reference = paired._load_validated_rows(baseline)
    if (
        reference["suite"] != "select"
        or reference["split"] != "validation"
        or reference["checkpoint_sha256"] != PARENT_SHA256
        or reference["manifest_fingerprint"] != paired.FROZEN_FINGERPRINTS["select"]
    ):
        raise ValueError("Baseline must be the pinned non-yield/select-taught selection suite")

    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)

    def emit(event_name, **data):
        line = json.dumps(dict(seed=int(seed), event=event_name, **data), allow_nan=False)
        print(line, flush=True)
        with (folder / "progress.jsonl").open("a") as stream:
            print(line, file=stream)

    rng = np.random.default_rng(int(seed))
    random.seed(int(seed))
    torch.manual_seed(int(seed))

    steps_per_worker = ROLLOUT_STEPS // workers
    n_batches = STEPS_PER_LOOP // ROLLOUT_STEPS

    parent = PPO.load(parent_path, device="cpu")
    parent.policy.eval()
    for param in parent.policy.parameters():
        param.requires_grad_(False)

    student = build_student_model(
        parent,
        seed=seed,
        loop_index=0,
        parent_sha=parent_sha,
        n_steps=steps_per_worker,
        n_envs=workers,
        hyperparams=PPO_HYPERPARAMS,
    )
    init_actor = _snapshot_actor(student.policy)
    bank = StaticRetentionBank()

    init_path = folder / "init.zip"
    init_sha = save_checkpoint(student, init_path, loop_index=0)
    emit(
        "start",
        protocol=paired.PROTOCOL,
        observation_version=student.pilot["observation_version"],
        parent=str(parent_path),
        parent_sha256=parent_sha,
        init_checkpoint_sha256=init_sha,
        base_num_timesteps=student.num_timesteps,
        workers=workers,
        rollout_steps=ROLLOUT_STEPS,
        steps_per_loop=STEPS_PER_LOOP,
        hyperparams=PPO_HYPERPARAMS,
        drift_coef=DRIFT_COEF,
        drift_batch_size=DRIFT_BATCH_SIZE,
        drift_narrow_frac=DRIFT_NARROW_FRAC,
    )

    failures = _search_index(0, init_path, rng, workers, folder, emit)
    current_ckpt = init_path
    loop_results = []

    for loop in range(1, LOOPS + 1):
        if not failures:
            raise RuntimeError(f"No current cart failures to mine before loop {loop}")
        neutral_specs, neutral_counts = cart_rl.draw(rng, NEUTRAL_POOL_SIZE, False)
        mined_specs = list(failures)
        loop_episodes = []
        loop_resets = Counter()
        loop_drift_losses = []
        last_ppo = None
        loop_started = time.monotonic()

        worker_seeds = [int(rng.integers(2**31)) for _ in range(workers)]
        init_state_np = _state_dict_to_numpy(student.policy.state_dict())
        policy_kwargs = dict(student.policy_kwargs)
        mode = student.pilot["mode"]
        reward_version = student.pilot["reward_version"]

        ctx = get_context("spawn")
        with ExitStack() as stack:
            executors = [stack.enter_context(ProcessPoolExecutor(1, mp_context=ctx)) for _ in range(workers)]
            init_futs = [
                ex.submit(
                    _worker_init,
                    w_seed,
                    mode,
                    reward_version,
                    mined_specs,
                    neutral_specs,
                    MINED_FRACTION,
                    steps_per_worker,
                    policy_kwargs,
                    init_state_np,
                    PPO_HYPERPARAMS,
                )
                for ex, w_seed in zip(executors, worker_seeds)
            ]
            for fut in init_futs:
                fut.result()
            for batch_idx in range(n_batches):
                state_np = _state_dict_to_numpy(student.policy.state_dict())
                futs = [ex.submit(_worker_collect, state_np) for ex in executors]
                chunks = [fut.result() for fut in futs]
                for ch in chunks:
                    bank.add(ch["static_obs"], ch["static_is_narrow"], parent.policy)
                    loop_episodes.extend(ch["episodes"])
                    loop_resets.update(ch["resets"])
                load_chunks_into_buffer(student, chunks)

                drift_losses = []
                hook = student.policy.optimizer.register_step_pre_hook(
                    make_drift_pre_hook(
                        student, bank, rng, DRIFT_COEF,
                        DRIFT_BATCH_SIZE, DRIFT_NARROW_FRAC, drift_losses,
                    )
                )
                try:
                    ppo_stats = train_step(student)
                finally:
                    hook.remove()
                last_ppo = ppo_stats
                loop_drift_losses.extend(drift_losses)
                static_drift, narrow_drift = bank.measure_drift(student.policy)
                actor_delta, tracks_pi, tracks_vf = _actor_delta_norms(student.policy, init_actor)
                mean_drift = float(np.mean(drift_losses)) if drift_losses else None
                batch_eps = [ep for ch in chunks for ep in ch["episodes"]]
                batch_reasons = dict(Counter(ep["reason"] for ep in batch_eps))
                batch_return = float(np.mean([ep["episode_return"] for ep in batch_eps])) if batch_eps else None
                verify_finite(
                    student,
                    dict(
                        mean_drift=mean_drift,
                        static_drift=static_drift,
                        narrow_drift=narrow_drift,
                        actor_delta=actor_delta,
                        tracks_pi=tracks_pi,
                        tracks_vf=tracks_vf,
                        batch_return=batch_return,
                    ),
                )
                emit(
                    "update",
                    loop=loop,
                    batch=batch_idx + 1,
                    steps=int(student.num_timesteps),
                    additional_steps=int(student.pilot["additional_steps"]),
                    ppo=ppo_stats,
                    drift_loss=mean_drift,
                    measured_static_drift=static_drift,
                    measured_narrow_drift=narrow_drift,
                    actor_delta_l2=actor_delta,
                    tracks_pi_norm=tracks_pi,
                    tracks_vf_norm=tracks_vf,
                    bank_sizes=dict(static=bank.sizes[0], narrow=bank.sizes[1]),
                    resets=dict(loop_resets),
                    episode_reasons=batch_reasons,
                    mean_return=batch_return,
                )

        loop_ckpt = folder / f"loop-{loop}.zip"
        loop_sha = save_checkpoint(student, loop_ckpt, loop_index=loop)
        current_ckpt = loop_ckpt

        select_dir = folder / f"select-{loop}"
        paired.run_suite("select", loop_ckpt, select_dir, workers)
        metrics = paired.compare_dirs(baseline, select_dir)
        groups_out, families_out = _select_summary(metrics)
        emit(
            "select",
            loop=loop,
            checkpoint=str(loop_ckpt),
            checkpoint_sha256=loop_sha,
            steps=int(student.num_timesteps),
            additional_steps=int(student.pilot["additional_steps"]),
            groups=groups_out,
            families=families_out,
            narrow=families_out["bay_narrow"],
        )

        static_drift, narrow_drift = bank.measure_drift(student.policy)
        actor_delta, tracks_pi, tracks_vf = _actor_delta_norms(student.policy, init_actor)
        ep_reasons = dict(Counter(ep["reason"] for ep in loop_episodes))
        ep_sources = dict(Counter(ep["source"] for ep in loop_episodes))
        mean_return = (
            float(np.mean([ep["episode_return"] for ep in loop_episodes])) if loop_episodes else None
        )
        loop_summary = dict(
            loop=loop,
            checkpoint=str(loop_ckpt),
            checkpoint_sha256=loop_sha,
            steps=int(student.num_timesteps),
            additional_steps=int(student.pilot["additional_steps"]),
            mined_pool=len(mined_specs),
            neutral_draws=neutral_counts,
            resets=dict(loop_resets),
            episodes=len(loop_episodes),
            episode_reasons=ep_reasons,
            episode_sources=ep_sources,
            mean_return=mean_return,
            ppo=last_ppo,
            drift_loss=float(np.mean(loop_drift_losses)) if loop_drift_losses else None,
            measured_static_drift=static_drift,
            measured_narrow_drift=narrow_drift,
            actor_delta_l2=actor_delta,
            tracks_pi_norm=tracks_pi,
            tracks_vf_norm=tracks_vf,
            seconds=round(time.monotonic() - loop_started, 3),
        )
        emit("loop_done", **loop_summary)
        loop_results.append(loop_summary)

        failures = _search_index(loop, current_ckpt, rng, workers, folder, emit)

    if paired._sha256_file(parent_path) != PARENT_SHA256:
        raise ValueError("Parent checkpoint was modified during run")
    done_summary = dict(
        loops_completed=len(loop_results),
        final_checkpoint=str(current_ckpt),
        final_steps=int(student.num_timesteps),
        additional_steps=int(student.pilot["additional_steps"]),
        parent_sha256=parent_sha,
    )
    emit("done", **done_summary)
    return dict(seed=int(seed), **done_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args()
    run_neural_ppo(args.seed, args.out, workers=args.workers, baseline=args.baseline)


if __name__ == "__main__":
    main()
