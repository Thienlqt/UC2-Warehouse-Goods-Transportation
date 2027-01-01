"""Distill a 0.5 m route follower on static aisle scenes into a vector V13 PPO actor."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import tempfile
import time

import numpy as np

from uc2_learning.env.global_plan import plan_lookahead_pose
from uc2_learning.env.observations import wrap_angle
from uc2_learning.rl.attack import label
from uc2_learning.rl.mixed import PREDICTIVE_FAMILIES, MixedWarehouse

RUNS_ROOT = Path(__file__).resolve().parents[2] / "runs"
LOOKAHEAD_M = 0.5
ACTION_NOISE = 0.08
CHUNKS = 4
RETENTION_FAMILIES = tuple(f for f in PREDICTIVE_FAMILIES if f != "aisle")
BATCH_AISLE = 128
BATCH_RETENTION = 384
LR = 2e-4
BETA = 0.1


def aisle_action(plan_path, pose, goal, lookahead=LOOKAHEAD_M):
    tx, ty, _ = plan_lookahead_pose(plan_path, pose, goal, lookahead)
    err = wrap_angle(math.atan2(ty - pose[1], tx - pose[0]) - pose[2])
    return np.array([max(0.0, 1.0 - abs(err) / 0.6), np.clip(2.0 * err / 0.7, -1.0, 1.0)], np.float32)


def _layout_seed(seed, pass_idx, kind_id, index):
    seq = np.random.SeedSequence([int(seed), int(pass_idx), int(kind_id), int(index)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def build_jobs(checkpoint, student, seed, pass_idx, episodes):
    jobs = []
    for kind_id, kind in enumerate(("aisle", "retention")):
        items = [
            (
                "aisle" if kind == "aisle" else RETENTION_FAMILIES[i % len(RETENTION_FAMILIES)],
                _layout_seed(seed, pass_idx, kind_id, i),
            )
            for i in range(episodes)
        ]
        for chunk in range(CHUNKS):
            jobs.append((str(checkpoint), student, kind, items[chunk::CHUNKS], int(seed), int(pass_idx)))
    return jobs


def _validate_out_dir(out):
    runs_root = RUNS_ROOT.resolve()
    resolved = Path(out).resolve()
    if resolved == runs_root or not resolved.is_relative_to(runs_root):
        raise ValueError(f"Output directory must be strictly inside learning/runs/: {resolved}")
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {resolved}")
    return resolved


def _raw_action_means(model, observations, batch_size=1024):
    import torch

    policy = model.policy
    policy.eval()
    arr = np.asarray(observations, dtype=np.float32)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(arr), batch_size):
            batch = torch.as_tensor(arr[start : start + batch_size])
            feats = policy.pi_features_extractor(batch)
            outputs.append(policy.action_net(policy.mlp_extractor.forward_actor(feats)).numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _validate_narrow_samples(narrow_samples):
    if isinstance(narrow_samples, bool) or not isinstance(narrow_samples, int) or not 0 <= narrow_samples <= BATCH_RETENTION:
        raise ValueError(f"narrow_samples must be an integer in 0..{BATCH_RETENTION}, got {narrow_samples!r}")


def _collect_with_mask(job):
    import torch
    from stable_baselines3 import PPO

    checkpoint, student, kind, items, seed, pass_idx = job
    if kind not in ("aisle", "retention"):
        raise ValueError(f"Unknown collection kind {kind!r}")
    torch.set_num_threads(1)
    source = PPO.load(checkpoint, device="cpu") if (kind == "retention" and student is None) else None
    driver = PPO.load(student, device="cpu") if student is not None else None
    kind_id = 0 if kind == "aisle" else 1
    observations, targets, seen, narrow_mask = [], [], [], []
    for family, l_seed in items:
        if kind == "retention" and family == "aisle":
            raise ValueError("Refusing to include aisle in retention collection")
        env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", family, l_seed))
        try:
            obs, _ = env.reset()
            seen.append(env.family)
            is_narrow = False
            if env.family == "bay":
                bay_label = label("bay", env.layout)
                seen.append(bay_label)
                is_narrow = bay_label == "bay_narrow"
            rng = np.random.default_rng([seed, pass_idx, kind_id, l_seed])
            done, step = False, 0
            while not done:
                if kind == "aisle":
                    target = aisle_action(env._plan_path, env.env.get_robot_pose(), env.env.get_goal_pose())
                    observations.append(obs.copy())
                    targets.append(target.copy())
                    drive = driver.predict(obs, deterministic=True)[0] if driver is not None else target
                else:
                    if step % 3 == 0:
                        observations.append(obs.copy())
                        narrow_mask.append(is_narrow)
                    actor = driver if driver is not None else source
                    drive = actor.predict(obs, deterministic=True)[0]
                action = np.clip(drive + rng.normal(0.0, ACTION_NOISE, 2), -1.0, 1.0)
                obs, _, terminated, truncated, _ = env.step(action)
                done, step = terminated or truncated, step + 1
        finally:
            env.close()
    return observations, targets, seen, narrow_mask


def _collect(job):
    observations, targets, seen, _ = _collect_with_mask(job)
    return observations, targets, seen


def _retention_indices(total, narrow_idx, narrow_samples, rng):
    _validate_narrow_samples(narrow_samples)
    if narrow_samples == 0:
        return rng.integers(total, size=BATCH_RETENTION)
    if len(narrow_idx) == 0:
        raise ValueError(f"Requested narrow_samples={narrow_samples} but no bay_narrow observations are available")
    narrow_picks = narrow_idx[rng.integers(len(narrow_idx), size=narrow_samples)]
    rest = BATCH_RETENTION - narrow_samples
    if rest == 0:
        return narrow_picks
    return np.concatenate([narrow_picks, rng.integers(total, size=rest)], axis=0)


def _fit(model, aisle_obs, aisle_targets, ret_obs, ret_targets, steps, rng, *, narrow_mask=None, narrow_samples=0):
    import torch
    import torch.nn.functional as F

    _validate_narrow_samples(narrow_samples)
    narrow_idx = np.flatnonzero(narrow_mask) if narrow_mask is not None else np.array([], dtype=np.int64)
    if narrow_samples and len(narrow_idx) == 0:
        raise ValueError(f"Requested narrow_samples={narrow_samples} but no bay_narrow observations are available")
    policy = model.policy
    policy.train()
    params = [
        *policy.pi_features_extractor.parameters(),
        *policy.mlp_extractor.policy_net.parameters(),
        *policy.action_net.parameters(),
    ]
    optimizer = torch.optim.Adam(params, lr=LR)
    total_loss = 0.0
    last_loss = 0.0
    for _ in range(steps):
        pick_a = rng.integers(len(aisle_obs), size=BATCH_AISLE)
        pick_r = _retention_indices(len(ret_obs), narrow_idx, narrow_samples, rng)
        obs = torch.as_tensor(np.concatenate([aisle_obs[pick_a], ret_obs[pick_r]], axis=0))
        target = torch.as_tensor(np.concatenate([aisle_targets[pick_a], ret_targets[pick_r]], axis=0))
        mean = policy.action_net(policy.mlp_extractor.forward_actor(policy.pi_features_extractor(obs)))
        loss = F.smooth_l1_loss(mean, target, beta=BETA)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        total_loss += last_loss
    return last_loss, total_loss / steps


def _check_contract(model):
    pilot = getattr(model, "pilot", {})
    if (
        pilot.get("mode") != "vector"
        or pilot.get("reward_version") != 13
        or pilot.get("guard_enabled") is not False
        or not pilot.get("global_planner")
    ):
        raise ValueError(f"Expected guard-free vector V13 global-planner checkpoint, got {pilot!r}")


def teach_aisle(checkpoint, out, seed=11, workers=6, episodes=96, steps=2400, narrow_samples=0):
    import torch
    from stable_baselines3 import PPO

    if workers < 1 or episodes < 1 or steps < 1:
        raise ValueError("workers, episodes, and steps must be >= 1")
    _validate_narrow_samples(narrow_samples)
    ckpt_path = Path(checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    out_dir = _validate_out_dir(out)

    torch.set_num_threads(2)
    source = PPO.load(ckpt_path, device="cpu")
    _check_contract(source)
    source.policy.eval()
    model = PPO.load(ckpt_path, device="cpu")
    rng = np.random.default_rng(int(seed))

    out_dir.mkdir(parents=True, exist_ok=False)
    progress_path = out_dir / "progress.jsonl"
    aisle_obs, aisle_tgts = [], []
    ret_obs, ret_tgts, ret_narrow, ret_seen = [], [], [], []
    last_entry = None

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp, ProcessPoolExecutor(
        workers, mp_context=get_context("spawn")
    ) as pool:
        student = None
        for pass_idx in (1, 2):
            started = time.monotonic()
            jobs = build_jobs(ckpt_path, student, seed, pass_idx, episodes)
            new_ret_obs, new_ret_narrow = [], []
            for job, (obs_list, tgt_list, seen, narrow_mask) in zip(jobs, pool.map(_collect_with_mask, jobs)):
                if job[2] == "aisle":
                    aisle_obs.extend(obs_list)
                    aisle_tgts.extend(tgt_list)
                else:
                    new_ret_obs.extend(obs_list)
                    new_ret_narrow.extend(narrow_mask)
                    ret_seen.extend(seen)
            if not aisle_obs or not new_ret_obs:
                raise RuntimeError(f"Empty rollout buffer in pass {pass_idx}")
            new_ret_arr = np.asarray(new_ret_obs, dtype=np.float32)
            ret_obs.append(new_ret_arr)
            ret_tgts.append(_raw_action_means(source, new_ret_arr))
            ret_narrow.append(np.asarray(new_ret_narrow, dtype=bool))

            a_obs_arr = np.asarray(aisle_obs, dtype=np.float32)
            a_tgt_arr = np.asarray(aisle_tgts, dtype=np.float32)
            r_obs_arr = np.concatenate(ret_obs, axis=0)
            r_tgt_arr = np.concatenate(ret_tgts, axis=0)
            r_narrow_arr = np.concatenate(ret_narrow, axis=0)
            narrow_count = int(r_narrow_arr.sum())
            if narrow_samples and narrow_count == 0:
                raise ValueError(
                    f"Requested narrow_samples={narrow_samples} but no bay_narrow observations were collected in pass {pass_idx}"
                )

            last_loss, mean_loss = _fit(
                model, a_obs_arr, a_tgt_arr, r_obs_arr, r_tgt_arr, steps, rng,
                narrow_mask=r_narrow_arr, narrow_samples=narrow_samples,
            )
            entry = dict(
                pass_=pass_idx,
                aisle_samples=int(len(a_obs_arr)),
                retention_samples=int(len(r_obs_arr)),
                narrow_observations=narrow_count,
                narrow_samples=int(narrow_samples),
                retention_families=dict(sorted(Counter(ret_seen).items())),
                seconds=round(time.monotonic() - started, 3),
                steps=int(steps),
                loss=last_loss,
                mean_loss=mean_loss,
            )
            entry["pass"] = entry.pop("pass_")
            with progress_path.open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            last_entry = entry
            if pass_idx == 1:
                student = str(Path(tmp) / "student.zip")
                model.save(student)

    model.policy.eval()
    model.probe_action = model.predict(model.probe_obs, deterministic=True)[0]
    model.pilot = dict(
        model.pilot,
        lesson="aisle_follow_0.5",
        aisle_seed=int(seed),
        narrow_samples=int(narrow_samples),
    )
    student_path = out_dir / "student.zip"
    model.save(student_path)
    return dict(student=str(student_path), progress=str(progress_path), last=last_entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=96)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--narrow-samples", type=int, default=0)
    args = parser.parse_args()
    result = teach_aisle(
        args.checkpoint, args.out, args.seed, args.workers, args.episodes, args.steps,
        narrow_samples=args.narrow_samples,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
