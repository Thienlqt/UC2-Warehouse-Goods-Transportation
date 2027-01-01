"""Teach the narrow-bay escape by imitation: PPO's exploration never finds it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from multiprocessing import get_context
from pathlib import Path
import tempfile

import numpy as np

from uc2_learning.rl.attack import label
from uc2_learning.rl.mixed import MixedWarehouse

CLEAR_M = .35  # past the wall ends, where the robot has room to turn
CHUNKS = 4  # fixed, so the data does not depend on the worker count


def teacher(family, layout):
    """A function (pose, own action) -> label: reverse out of a narrow bay, else the policy's own."""
    out = label(family, layout) != "bay_narrow"
    if not out:
        x0, y0, yaw0 = layout["start"]
        axis = round(yaw0 / (math.pi / 2)) * math.pi / 2
        depth = max(max(box[2], box[3]) for box in layout["boxes"])

    def lesson(pose, own):
        nonlocal out
        if not out:
            x, y, yaw = pose
            out = (x0 - x) * math.cos(axis) + (y0 - y) * math.sin(axis) >= depth + CLEAR_M
        if out:
            return own
        turn = math.atan2(math.sin(axis - yaw), math.cos(axis - yaw))
        return np.array([-1., np.clip(turn, -1., 1.)], np.float32)

    return lesson


def _collect(job):
    """Observations and labels on train layouts: narrow bays ("bay") or everything else."""
    import torch
    from stable_baselines3 import PPO

    checkpoint, student, kind, seeds, seed = job
    torch.set_num_threads(1)
    source = PPO.load(checkpoint, device="cpu")
    driver = PPO.load(student, device="cpu") if student else None
    observations, labels = [], []
    for layout_seed in seeds:
        env = MixedWarehouse(source.pilot["mode"], 0, reward_version=source.pilot["reward_version"],
                             fixed=("train", "bay" if kind == "bay" else None, layout_seed))
        obs, _ = env.reset()
        if (label(env.family, env.layout) == "bay_narrow") != (kind == "bay"):
            continue  # the source's own actions on narrow bays are the mistake being replaced
        lesson = teacher(env.family, env.layout)
        rng = np.random.default_rng([seed, layout_seed])
        noise = .15 if kind == "bay" else .25
        done, step = False, 0
        while not done:
            own = source.predict(obs, deterministic=True)[0]
            target = lesson(env.env.get_robot_pose(), own)
            if kind == "bay" or step % 3 == 0:
                observations.append(obs.copy())
                labels.append(target.copy())
            drive = driver.predict(obs, deterministic=True)[0] if driver else target
            obs, _, terminated, truncated, _ = env.step(np.clip(drive + rng.normal(0., noise, 2), -1., 1.))
            done, step = terminated or truncated, step + 1
    return observations, labels


def _fit(model, data, steps, rng):
    """Regress the actor's mean onto the labels; a quarter of each batch is the bay escape."""
    import torch

    policy = model.policy
    params = [*policy.pi_features_extractor.parameters(), *policy.mlp_extractor.policy_net.parameters(),
              *policy.action_net.parameters()]
    optimizer = torch.optim.Adam(params, lr=3e-4)
    arrays = [[np.asarray(part, np.float32) for part in data[kind]] for kind in ("bay", "own")]
    for _ in range(steps):
        picks = [rng.integers(len(obs), size=size) for (obs, _), size in zip(arrays, (128, 384))]
        obs, target = (torch.as_tensor(np.concatenate([part[i][pick] for part, pick in zip(arrays, picks)]))
                       for i in (0, 1))
        mean = policy.action_net(policy.mlp_extractor.forward_actor(policy.pi_features_extractor(obs)))
        loss = ((mean.clamp(-1.2, 1.2) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"fit: {len(arrays[0][0])} bay and {len(arrays[1][0])} other samples, last loss {loss.item():.5f}",
          flush=True)


def teach(checkpoint, out, seed=0, workers=4, episodes=240, steps=6000):
    """Two passes (DAgger): the teacher drives, then the student drives and the teacher labels."""
    import torch
    from stable_baselines3 import PPO

    checkpoint, out = Path(checkpoint).resolve(), Path(out).resolve()
    if out == checkpoint:
        raise ValueError("Refusing to write over the source checkpoint")
    torch.set_num_threads(2)
    model = PPO.load(checkpoint, device="cpu")
    rng = np.random.default_rng(seed)
    data = {"bay": ([], []), "own": ([], [])}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        student = None
        for round_ in (1, 2):
            jobs = []
            for offset, kind in enumerate(("bay", "own")):
                base = 10_000_000 * round_ + 100_000 * seed + 50_000 * offset
                jobs += [(str(checkpoint), student, kind, range(base + i, base + episodes, CHUNKS), seed)
                         for i in range(CHUNKS)]
            for job, (observations, labels) in zip(jobs, pool.map(_collect, jobs)):
                data[job[2]][0].extend(observations)
                data[job[2]][1].extend(labels)
            _fit(model, data, steps, rng)
            student = str(Path(tmp) / "student.zip")
            model.save(student)
    model.probe_action = model.predict(model.probe_obs, deterministic=True)[0]
    model.pilot = dict(model.pilot, taught=True)
    model.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    teach(args.checkpoint, args.out, args.seed, args.workers)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
