"""Train a scan-only binary gate switching between a parent actor and an aisle specialist."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from uc2_learning.rl import aisle
from uc2_learning.rl.switch_policy import (
    GATE_THRESHOLD,
    build_switch_model,
    check_compatible,
    make_gate,
)

BATCH_POS = 128
BATCH_NEG = 384
LR = 1e-3


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_gate(pos_scans, neg_scans, steps, seed):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    gate = make_gate()
    gate.train()
    optimizer = torch.optim.Adam(gate.parameters(), lr=LR)
    targets = torch.cat([torch.ones(BATCH_POS, 1), torch.zeros(BATCH_NEG, 1)], dim=0)
    total_loss = 0.0
    last_loss = 0.0
    for _ in range(steps):
        pick_p = rng.integers(len(pos_scans), size=BATCH_POS)
        pick_n = rng.integers(len(neg_scans), size=BATCH_NEG)
        x = torch.as_tensor(np.concatenate([pos_scans[pick_p], neg_scans[pick_n]], axis=0))
        loss = F.binary_cross_entropy_with_logits(gate(x), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        total_loss += last_loss

    gate.eval()
    with torch.no_grad():
        pos_rate = float((gate(torch.as_tensor(pos_scans)) > GATE_THRESHOLD).float().mean().item())
        neg_rate = float((gate(torch.as_tensor(neg_scans)) > GATE_THRESHOLD).float().mean().item())
    return gate, last_loss, total_loss / steps, pos_rate, neg_rate


def train_switch(checkpoint, specialist, out, seed=11, workers=6, episodes=96, steps=1500):
    import torch
    from stable_baselines3 import PPO

    if workers < 1 or episodes < 1 or steps < 1:
        raise ValueError("workers, episodes, and steps must be >= 1")
    ckpt_path = Path(checkpoint).resolve()
    spec_path = Path(specialist).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not spec_path.is_file():
        raise FileNotFoundError(f"Specialist checkpoint not found: {spec_path}")
    out_dir = aisle._validate_out_dir(out)

    torch.set_num_threads(2)
    source = PPO.load(ckpt_path, device="cpu")
    spec = PPO.load(spec_path, device="cpu")
    check_compatible(source, spec)
    parent_sha = _sha256_file(ckpt_path)
    spec_sha = _sha256_file(spec_path)

    out_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    jobs = aisle.build_jobs(ckpt_path, str(spec_path), seed, 3, episodes)
    pos_obs, neg_obs, ret_seen = [], [], []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for job, (obs_list, _tgts, seen, _mask) in zip(jobs, pool.map(aisle._collect_with_mask, jobs)):
            if job[2] == "aisle":
                pos_obs.extend(obs_list)
            else:
                neg_obs.extend(obs_list)
                ret_seen.extend(seen)
    if not pos_obs or not neg_obs:
        raise RuntimeError(f"Empty gate buffer (pos={len(pos_obs)}, neg={len(neg_obs)})")

    pos_scans = (1.0 - np.asarray(pos_obs, dtype=np.float32)[:, -1, :72]).astype(np.float32)
    neg_scans = (1.0 - np.asarray(neg_obs, dtype=np.float32)[:, -1, :72]).astype(np.float32)
    gate, last_loss, mean_loss, pos_rate, neg_rate = _fit_gate(pos_scans, neg_scans, steps, seed)

    model = build_switch_model(
        source, spec, gate, seed=seed, parent_sha=parent_sha, specialist_sha=spec_sha
    )
    student_path = out_dir / "student.zip"
    model.save(student_path)

    entry = dict(
        pass_=3,
        positive_samples=int(len(pos_scans)),
        negative_samples=int(len(neg_scans)),
        retention_families=dict(sorted(Counter(ret_seen).items())),
        seconds=round(time.monotonic() - started, 3),
        steps=int(steps),
        loss=last_loss,
        mean_loss=mean_loss,
        threshold=GATE_THRESHOLD,
        positive_rate_above_threshold=pos_rate,
        negative_rate_above_threshold=neg_rate,
        switch_seed=int(seed),
        parent_sha256=parent_sha,
        specialist_sha256=spec_sha,
    )
    entry["pass"] = entry.pop("pass_")
    progress_path = out_dir / "progress.jsonl"
    progress_path.write_text(json.dumps(entry) + "\n")
    return dict(student=str(student_path), progress=str(progress_path), stats=entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--specialist", required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = train_switch(
        args.checkpoint, args.specialist, args.out,
        seed=args.seed, workers=args.workers, episodes=args.episodes, steps=args.steps,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
