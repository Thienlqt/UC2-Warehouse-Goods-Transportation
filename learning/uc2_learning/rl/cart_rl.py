"""Train a semi-Markov cart controller over frozen PPO, wait and lateral actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from uc2_learning.rl import attack, paired
from uc2_learning.rl.cart_policy import Control, Driver, OPTIONS

PARENT = paired.RUNS_ROOT / "adversarial/taught-v13.zip"
SEEDS = (11, 22, 33)


def save_policy(policy, dest):
    with dest.open("x") as f:
        json.dump(dict(protocol=paired.PROTOCOL, parent=paired._sha256_file(PARENT),
                       decisions=policy.decisions()), f, sort_keys=True)


def load_policy(path):
    data = json.loads(Path(path).read_text())
    if data["protocol"] != paired.PROTOCOL or data["parent"] != paired._sha256_file(PARENT):
        raise ValueError("Wrong protocol or parent SHA")
    policy = Control()
    if set(data["decisions"]) != set(policy.values):
        raise ValueError("Missing or unknown encounter type")
    for kind, action in data["decisions"].items():
        if action not in OPTIONS:
            raise ValueError("Unknown option")
        policy.values[kind][action] = [1, 1.]
    return policy


def draw(rng, size, hostile):
    families = paired.CART_FAMILIES if hostile else paired.CART_FAMILIES + paired.STATIC_FAMILIES
    draws = []
    rejected = unchanged = 0
    for i in range(size):
        family = families[i % len(families)]
        for _ in range(200):
            spec = attack.sample(rng, [family])
            spec["seed"] %= 1_000_000_000
            if not hostile:
                spec.update(attack.NEUTRAL)
            elif not paired.is_effective(spec, "train"):
                unchanged += 1
                continue
            if attack.fair(attack.build(spec, "train")[2]):
                draws.append(spec)
                break
            rejected += 1
        else:
            raise RuntimeError(f"No accepted layout for {family}")
    return draws, dict(kept=size, no_witness=rejected, unchanged=unchanged,
                       proposed=size + rejected + unchanged)


def replay(rows):
    if any(r.get("split") != "train" or r["attack"]["family"] not in paired.CART_FAMILIES
           for r in rows):
        raise ValueError("Expected only train cart attacks")
    return [r["attack"] for r in rows if r["failed"]]


def _rollout(job):
    spec, policy, explore = job
    driver = Driver(policy, explore)
    result = attack.run_attack(attack._model, spec, split="train", driver=driver)
    return dict(result, trajectory=driver.trajectory)


def _write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def train(seed, folder, workers, baseline):
    rng = np.random.default_rng(seed)
    policy = Control()
    folder = paired._validate_out_dir(folder)
    folder.mkdir(parents=True)
    reference = paired._load_validated_rows(baseline)
    if reference["suite"] != "select" or reference["checkpoint_sha256"] != paired._sha256_file(PARENT):
        raise ValueError("Expected taught selection baseline")

    def event(name, **data):
        line = json.dumps(dict(seed=seed, event=name, **data), allow_nan=False)
        print(line, flush=True)
        with (folder / "progress.jsonl").open("a") as stream:
            print(line, file=stream)

    def search(pool, index):
        specs, counts = draw(rng, 96, True)
        rows = list(pool.map(_rollout, [(s, policy, None) for s in specs]))
        _write_rows(folder / f"search-{index}.jsonl", rows)
        failures = replay(rows)
        event("search", index=index, failed=len(failures), draws=counts, policy=policy.decisions())
        return failures

    with attack._pool(PARENT, workers) as pool:
        failures = search(pool, 0)
        for index in (1, 2):
            if not failures:
                raise RuntimeError("No current cart failures to mine")
            normal, counts = draw(rng, 64, False)
            mined = [failures[i] for i in rng.permutation(len(failures))[:48]]
            # Exploring starts at the first encounter, then follow the current policy.
            # Never use the witness, scene identity or simulator actors to drive.
            jobs = [(s, policy, opt) for s in mined + normal for opt in OPTIONS]
            rows = list(pool.map(_rollout, jobs))
            _write_rows(folder / f"learn-{index}.jsonl", rows)
            for row in rows:
                policy.learn(row["trajectory"])
            path = folder / f"round-{index}.json"
            save_policy(policy, path)
            event("update", index=index, mined=len(mined), normal=counts, episodes=len(rows),
                  values=policy.values, policy=policy.decisions())
            out = folder / f"select-{index}"
            paired.run_suite("select", path, out, workers)
            metrics = paired.compare_dirs(baseline, out)
            static, carts = (metrics["groups"][k] for k in ("static", "carts"))
            event("select", index=index, carts=carts, static=static,
                  narrow=metrics["families"]["bay_narrow"])
            if static["newly_failed"]:
                event("stop", reason="static regression")
                return
            failures = search(pool, index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    train(args.seed, args.out, args.workers, args.baseline)


if __name__ == "__main__":
    main()
