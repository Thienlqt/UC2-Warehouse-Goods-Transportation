"""Apply the preregistered selection, confirmation and release rules in CART_RL.md."""
import argparse
import json
from pathlib import Path

from uc2_learning.rl import paired
from uc2_learning.rl.cart_policy import passes
from uc2_learning.rl.cart_rl import PARENT, SEEDS, load_policy


def pick(rounds):
    if len(rounds) != 2 or any(r["groups"]["static"]["newly_failed"] for r in rounds):
        raise ValueError("Incomplete training or static regression")
    return max((r["groups"]["carts"]["net_gain"], i) for i, r in enumerate(rounds, 1))[1]


def eligible(checks):
    return set(checks) == set(SEEDS) and all(
        len(results) == 2 and all(r["groups"]["carts"]["net_gain"] > 0 and
                                  r["groups"]["static"]["newly_failed"] == 0 for r in results)
        for results in checks.values()
    )


def batch(root, suite, paths, workers):
    hashes = {name: paired._sha256_file(path) for name, path in paths.items()}
    with (root / f"{suite}-lock.json").open("x") as stream:
        json.dump(dict(suite=suite, fingerprint=paired.FROZEN_FINGERPRINTS[suite],
                       hashes=hashes), stream, indent=2)
    runs = {}
    for name, digest in hashes.items():
        if digest not in runs:
            if paired._sha256_file(paths[name]) != digest:
                raise ValueError("Checkpoint changed after locking")
            out = root / f"{suite}-{name}"
            paired.run_suite(suite, paths[name], out, workers, release=suite == "final")
            runs[digest] = out
    return {name: runs[digest] for name, digest in hashes.items()}


def evaluate(root, workers, release):
    root = root.resolve()
    if not root.is_relative_to(paired.RUNS_ROOT.resolve()):
        raise ValueError("Use a directory in learning/runs")
    selected = {}
    paths = {"taught": PARENT}
    for seed in SEEDS:
        folder = root / f"fit-{seed}"
        events = [json.loads(line) for line in (folder/"progress.jsonl").read_text().splitlines()]
        if (any(e["seed"] != seed for e in events)
                or [e["index"] for e in events if e["event"] == "search"] != [0, 1, 2]):
            raise ValueError("Incomplete search loop or wrong seed")
        rounds = [paired.compare_dirs(root/"select-taught", folder/f"select-{i}") for i in (1, 2)]
        index = pick(rounds)
        path = folder / f"round-{index}.json"
        result = rounds[index - 1]
        if (result["suite"] != "select" or result["baseline_checkpoint_sha256"] != paired._sha256_file(PARENT)
                or result["candidate_checkpoint_sha256"] != paired._sha256_file(path)):
            raise ValueError("Selection checkpoint mismatch")
        selected[seed] = result
        paths[str(seed)] = path
        print(seed, index, load_policy(path).decisions(), flush=True)
    confirm = batch(root, "confirm", paths, workers)
    checks = {s: (selected[s], paired.compare_dirs(confirm["taught"], confirm[str(s)])) for s in SEEDS}
    with (root/"validation.json").open("x") as f:
        json.dump(checks, f, indent=2)
    print("eligible", eligible(checks), flush=True)
    if not release or not eligible(checks):
        return
    paths["original"] = paired.LEARNING_ROOT / "models/pred_astar_ppo.zip"
    final = batch(root, "final", paths, workers)
    results = {name: paired.compare_dirs(final["taught"], out)
               for name, out in final.items() if name != "taught"}
    verdict = {s: passes(results[str(s)]) for s in SEEDS}
    with (root/"verdict.json").open("x") as f:
        json.dump(dict(passed=all(verdict.values()), seeds=verdict, comparisons=results), f, indent=2)
    print("passed", verdict, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    evaluate(args.root, args.workers, args.release)
