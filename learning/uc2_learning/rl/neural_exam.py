"""Apply the decision rule in NEURAL_PPO.md: rank on select, lock one model, recheck it, then open the final."""
import argparse
import json
from pathlib import Path

from uc2_learning.rl import paired
from uc2_learning.rl.cart_policy import passes
from uc2_learning.rl.neural_ppo import DEFAULT_BASELINE, LOOPS, PARENT, PARENT_SHA256, SEEDS

PROTECTED = ("open", "box", "racks", "bay_narrow")


def keeps_static(result):
    return (result["groups"]["static"]["net_gain"] >= -2
            and all(result["families"][k]["newly_failed"] == 0 for k in PROTECTED))


def qualifies(result):
    return keeps_static(result) and result["groups"]["carts"]["net_gain"] > 0


def rank(results):
    def order(key):
        groups = results[key]["groups"]
        return -groups["carts"]["net_gain"], -groups["static"]["net_gain"], *key
    return sorted((k for k in results if qualifies(results[k])), key=order)


def recheck_passes(result, seeds):
    carts = result["groups"]["carts"]
    return len(seeds) >= 2 and keeps_static(result) and carts["net_gain"] >= 8 and carts["p_value"] < .05


def _paired_run(root, suite, checkpoint, workers, release=False):
    outs = [root / f"{suite}-{name}" for name in ("taught", "locked")]
    for path, out in zip((PARENT, checkpoint), outs):
        paired.run_suite(suite, path, out, workers, release=release)
    return paired.compare_dirs(*outs)


def decide(root, workers, release=False):
    root = Path(root)
    results = {}
    for seed in SEEDS:
        for loop in range(1, LOOPS + 1):
            folder = root / f"seed-{seed}"
            result = paired.compare_dirs(DEFAULT_BASELINE, folder / f"select-{loop}")
            if (result["suite"] != "select" or result["baseline_checkpoint_sha256"] != PARENT_SHA256
                    or result["candidate_checkpoint_sha256"] != paired._sha256_file(folder / f"loop-{loop}.zip")):
                raise ValueError(f"Selection checkpoint mismatch for seed {seed} loop {loop}")
            results[seed, loop] = result
    ranked = rank(results)
    verdict = dict(qualified=[list(k) for k in ranked], locked=None, recheck=None, final=None, passed=False)
    if ranked:
        seed, loop = ranked[0]
        checkpoint = root / f"seed-{seed}" / f"loop-{loop}.zip"
        with (root / "lock.json").open("x") as stream:
            json.dump(dict(seed=seed, loop=loop, sha256=paired._sha256_file(checkpoint)), stream)
        verdict.update(locked=[seed, loop], recheck=_paired_run(root, "recheck", checkpoint, workers))
        if release and recheck_passes(verdict["recheck"], {k[0] for k in ranked}):
            verdict["final"] = _paired_run(root, "final", checkpoint, workers, release=True)
            verdict["passed"] = passes(verdict["final"])
    with (root / "verdict.json").open("x") as stream:
        json.dump(verdict, stream, indent=2)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--release", action="store_true", help="Open the sealed final if the recheck passes")
    args = parser.parse_args()
    decision = decide(args.root, args.workers, args.release)
    print(json.dumps({k: v for k, v in decision.items() if k not in ("recheck", "final")}))
