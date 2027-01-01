"""Scenario attacker: find traffic the trained policy fails on, and replay it in training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from uc2_learning.env.geometry import RADIUS, body_clearance, movers_at
from uc2_learning.env.traffic import scene_bounds
from uc2_learning.rl.diagnostics import Trace
from uc2_learning.rl.mixed import PREDICTIVE_FAMILIES, MixedWarehouse, case

RANGES = dict(speed=(.6, 1.6), delay=(-3., 3.), shift=(-.6, .6), size=(.8, 1.3), carts=(-3, 3))
MAX_MOVER_SPEED = .9
START_CLEARANCE_M = .30
CELL_M, STEP_S, GOAL_RADIUS_M, TIGHT_INFLATION_M = .1, .3, .25, .15
# Fixed so that the episodes, and therefore the results, never depend on the worker count.
ROUND = 16
NEUTRAL = dict(speed=1., delay=0., shift=0., size=1., carts=0)
NARROW_BAY_HALF_M = .4
# The frozen exam: changing either constant makes old and new scores incomparable.
EXAM_SEED, EXAM_PER_FAMILY = 90210, 40


def build(attack, split="train"):
    family, scene_seed, layout, motor, noise = case(
        split, attack["seed"], attack["family"], include_warehouse=True,
        predictive_ft=True, opposing_crossings=True)
    movers = []
    for cx, cy, hx, hy, vx, vy, delay, travel in layout["movers"]:
        speed = math.hypot(vx, vy)
        if speed > 0:
            cx, cy = cx - vy / speed * attack["shift"], cy + vx / speed * attack["shift"]
            gain = min(attack["speed"], MAX_MOVER_SPEED / speed)
            vx, vy = vx * gain, vy * gain
        movers.append((cx, cy, hx * attack["size"], hy * attack["size"],
                       vx, vy, max(0., delay + attack["delay"]), travel))
    layout = dict(layout, movers=movers)
    if "traffic" in layout:
        layout["traffic"] = dict(layout["traffic"], carts=max(1, layout["traffic"]["carts"] + attack["carts"]))
    return family, scene_seed, layout, motor, noise


def sample(rng, families=None):
    families = families or PREDICTIVE_FAMILIES
    attack = dict(family=str(families[rng.integers(len(families))]), seed=int(rng.integers(2**31)))
    for knob, (low, high) in RANGES.items():
        attack[knob] = int(rng.integers(low, high + 1)) if knob == "carts" else float(rng.uniform(low, high))
    return attack


def mutate(attack, rng, scale=.25):
    child = dict(attack)
    for knob, (low, high) in RANGES.items():
        value = float(np.clip(attack[knob] + rng.normal(0., scale * (high - low) / 2), low, high))
        child[knob] = round(value) if knob == "carts" else value
    if rng.random() < .3:
        child["seed"] = int(rng.integers(2**31))
    return child


def fair(layout):
    """Require a feasible drive for cart scenes. Keep the static layout connectivity check."""
    if layout.get("movers") or "traffic" in layout:
        from uc2_learning.rl.survival import witness
        return bool(witness(layout, START_CLEARANCE_M))
    x, y, yaw = layout["start"]
    xmin, ymin, xmax, ymax = scene_bounds(layout, pad=1.)
    # Cell centres line up with the start, or the few free cells of a tight bay can fall between them.
    left, below = math.floor((x - xmin) / CELL_M), math.floor((y - ymin) / CELL_M)
    xs = x + CELL_M * np.arange(-left, math.ceil((xmax - x) / CELL_M) + 1)
    ys = (y + CELL_M * np.arange(-below, math.ceil((ymax - y) / CELL_M) + 1))[:, None]

    def blocked(boxes, radius):
        mask = np.zeros((len(ys), len(xs)), dtype=bool)
        for cx, cy, hx, hy in boxes:
            mask |= np.hypot(np.maximum(np.abs(xs - cx) - hx, 0.),
                             np.maximum(np.abs(ys - cy) - hy, 0.)) <= radius
        return mask

    static = blocked(layout["boxes"], RADIUS)
    if static[below, left]:
        static = blocked(layout["boxes"], TIGHT_INFLATION_M)
    reach = np.zeros_like(static)
    reach[below, left] = True
    gx, gy = layout["goal"][:2]
    goal = np.hypot(xs - gx, ys - gy) <= GOAL_RADIUS_M
    for step in range(1, int(layout["limit"] / STEP_S) + 1):
        if (reach & goal).any():
            return True
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        reach = grown.copy()
        reach[:, 1:] |= grown[:, :-1]
        reach[:, :-1] |= grown[:, 1:]
        reach &= ~(static | blocked(movers_at(layout, step * STEP_S), RADIUS))
        if not reach.any():
            return False
    return bool((reach & goal).any())


def label(family, layout):
    """Summary name of a case: bays are split by the distance from centre line to side wall."""
    if family != "bay":
        return family
    half = math.dist(layout["boxes"][1][:2], layout["boxes"][2][:2]) / 2
    return "bay_narrow" if half < NARROW_BAY_HALF_M else "bay_wide"


def stored_case(attacks, rng):
    """A fair variation of a random stored attack, or None."""
    attack = attacks[int(rng.integers(len(attacks)))]
    for _ in range(5):
        child = mutate(attack, rng, scale=.1)
        record = build(child)
        if fair(record[2]):
            return child, record
    return None


def run_attack(model, attack, split="train", *, trace=False, driver=None):
    base_env = MixedWarehouse(model.pilot["mode"], 0, reward_version=model.pilot["reward_version"])
    env = base_env
    if model.pilot.get("observation_version") == "scratch-lidar-tracks-1":
        from uc2_learning.rl.track_encoder import TrackObsWrapper
        env = TrackObsWrapper(base_env)
    obs, _ = env.reset(options={"case": build(attack, split)})
    record = Trace(env.unwrapped)
    terminated = truncated = False
    while not (terminated or truncated):
        action = model.predict(obs, deterministic=True)[0]
        if driver is not None:
            sim = env.unwrapped
            action = driver.act(action, sim.get_robot_pose(), sim.get_goal_pose(),
                                base_env._predictive_planner._prev_tracks, sim._elapsed_s)
        obs, reward, terminated, truncated, info = env.step(action)
        if driver is not None:
            driver.reward(reward)
        record.record(env.unwrapped, info)
    row = dict(attack=attack, split=split, family=attack["family"],
               label=label(attack["family"], base_env.layout), reason=info["terminal_reason"],
               failed=info["terminal_reason"] != "goal_reached", elapsed_s=info["elapsed_s"],
               minimum_clearance_m=float(record.minimum_clearance), closest_m=float(record.closest))
    if trace:
        row.update(path=record.path, goal=base_env.layout["goal"], boxes=base_env.layout["boxes"],
                   movers=env.unwrapped._movers)
    env.close()
    return row


_model = None
_control = None


def _load(checkpoint):
    global _model, _control
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    _control = None
    if Path(checkpoint).suffix == ".json":
        from uc2_learning.rl.cart_rl import PARENT, load_policy
        _control = load_policy(checkpoint)
        checkpoint = PARENT
    _model = PPO.load(checkpoint, device="cpu")


def _episode(job):
    attack, split, trace = job
    from uc2_learning.rl.cart_policy import Driver
    driver = Driver(_control) if _control is not None else None
    return run_attack(_model, attack, split, trace=trace, driver=driver)


def _pool(checkpoint, workers):
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                               initializer=_load, initargs=(str(checkpoint),))


def _run(pool, drawn, split):
    rows = pool.map(_episode, [(attack, split, False) for attack, _ in drawn])
    return [dict(row, unfair_draws=unfair) for row, (_, unfair) in zip(rows, drawn)]


def _draw(propose, split):
    """The first fair proposal and how many unfair ones came before it."""
    for unfair in range(200):
        attack = propose()
        if fair(build(attack, split)[2]):
            return attack, unfair
    raise RuntimeError(f"No fair attack in 200 draws, last {attack}")


def cases(per_family, seed, split="train", knobs=True):
    """The survey's cases, drawn before any model has seen them."""
    rng = np.random.default_rng(seed)
    neutral = {} if knobs else NEUTRAL
    return [_draw(lambda: dict(sample(rng, [family]), **neutral), split)
            for family in PREDICTIVE_FAMILIES for _ in range(per_family)]


def survey(checkpoint, per_family, seed, workers=6, split="train", knobs=True):
    drawn = cases(per_family, seed, split, knobs)
    with _pool(checkpoint, workers) as pool:
        return _run(pool, drawn, split)


def search(checkpoint, budget, seed, workers=6, split="train"):
    rng = np.random.default_rng(seed)

    def fresh():
        return _draw(lambda: sample(rng), split)

    with _pool(checkpoint, workers) as pool:
        rows = _run(pool, [fresh() for _ in range(budget // 2)], split)
        while len(rows) < budget:
            ranked = sorted(rows, key=lambda r: (not r["failed"], r["minimum_clearance_m"]))
            parents = ranked[:max(1, len(rows) // 4)]
            drawn = []
            for _ in range(min(ROUND, budget - len(rows))):
                if parents:
                    parent = parents[rng.integers(len(parents))]["attack"]
                    drawn.append(_draw(lambda: mutate(parent, rng), split))
                else:  # budget 1: nothing to mutate yet
                    drawn.append(fresh())
            rows += _run(pool, drawn, split)
    return rows


def exam(checkpoint, workers=6):
    """The same held-out cases for every checkpoint: plain layouts and knob attacks."""
    result = {}
    for name, seed, knobs in (("normal", EXAM_SEED, False), ("attack", EXAM_SEED + 1, True)):
        rows = survey(checkpoint, EXAM_PER_FAMILY, seed, workers, split="test", knobs=knobs)
        result[name] = dict(rows=rows, families=summarize(rows), total=total(rows))
    return result


def total(rows):
    return summarize([dict(row, label="total") for row in rows])[0]


def summarize(rows):
    z = 1.959964
    table = []
    names = [row.get("label", row["family"]) for row in rows]
    for family in dict.fromkeys(names):
        group = [row for row, name in zip(rows, names) if name == family]
        n, failures = len(group), sum(row["failed"] for row in group)
        rate, unfair = failures / n, sum(row.get("unfair_draws", 0) for row in group)
        centre = (rate + z*z / (2*n)) / (1 + z*z / n)
        half = z * math.sqrt(rate * (1 - rate) / n + z*z / (4*n*n)) / (1 + z*z / n)
        table.append(dict(family=family, n=n, failures=failures,
                          contacts=sum(row["reason"] == "contact" for row in group),
                          timeouts=sum(row["reason"] == "time_limit" for row in group),
                          rate=rate, low=max(0., centre - half), high=min(1., centre + half),
                          unfair_rate=unfair / (n + unfair)))
    return sorted(table, key=lambda r: -r["rate"])


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(3, 4, figsize=(16, 12), layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, row in zip(axes.flat, rows):
        ax.set_visible(True)
        points = np.asarray(row["path"])
        for boxes, color in ((row["boxes"], "#777777"), (row["movers"], "#db572b")):
            for cx, cy, hx, hy in boxes:
                ax.add_patch(Rectangle((cx - hx, cy - hy), 2*hx, 2*hy, color=color))
        ax.plot(*points[:, :2].T, color="#176cab")
        ax.scatter(*points[0, :2], color="#176cab")
        ax.scatter(*points[-1, :2], marker="x", color="black", zorder=3)
        ax.scatter(*row["goal"][:2], marker="*", s=120, color="#29a06c")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f'{row["family"]} {row["attack"]["seed"]}\n{row["reason"]} at {row["elapsed_s"]:.1f} s', fontsize=10)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def print_table(table):
    print(f"{'family':<15}{'n':>5}{'fail':>6}{'contact':>9}{'timeout':>9}{'rate':>7}  {'95% CI':<14}{'unfair':>7}")
    for r in table:
        print(f"{r['family']:<15}{r['n']:>5}{r['failures']:>6}{r['contacts']:>9}{r['timeouts']:>9}"
              f"{r['rate']:>7.1%}  {r['low']:>5.1%}-{r['high']:<7.1%}{r['unfair_rate']:>7.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("survey", "search", "exam"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=40)
    parser.add_argument("--budget", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--neutral", action="store_true", help="Survey plain layouts, with every knob off")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "exam" and (args.seed or args.neutral or args.split != "train" or args.per_family != 40):
        parser.error("The exam is frozen: it takes only --checkpoint, --out and --workers")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    header = dict(command=args.command, checkpoint=args.checkpoint)
    if args.command == "exam":
        result = exam(args.checkpoint, args.workers)
        rows = [dict(row, exam=name) for name, part in result.items() for row in part["rows"]]
        tables = {name: part["families"] + [part["total"]] for name, part in result.items()}
        summary = {name: dict(families=part["families"], total=part["total"]) for name, part in result.items()}
        header.update(seed=EXAM_SEED, per_family=EXAM_PER_FAMILY, split="test")
    else:
        rows = (survey(args.checkpoint, args.per_family, args.seed, args.workers, args.split, not args.neutral)
                if args.command == "survey"
                else search(args.checkpoint, args.budget, args.seed, args.workers, args.split))
        tables = {args.command: summarize(rows) + [total(rows)]}
        summary = dict(families=summarize(rows), total=total(rows))
        header.update(seed=args.seed, split=args.split)
    seconds = time.monotonic() - started
    (args.out / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.out / "summary.json").write_text(json.dumps(
        dict(header, episodes=len(rows), seconds=seconds, **summary), indent=2))
    # Contacts all tie at zero clearance, so take them in turn from each family.
    turns = {}
    for r in sorted((r for r in rows if r["failed"]), key=lambda r: r["minimum_clearance_m"]):
        turns.setdefault(r["family"], []).append(r)
    worst = [r for turn in zip_longest(*turns.values()) for r in turn if r][:12]
    if worst:
        with _pool(args.checkpoint, 1) as pool:
            plot(args.out / "worst.png",
                 list(pool.map(_episode, [(r["attack"], r["split"], True) for r in worst])))
    for name, table in tables.items():
        print(f"\n{name}")
        print_table(table)
    print(f"{len(rows)} episodes, {sum(r['failed'] for r in rows)} failures, {seconds:.0f} s")


if __name__ == "__main__":
    main()
