"""Scenario attacker: deterministic builds, honest fairness check, reproducible search."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from uc2_learning.rl import attack as attacker
from uc2_learning.rl.attack import build, fair, mutate, sample, search, summarize
from uc2_learning.rl.mixed import PREDICTIVE_FAMILIES, MixedWarehouse, case

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "pred_astar_ppo.zip"
NEUTRAL = dict(family="crossing", seed=5, speed=1., delay=0., shift=0., size=1., carts=0)


def base(family, seed):
    return case("train", seed, family, include_warehouse=True, predictive_ft=True, opposing_crossings=True)


def test_build_applies_knobs_deterministically():
    assert build(NEUTRAL) == base("crossing", 5)
    attack = dict(NEUTRAL, speed=1.6, delay=-3., shift=.4, size=1.2)
    record = build(attack)
    assert record == build(attack) == build(json.loads(json.dumps(attack)))
    original = base("crossing", 5)[2]
    assert record[2]["boxes"] == original["boxes"]
    for new, old in zip(record[2]["movers"], original["movers"]):
        speed, old_speed = math.hypot(*new[4:6]), math.hypot(*old[4:6])
        assert speed == pytest.approx(min(.9, 1.6 * old_speed))
        assert new[4] / speed == pytest.approx(old[4] / old_speed)
        assert new[2:4] == pytest.approx((1.2 * old[2], 1.2 * old[3]))
        assert new[6] == pytest.approx(max(0., old[6] - 3.))
        move = (new[0] - old[0], new[1] - old[1])
        assert math.hypot(*move) == pytest.approx(.4)
        assert move[0] * old[4] + move[1] * old[5] == pytest.approx(0.)


def test_build_changes_traffic_cart_count():
    seed = next(s for s in range(100) if "traffic" in base("warehouse", s)[2])
    carts = base("warehouse", seed)[2]["traffic"]["carts"]
    attack = dict(NEUTRAL, family="warehouse", seed=seed, carts=2)
    assert build(attack)[2]["traffic"]["carts"] == carts + 2


def test_sample_and_mutate_stay_in_range_without_touching_input():
    rng = np.random.default_rng(0)
    attack = sample(rng)
    original = copy.deepcopy(attack)
    seeds = set()
    for _ in range(200):
        child = mutate(attack, rng, scale=2.)
        json.dumps(child)
        seeds.add(child["seed"])
        assert child["family"] == attack["family"] in PREDICTIVE_FAMILIES
        assert .6 <= child["speed"] <= 1.6 and -3 <= child["delay"] <= 3
        assert -.6 <= child["shift"] <= .6 and .8 <= child["size"] <= 1.3
        assert -3 <= child["carts"] <= 3 and isinstance(child["carts"], int)
    assert attack == original and len(seeds) > 1
    assert sample(rng, ["bay"])["family"] == "bay"


def scene(movers, boxes=(), goal=(3., 0., 0.), limit=15.):
    return dict(start=(0., 0., 0.), goal=goal, boxes=list(boxes), movers=list(movers), limit=limit)


def test_fair_rejects_only_the_impossible():
    assert not fair(scene([(0., 0., .2, .2, 0., .3, 0., 2.)]))
    corridor = [(2., .65, 4., .1), (2., -.65, 4., .1), (-.7, 0., .1, .7)]
    assert fair(scene([], corridor))
    assert not fair(scene([(4., 0., .25, .5, -.3, 0., 0., 10.)], corridor))
    assert fair(scene([(1.5, -2., .24, .24, 0., .5, 1., 5.)], limit=40.))


def test_fair_allows_leaving_a_tight_bay():
    bay = [(.6, 0., .1, .374), (0., -.274, .6, .1), (0., .274, .6, .1)]
    for offset in (0., .033, .071):
        layout = scene([], [(x + offset, y + offset, hx, hy) for x, y, hx, hy in bay],
                       goal=(-2. + offset, offset, 0.), limit=40.)
        layout["start"] = (offset, offset, 0.)
        assert fair(layout)


def test_mixed_stream_is_unchanged_without_attacks():
    env = MixedWarehouse("vector", seed=3, reward_version=13)
    stream = np.random.default_rng(3)
    for _ in range(5):
        env.reset()
        expected = base(None, int(stream.integers(2**32)))
        assert (env.family, env.layout) == (expected[0], expected[2])


def test_mixed_replays_stored_attacks():
    attacks = [NEUTRAL, dict(NEUTRAL, family="aisle_traffic", seed=9)]
    env = MixedWarehouse("vector", seed=3, reward_version=13, attacks=attacks, attack_fraction=1.)
    for _ in range(4):
        _, info = env.reset()
        assert info["difficulty"].startswith("attack_")
        assert env.step([0., 0.])[4]["difficulty"] == info["difficulty"]


def test_search_does_not_depend_on_worker_count():
    one = search(CHECKPOINT, 4, seed=2, workers=1)
    assert len(one) == 4
    assert one == search(CHECKPOINT, 4, seed=2, workers=2)


@pytest.mark.parametrize("failures, low, high", [
    (0, 0., .2775), (5, .2366, .7634), (10, .7225, 1.)])
def test_summarize_wilson_bounds(failures, low, high):
    rows = [dict(family="box", failed=i < failures, reason="contact" if i < failures else "goal_reached")
            for i in range(10)]
    (result,) = summarize(rows)
    assert (result["n"], result["failures"], result["contacts"], result["timeouts"]) == (10, failures, failures, 0)
    assert result["rate"] == failures / 10
    assert (result["low"], result["high"]) == pytest.approx((low, high), abs=1e-4)


def test_exam_cases_are_fixed_before_any_model_and_held_out(monkeypatch):
    seen = []

    def fake_run(pool, drawn, split):
        seen.append((split, drawn))
        return [dict(family=a["family"], failed=pool is None, reason="goal_reached") for a, _ in drawn]

    monkeypatch.setattr(attacker, "_run", fake_run)
    attacker.exam("first.zip")
    attacker.exam("second.zip")
    assert seen[:2] == seen[2:]
    (split, normal), (other_split, hard) = seen[:2]
    assert split == other_split == "test"
    assert len(normal) == len(hard) == len(PREDICTIVE_FAMILIES) * attacker.EXAM_PER_FAMILY
    assert all(a[knob] == value for a, _ in normal for knob, value in attacker.NEUTRAL.items())
    assert any(a["speed"] != 1. for a, _ in hard)
    assert {a["seed"] for a, _ in normal}.isdisjoint(a["seed"] for a, _ in hard)
    for family in PREDICTIVE_FAMILIES:
        case_ = dict(NEUTRAL, family=family)
        layouts = [build(case_, split)[2] for split in ("train", "validation", "test")]
        assert layouts[0] != layouts[1] != layouts[2] != layouts[0]


def test_bay_summary_splits_narrow_and_wide():
    for split in ("train", "validation", "test"):
        labels = {}
        for seed in range(40):
            record = build(dict(NEUTRAL, family="bay", seed=seed), split)
            labels[seed] = attacker.label("bay", record[2])
            if split != "train":
                assert (labels[seed] == "bay_narrow") == ((seed // 6) % 2 == 0)
        assert set(labels.values()) == {"bay_narrow", "bay_wide"}
    rows = [dict(family="bay", label=name, failed=False, reason="goal_reached") for name in set(labels.values())]
    assert {r["family"] for r in summarize(rows)} == {"bay_narrow", "bay_wide"}


def adversarial_args(tmp_path, **changes):
    rows = [dict(attack=NEUTRAL, failed=True), dict(attack=dict(NEUTRAL, family="bay"), failed=False)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = dict(command="train", recipe="scratch", mode="vector", device="cpu", seed=11, workers=4,
                rollout=512, steps=2048, seconds=600, global_planner=True,
                attacks=str(tmp_path / "rows.jsonl"), attack_fraction=.5,
                checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
    return dict(args, **changes)


@pytest.mark.parametrize("command, checkpoint", [("train", None), ("evaluate", CHECKPOINT)])
def test_attacks_need_a_resumed_v13_training_run(tmp_path, command, checkpoint):
    from uc2_learning.rl.scratch import run

    with pytest.raises(ValueError, match="V13"):
        run(adversarial_args(tmp_path, command=command, split="validation"), tmp_path, checkpoint)


@pytest.mark.parametrize("successes, best_step", [((90, 50), 1605632), ((50, 90), 1605632 + 2048)])
def test_adversarial_run_keeps_the_best_hard_validation(tmp_path, monkeypatch, successes, best_step):
    from stable_baselines3 import PPO
    from uc2_learning.export.scratch_policy import export
    from uc2_learning.rl import scratch
    from uc2_learning.rl.pilot import execute

    monkeypatch.setitem(scratch.ADVERSARIAL, "n_steps", 512)
    scores, calls = iter(successes), []

    def fake_survey(checkpoint, per_family, seed, workers, **kwargs):
        calls.append((Path(checkpoint).name, per_family, seed, workers, kwargs))
        good = next(scores)
        return [dict(family="box", failed=i >= good, reason="contact" if i >= good else "goal_reached")
                for i in range(96)]

    monkeypatch.setattr(attacker, "survey", fake_survey)
    folder = tmp_path / "run"
    execute(adversarial_args(tmp_path), folder, CHECKPOINT)
    assert calls == [("latest.zip", 30, 4242, 4, dict(split="validation"))] * 2
    report = json.loads((folder / "report.json").read_text())
    assert {"latest.zip", "best.zip"} <= set(report["artifacts"])
    events = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    assert [e["success"] for e in events if e["event"] == "hard_validation"] == [n / 96 for n in successes]
    assert sum(e["event"] == "validation" for e in events) == 2
    assert any(e["event"] == "episode" and e["difficulty"].startswith("attack_") for e in events)
    latest = PPO.load(folder / "latest.zip", device="cpu")
    assert latest.pilot["adversarial"] and latest.pilot["reward_version"] == 13
    assert latest.num_timesteps == 1605632 + 2048
    assert PPO.load(folder / "best.zip", device="cpu").num_timesteps == best_step
    assert (latest.n_steps, latest.batch_size, latest.n_epochs) == (512, 512, 5)
    assert report["arguments"]["rollout"] == 512
    export(folder / "latest.zip", tmp_path / "policy.onnx")


def test_actor_is_frozen_for_the_first_five_updates(tmp_path, monkeypatch):
    from stable_baselines3 import PPO
    from uc2_learning.rl import scratch
    from uc2_learning.rl.pilot import execute

    monkeypatch.setitem(scratch.ADVERSARIAL, "n_steps", 16)
    monkeypatch.setitem(scratch.ADVERSARIAL, "batch_size", 64)
    monkeypatch.setattr(attacker, "survey", lambda *a, **k: [dict(family="box", failed=False, reason="goal_reached")])
    train, moved = PPO.train, []

    def watched(model):
        before = {name: value.clone() for name, value in model.policy.state_dict().items()}
        train(model)
        names = [n for n, v in model.policy.state_dict().items() if not before[n].equal(v)]
        moved.append((any(n.startswith(("pi_features", "mlp_extractor.policy", "action_net", "log_std"))
                          for n in names),
                      any(n.startswith(("vf_features", "mlp_extractor.value", "value_net")) for n in names)))

    monkeypatch.setattr(PPO, "train", watched)
    execute(adversarial_args(tmp_path, steps=7 * 64), tmp_path / "run", CHECKPOINT)
    assert moved == [(False, True)] * 5 + [(True, True)] * 2


def test_adversarial_checkpoint_needs_attacks_to_resume(tmp_path):
    from stable_baselines3 import PPO
    from uc2_learning.rl.scratch import run

    model = PPO.load(CHECKPOINT, device="cpu")
    model.pilot["adversarial"] = True
    model.save(tmp_path / "adversarial.zip")
    args = adversarial_args(tmp_path)
    del args["attacks"]
    with pytest.raises(ValueError, match="--adversarial"):
        run(args, tmp_path, tmp_path / "adversarial.zip")
