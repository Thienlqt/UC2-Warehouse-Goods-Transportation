import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from uc2_learning.rl.curriculum import scenario, WarehouseEnv
from uc2_learning.rl.pilot import execute


def test_checkpoint_and_transfer(tmp_path):
    args = dict(command="train", mode="vector", device="cpu", seed=11,
                workers=1, rollout=16, steps=16, seconds=120)
    execute(args, tmp_path/"first")
    path = tmp_path/"first/latest.zip"
    args["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for mode in ("vector", "full"):
        execute(dict(args, mode=mode), tmp_path/mode, path)
        report = json.loads((tmp_path/mode/"report.json").read_text())
        assert report["start_step"] == 16 and report["step"] == 32
        assert "metrics.png" in report["artifacts"]
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        execute(args, tmp_path/"invalid", path)


def test_delivery_continues_without_reset():
    env = WarehouseEnv(obs_mode="vector")
    opts = scenario(6, np.random.default_rng(1), 5)
    assert opts["traffic_carts"] == 10 and len(opts["remaining_goals"]) == 2
    env.reset(seed=11, options={"goal_pose":(0,0,0), "remaining_goals":[(1,0,0)]})
    for _ in range(3):
        _, _, done, timeout, info = env.step([0,0])
    assert info["leg_complete"] and not done and not timeout
    assert env.get_goal_pose() == (1,0,0)


def test_private_job_and_verified_download(tmp_path):
    from train import prepare, verify

    args = dict(command="train", mode="vector", device="cpu", seed=11,
                workers=1, rollout=16, steps=16, seconds=120)
    meta = prepare(tmp_path, "offline", args, "offline/parent")
    assert meta["is_private"] and not meta["enable_gpu"]
    assert meta["kernel_sources"] == ["offline/parent"]
    cells = json.loads((tmp_path/meta["code_file"]).read_text())["cells"]
    assert "uc2_learning.rl.pilot" in "".join(cells[-1]["source"])
    files = {}
    for name in ("latest.zip", "progress.jsonl", "metrics.png"):
        (tmp_path/name).write_bytes(b"fixture")
        files[name] = hashlib.sha256(b"fixture").hexdigest()
    (tmp_path/"report.json").write_text(json.dumps(dict(arguments=args, artifacts=files)))
    verify(tmp_path)
    (tmp_path/"metrics.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid artifact"):
        verify(tmp_path)


@pytest.mark.parametrize("version", [2, 3])
def test_constant_reverse_turn_no_longer_beats_stopping(version):
    from uc2_learning.rl.curriculum import PilotEnv
    from uc2_learning.rl.pilot import direct

    def score(policy, i):
        env = PilotEnv(obs_mode="vector", traffic_split="validation", reward_version=version)
        opts = scenario(1, np.random.default_rng(10800+i), i)
        obs, _ = env.reset(seed=800+i, options=opts)
        total = 0
        while True:
            obs, reward, done, timeout, info = env.step(policy(obs))
            assert reward == pytest.approx(sum(info["reward_components"].values()))
            total += reward
            if done or timeout:
                return total

    for i in range(10 if version == 3 else 1):
        stopped = score(lambda _: [0, 0], i)
        assert score(direct, i) > stopped
        assert stopped > score(lambda _: [-1, 1], i)
        assert stopped > score(lambda _: [-1, -1], i)


def test_gradual_stages_and_promotion():
    from uc2_learning.rl.curriculum import STAGES, advance, practice

    state = dict(level=1, stage="1A", streak=0)
    val = dict(cases=[{}]*10, contacts=0, entered=.9, success=0.)
    advance(state, dict(val, cases=[{}]*2))
    assert state["streak"] == 0
    advance(state, val)
    advance(state, dict(val, contacts=1))
    assert state["streak"] == 0
    for stage in STAGES:
        assert state["stage"] == stage
        opts = practice(stage, np.random.default_rng(10800), 0)
        assert opts == practice(stage, np.random.default_rng(10800), 0)
        if stage == "1G":
            assert opts == scenario(1, np.random.default_rng(10800), 0)
        if stage != "1A":
            advance(state, val)
            assert state["streak"] == 0
        for _ in range(2):
            advance(state, dict(val, success=0 if stage == "1A" else .9))
    assert state == dict(level=2, stage=None, streak=0)


def test_v3_idle_far_only_and_reset():
    from uc2_learning.rl.curriculum import PilotEnv
    env = PilotEnv(obs_mode="vector", reward_version=3)
    for distance in (.6, .2, .6):
        env.reset(seed=800, options={"goal_pose": (distance, 0, 1.)})
        for tick in range(12):
            _, reward, _, _, info = env.step([0, 0])
            parts = info["reward_components"]
            assert reward == pytest.approx(sum(parts.values()))
            assert (parts["stall"] < 0) == (distance > .25 and tick >= 10)


def test_gradual_restore_and_traces(tmp_path):
    import gzip
    args = dict(command="train", mode="vector", device="cpu", seed=11,
                workers=1, rollout=16, steps=16, seconds=120,
                curriculum="gradual", reward_version=3)
    first = tmp_path/"first"
    execute(args, first)
    path = first/"latest.zip"
    args["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for override in (dict(reward_version=2), dict(curriculum="original")):
        with pytest.raises(ValueError, match="mismatch"):
            execute(dict(args, **override), tmp_path/"invalid", path)
    second = tmp_path/"second"
    execute(args, second, path)
    report = json.loads((second/"report.json").read_text())
    assert report["stage"] == "1A" and report["reward_version"] == 3
    assert report["start_step"] == 16
    assert {"validation.pdf", "trajectories.jsonl.gz"} <= report["artifacts"].keys()
    with gzip.open(second/"trajectories.jsonl.gz", "rt") as traces:
        rows = [json.loads(line) for line in traces]
    assert [r["suite"] for r in rows] == ["level-1", "level-1", "1A", "1A"]
    for row in rows:
        assert row["closest"] <= row["error"]
        assert row["reward"] == pytest.approx(sum(row["reward_components"].values()))
        assert len(row["path"]) > 1


@pytest.mark.parametrize("level", [2, 3])
def test_obstacle_practice_requires_retention_and_keeps_its_level(level):
    from uc2_learning.rl.curriculum import advance

    stage = f"{level}A"
    state = dict(level=level, stage=stage, streak=0)
    passed = dict(cases=[{}] * 10, contacts=0, entered=1., success=1.)
    advance(state, passed)
    advance(state, passed, retention=False)
    assert state == dict(level=level, stage=stage, streak=0)
    advance(state, passed)
    advance(state, passed)
    assert state == dict(level=level, stage=None, streak=0)


def test_detour_comparison_uses_contacts_before_arrivals_and_paired_time():
    from uc2_learning.rl.detours import compare_controllers

    def suite(reasons, times):
        cases = [dict(seed=i, reason=reason, elapsed_s=seconds)
                 for i, (reason, seconds) in enumerate(zip(reasons, times))]
        return dict(suite="level-2", cases=cases, contacts=reasons.count("contact"))

    direct = suite(["goal_reached", "time_limit"], [10., 100.])
    unsafe = suite(["goal_reached", "contact"], [1., 2.])
    faster = suite(["goal_reached", "time_limit"], [8., 100.])
    different_goal = suite(["time_limit", "goal_reached"], [100., 2.])
    more_arrivals = suite(["goal_reached", "goal_reached"], [12., 80.])
    assert compare_controllers(unsafe, direct)["winner"] == "direct"
    assert compare_controllers(faster, direct)["winner"] == "ppo"
    assert compare_controllers(different_goal, direct)["winner"] == "tie"
    assert compare_controllers(more_arrivals, direct)["winner"] == "ppo"
    with pytest.raises(ValueError, match="identical case seeds"):
        compare_controllers(suite(["goal_reached"], [1.]), direct)


@pytest.mark.parametrize("index", [0, 1])
def test_detour_teacher_goes_around_box(index):
    from uc2_learning.rl.curriculum import PilotEnv
    from uc2_learning.rl.detours import DetourTeacher, short_detour

    env = PilotEnv(obs_mode="vector", traffic_split="validation")
    opts = short_detour(np.random.default_rng(200), index)
    env.reset(seed=800, options=opts)
    teacher = DetourTeacher(env)
    assert len(teacher.waypoints) >= 2
    for _ in range(300):
        _, _, done, timeout, info = env.step(teacher.action(env.get_robot_pose()))
        if done or timeout:
            break
    assert info["terminal_reason"] == "goal_reached"
    env.close()


@pytest.mark.parametrize("index, short", [(0, True), (1, False)])
def test_escape_teacher_backs_out_before_reaching_goal(index, short):
    from uc2_learning.rl.curriculum import PilotEnv
    from uc2_learning.rl.escapes import EscapeTeacher, escape_layout

    env = PilotEnv(obs_mode="vector", traffic_split="validation")
    opts = escape_layout(np.random.default_rng(900), index, short=short)
    env.reset(seed=805, options=opts)
    teacher = EscapeTeacher(env)
    assert teacher.action(env.get_robot_pose())[0] < 0
    reverse = 0.
    for _ in range(750):
        _, _, done, timeout, info = env.step(teacher.action(env.get_robot_pose()))
        reverse += max(0., -info["command"]["measured_velocity"][0]) * .1
        if done or timeout:
            break
    assert info["terminal_reason"] == "goal_reached"
    assert reverse > .9
    env.close()
