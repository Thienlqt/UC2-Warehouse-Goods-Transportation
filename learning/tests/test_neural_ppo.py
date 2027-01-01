import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest

from uc2_learning.rl import attack, cart_rl, motion_probe, paired
from uc2_learning.rl.mixed import MixedWarehouse

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "pred_astar_ppo.zip"
TMP_RUNS = Path(__file__).resolve().parents[1] / "runs" / "adversarial" / "tmp"


def _fresh_dir(prefix):
    TMP_RUNS.mkdir(parents=True, exist_ok=True)
    return TMP_RUNS / f"{prefix}-{uuid.uuid4().hex[:8]}"


def _find_bay_seed(target_label):
    for seed in range(60):
        env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", "bay", seed))
        env.reset()
        kind = attack.label("bay", env.layout)
        env.close()
        if kind == target_label:
            return seed
    raise AssertionError(f"No train seed found for {target_label}")


def _copy_dict(state_dict):
    return {k: v.clone() for k, v in state_dict.items()}


def test_attack_module_does_not_import_torch():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import uc2_learning.rl.attack; "
            "assert 'torch' not in sys.modules; assert 'stable_baselines3' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_track_encoder_architecture_scale_and_vector_only():
    import torch
    from uc2_learning.rl.track_encoder import OBSERVATION_VERSION, TRACK_SCALE, TrackEncoder

    assert OBSERVATION_VERSION == "scratch-lidar-tracks-1"
    assert TRACK_SCALE == 5.0

    dict_space = spaces.Dict(
        {
            "vector": spaces.Box(-np.inf, np.inf, shape=(4, 128), dtype=np.float32),
            "map": spaces.Box(0, 255, shape=(4, 64, 64), dtype=np.uint8),
        }
    )
    with pytest.raises(ValueError, match="vector"):
        TrackEncoder(dict_space)

    vec_space = spaces.Box(-np.inf, np.inf, shape=(4, 128), dtype=np.float32)
    enc = TrackEncoder(vec_space)
    assert enc.features_dim == 42
    assert isinstance(enc.tracks, torch.nn.Linear)
    assert enc.tracks.in_features == 48
    assert enc.tracks.out_features == 32
    assert enc.tracks.bias is None
    assert torch.all(enc.tracks.weight == 0.0)

    rng = np.random.default_rng(3)
    obs = rng.uniform(0.0, 1.0, size=(2, 4, 128)).astype(np.float32)
    obs_t = torch.as_tensor(obs)
    with torch.no_grad():
        base_out = enc(obs_t)
        assert base_out.shape == (2, 42)
        obs_changed = obs_t.clone()
        obs_changed[:, -1, 78:126] += 0.2
        assert torch.allclose(enc(obs_changed), base_out, atol=1e-7)

        enc.tracks.weight.fill_(0.01)
        out_a = enc(obs_t)
        out_b = enc(obs_changed)
        diff = out_b[:, 10:] - out_a[:, 10:]
        expected = (0.2 * TRACK_SCALE) * torch.ones(2, 48) @ enc.tracks.weight.T
        torch.testing.assert_close(diff, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_b[:, :10], out_a[:, :10], atol=1e-7, rtol=0.0)


def test_build_student_model_zero_init_parity_metadata_and_export_reject(tmp_path):
    import torch
    from stable_baselines3 import PPO
    from uc2_learning.export.scratch_policy import export
    from uc2_learning.rl import neural_ppo
    from uc2_learning.rl.track_encoder import OBSERVATION_VERSION, TrackEncoder

    parent_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    parent = PPO.load(CHECKPOINT, device="cpu")
    parent_sd_before = _copy_dict(parent.policy.state_dict())
    parent_steps_before = parent.num_timesteps

    student = neural_ppo.build_student_model(
        parent,
        seed=11,
        loop_index=0,
        parent_sha=parent_sha,
        n_steps=32,
        n_envs=2,
        hyperparams=dict(batch_size=32, n_epochs=2),
    )

    # Parent must not be mutated.
    for k, v in parent_sd_before.items():
        assert torch.equal(parent.policy.state_dict()[k], v)
    assert parent.num_timesteps == parent_steps_before

    # Both encoders are TrackEncoder with zero-initialized track projections AFTER SB3 ortho_init.
    assert isinstance(student.policy.pi_features_extractor, TrackEncoder)
    assert isinstance(student.policy.vf_features_extractor, TrackEncoder)
    assert torch.all(student.policy.pi_features_extractor.tracks.weight == 0.0)
    assert torch.all(student.policy.vf_features_extractor.tracks.weight == 0.0)

    # All actor & critic parameters (original + tracks) remain trainable.
    for name, param in student.policy.named_parameters():
        assert param.requires_grad, f"{name} must be trainable"

    # Parity on original probe_obs AND with nonzero tracks in all frames.
    probe_zero = parent.probe_obs.copy()
    probe_zero[:, 78:126] = 0.0
    probe_nz = parent.probe_obs.copy()
    probe_nz[:, 78:126] = np.linspace(-0.5, 0.7, 48, dtype=np.float32)

    parent.policy.eval()
    student.policy.eval()
    for arr in (parent.probe_obs, probe_zero, probe_nz):
        obs_t = torch.as_tensor(arr[None])
        with torch.no_grad():
            p_mean = neural_ppo.raw_actor_means(parent.policy, obs_t)
            s_mean = neural_ppo.raw_actor_means(student.policy, obs_t)
            p_val = parent.policy.predict_values(obs_t)
            s_val = student.policy.predict_values(obs_t)
        torch.testing.assert_close(s_mean, p_mean, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(s_val, p_val, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(
            student.predict(arr, deterministic=True)[0],
            parent.predict(arr, deterministic=True)[0],
            atol=1e-6,
            rtol=1e-5,
        )
    torch.testing.assert_close(student.policy.log_std, parent.policy.log_std, atol=1e-7, rtol=0.0)

    # Metadata & cumulative step count.
    assert student.num_timesteps == parent.num_timesteps
    assert student.pilot["observation_version"] == OBSERVATION_VERSION
    assert student.pilot["seed"] == 11
    assert student.pilot["loop"] == 0
    assert student.pilot["parent_sha256"] == parent_sha
    assert student.pilot["protocol"] == paired.PROTOCOL
    assert student.pilot["additional_steps"] == 0
    assert student.pilot["base_num_timesteps"] == parent.num_timesteps
    np.testing.assert_allclose(
        student.predict(student.probe_obs, deterministic=True)[0],
        student.probe_action,
        atol=1e-6,
        rtol=1e-5,
    )

    ckpt_out = tmp_path / "student.zip"
    student.save(ckpt_out)
    reloaded = PPO.load(ckpt_out, device="cpu")
    assert reloaded.pilot["observation_version"] == OBSERVATION_VERSION
    with pytest.raises(ValueError, match="compatible"):
        export(ckpt_out, tmp_path / "student.onnx")


def test_track_obs_wrapper_and_attack_search_train_input_parity():
    from uc2_learning.rl.track_encoder import OBSERVATION_VERSION, TrackObsWrapper

    spec = dict(attack.NEUTRAL, family="crossing", seed=7, speed=1.3)
    base_a = MixedWarehouse("vector", 0, reward_version=13)
    wrapped = TrackObsWrapper(base_a)
    base_b = MixedWarehouse("vector", 0, reward_version=13)

    obs_w, _ = wrapped.reset(options={"case": attack.build(spec, "train")})
    obs_b, _ = base_b.reset(options={"case": attack.build(spec, "train")})
    assert obs_w.shape == (4, 128) and obs_w.dtype == np.float32
    np.testing.assert_array_equal(obs_w[:, :78], obs_b[:, :78])
    np.testing.assert_array_equal(obs_w[:, 126:], obs_b[:, 126:])
    np.testing.assert_array_equal(obs_w[:-1, 78:126], 0.0)

    saw_nonzero = False
    for _ in range(30):
        act = np.array([0.5, 0.0], dtype=np.float32)
        obs_w, _, term_w, trunc_w, _ = wrapped.step(act)
        obs_b, _, term_b, trunc_b, _ = base_b.step(act)
        assert (term_w, trunc_w) == (term_b, trunc_b)
        sim = wrapped.unwrapped
        expected = motion_probe.track_features(
            sim.get_robot_pose(), base_a._predictive_planner._prev_tracks, sim._elapsed_s
        )
        np.testing.assert_array_equal(obs_w[-1, 78:126], expected)
        np.testing.assert_array_equal(obs_w[:-1, 78:126], 0.0)
        np.testing.assert_array_equal(obs_w[:, :78], obs_b[:, :78])
        np.testing.assert_array_equal(obs_w[:, 126:], obs_b[:, 126:])
        saw_nonzero |= bool(np.any(expected != 0.0))
        if term_w or trunc_w:
            break
    assert saw_nonzero
    wrapped.close()
    base_b.close()

    # Check attack.run_attack opts into TrackObsWrapper ONLY for matching observation_version.
    seen_tracks = []
    seen_legacy = []

    class FakeModel:
        def __init__(self, obs_version, sink):
            self.pilot = {"mode": "vector", "reward_version": 13, "observation_version": obs_version}
            self.sink = sink

        def predict(self, obs, deterministic=True):
            self.sink.append(obs.copy())
            return np.array([0.4, 0.0], dtype=np.float32), None

    attack.run_attack(FakeModel(OBSERVATION_VERSION, seen_tracks), spec, split="train")
    attack.run_attack(FakeModel("scratch-scan-1", seen_legacy), spec, split="train")
    assert len(seen_tracks) == len(seen_legacy) > 10
    assert any(np.any(o[-1, 78:126] != 0.0) for o in seen_tracks)
    assert all(np.all(o[:, 78:126] == 0.0) for o in seen_legacy)

    # Confirm exact same observations between attack.run_attack and TrackObsWrapper training loop.
    direct_obs = []
    env_d = TrackObsWrapper(MixedWarehouse("vector", 0, reward_version=13))
    o, _ = env_d.reset(options={"case": attack.build(spec, "train")})
    while True:
        direct_obs.append(o.copy())
        o, _, t, tr, _ = env_d.step(np.array([0.4, 0.0], dtype=np.float32))
        if t or tr:
            break
    env_d.close()
    assert len(direct_obs) == len(seen_tracks)
    for a, b in zip(direct_obs, seen_tracks):
        np.testing.assert_array_equal(a, b)


def test_track_obs_wrapper_rejects_dict_and_copies():
    from uc2_learning.rl.track_encoder import TrackObsWrapper

    class DictEnv(gym.Env):
        def __init__(self):
            self.observation_space = spaces.Dict(
                {"vector": spaces.Box(-1.0, 1.0, (4, 128), np.float32)}
            )
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        def reset(self, seed=None, options=None):
            return {"vector": np.zeros((4, 128), np.float32)}, {}

        def step(self, action):
            return {"vector": np.zeros((4, 128), np.float32)}, 0.0, True, False, {}

    with pytest.raises(ValueError, match="vector"):
        TrackObsWrapper(DictEnv())


def test_tiny_ppo_update_buffer_concat_drift_gradients_and_nonfinite_check():
    import torch
    from stable_baselines3 import PPO
    from uc2_learning.rl import neural_ppo

    parent = PPO.load(CHECKPOINT, device="cpu")
    parent_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    student = neural_ppo.build_student_model(
        parent,
        seed=11,
        loop_index=1,
        parent_sha=parent_sha,
        n_steps=32,
        n_envs=2,
        hyperparams=dict(batch_size=32, n_epochs=2, learning_rate=2e-4),
    )

    spec_cross = dict(attack.NEUTRAL, family="crossing", seed=7, speed=1.2)
    spec_open = dict(attack.NEUTRAL, family="open", seed=3)
    narrow_seed = _find_bay_seed("bay_narrow")
    spec_narrow = dict(attack.NEUTRAL, family="bay", seed=narrow_seed)

    # Collect two independent 32-step rollout chunks in single-env workers (same weights).
    env0 = neural_ppo.SamplingMixedEnv("vector", 101, 13, [spec_cross], [spec_open], 1.0)
    env1 = neural_ppo.SamplingMixedEnv("vector", 102, 13, [spec_cross], [spec_narrow], 0.0)
    w0 = neural_ppo.init_local_collector(env0, student.policy.state_dict(), 32, student.policy_kwargs, 101)
    w1 = neural_ppo.init_local_collector(env1, student.policy.state_dict(), 32, student.policy_kwargs, 102)
    c0 = neural_ppo.collect_chunk(w0, 32)
    c1 = neural_ppo.collect_chunk(w1, 32)
    env0.close()
    env1.close()

    assert c0["observations"].shape == (32, 1, 4, 128)
    assert c1["observations"].shape == (32, 1, 4, 128)
    assert c0["resets"]["mined"] >= 1 and c0["resets"]["neutral"] == 0
    assert c1["resets"]["neutral"] >= 1 and c1["resets"]["mined"] == 0
    assert c1["static_obs"].shape[0] > 0
    assert bool(np.any(c1["static_is_narrow"]))

    # Static retention bank stores frozen parent raw actor means and includes narrow bay often.
    bank = neural_ppo.StaticRetentionBank(max_static=128, max_narrow=32)
    bank.add(c1["static_obs"], c1["static_is_narrow"], parent.policy)
    s_obs, s_tgt = bank.sample(16, np.random.default_rng(5), narrow_frac=0.5)
    assert s_obs.shape == (16, 4, 128) and s_tgt.shape == (16, 2)
    with torch.no_grad():
        expected_tgt = neural_ppo.raw_actor_means(parent.policy, s_obs)
    torch.testing.assert_close(s_tgt, expected_tgt, atol=1e-6, rtol=1e-5)

    # Concatenate into main rollout_buffer and verify exact drift hook gradient behavior.
    before_pi = _copy_dict(student.policy.state_dict())
    drift_losses = []
    hook = student.policy.optimizer.register_step_pre_hook(
        neural_ppo.make_drift_pre_hook(
            student, bank, np.random.default_rng(9), drift_coef=2.0,
            batch_size=16, narrow_frac=0.5, recorded_losses=drift_losses,
        )
    )
    try:
        neural_ppo.load_chunks_into_buffer(student, [c0, c1])
        assert student.rollout_buffer.observations.shape == (32, 2, 4, 128)
        assert student.rollout_buffer.full
        stats = neural_ppo.train_step(student)
    finally:
        hook.remove()

    # Hook must be removed after update, and weights must have updated finitely.
    assert len(student.policy.optimizer._optimizer_step_pre_hooks) == 0
    assert len(drift_losses) > 0 and all(math.isfinite(x) for x in drift_losses)
    assert math.isfinite(stats["approx_kl"]) and math.isfinite(stats["value_loss"])
    changed = [k for k in before_pi if not torch.equal(before_pi[k], student.policy.state_dict()[k])]
    assert any("policy_net" in k or "action_net" in k for k in changed)
    assert any("value_net" in k or "value" in k for k in changed)
    neural_ppo.verify_finite(student)

    # Verify drift pre-hook actually injects gradient pointing toward parent raw actor means.
    grad_check = neural_ppo.build_student_model(
        parent, seed=11, loop_index=1, parent_sha=parent_sha, n_steps=32, n_envs=2
    )
    with torch.no_grad():
        grad_check.policy.action_net.bias.add_(torch.tensor([0.5, -0.5]))
    d_losses = []
    d_hook = grad_check.policy.optimizer.register_step_pre_hook(
        neural_ppo.make_drift_pre_hook(
            grad_check, bank, np.random.default_rng(9), drift_coef=10.0,
            batch_size=16, narrow_frac=0.5, recorded_losses=d_losses,
        )
    )
    try:
        grad_check.policy.optimizer.zero_grad()
        (grad_check.policy.action_net.bias.sum() * 0.0).backward()
        grad_check.policy.optimizer.step()
    finally:
        d_hook.remove()
    assert d_losses[0] > 0.05
    assert grad_check.policy.action_net.bias.grad is not None
    # Bias was pushed +0.5 on dim 0 and -0.5 on dim 1 -> drift grad must be >0 on dim 0 and <0 on dim 1.
    assert grad_check.policy.action_net.bias.grad[0].item() > 0.0
    assert grad_check.policy.action_net.bias.grad[1].item() < 0.0

    # Non-finite check catches NaN.
    with torch.no_grad():
        grad_check.policy.action_net.bias[0] = float("nan")
    with pytest.raises(FloatingPointError, match="(?i)finite"):
        neural_ppo.verify_finite(grad_check)


def test_guards_parent_sha_output_dir_and_validation_isolation(tmp_path, monkeypatch):
    from uc2_learning.rl import neural_ppo

    # Bad seed rejected by CLI parser.
    proc = subprocess.run(
        [
            sys.executable, "-m", "uc2_learning.rl.neural_ppo",
            "--seed", "99", "--out", str(_fresh_dir("bad-seed")), "--workers", "1",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0

    # Output dir outside learning/runs rejected.
    monkeypatch.setattr(neural_ppo, "PARENT", CHECKPOINT)
    monkeypatch.setattr(neural_ppo, "PARENT_SHA256", hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
    outside = Path("/tmp") / f"neural-ppo-outside-{uuid.uuid4().hex[:8]}"
    with pytest.raises(ValueError, match="learning/runs"):
        neural_ppo.run_neural_ppo(
            seed=11, out=outside, workers=1, baseline=tmp_path / "baseline"
        )

    # Wrong parent SHA rejected.
    monkeypatch.setattr(neural_ppo, "PARENT", CHECKPOINT)
    monkeypatch.setattr(neural_ppo, "PARENT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="(?i)parent|sha"):
        neural_ppo.run_neural_ppo(
            seed=11, out=_fresh_dir("bad-parent"), workers=1, baseline=tmp_path / "baseline"
        )

    # Mined replay rejects validation split and static families.
    with pytest.raises(ValueError):
        cart_rl.replay([dict(failed=True, split="validation", attack=dict(family="crossing"))])
    with pytest.raises(ValueError):
        cart_rl.replay([dict(failed=True, split="train", attack=dict(family="open"))])


def test_run_neural_ppo_three_loops_carry_forward_and_continue_on_bad_select(tmp_path, monkeypatch):
    from uc2_learning.rl import neural_ppo

    parent_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    monkeypatch.setattr(neural_ppo, "PARENT", CHECKPOINT)
    monkeypatch.setattr(neural_ppo, "PARENT_SHA256", parent_sha)
    monkeypatch.setattr(neural_ppo, "STEPS_PER_LOOP", 64)
    monkeypatch.setattr(neural_ppo, "ROLLOUT_STEPS", 64)
    monkeypatch.setattr(neural_ppo, "SEARCH_BUDGET", 4)
    monkeypatch.setattr(neural_ppo, "NEUTRAL_POOL_SIZE", 8)
    monkeypatch.setattr(
        neural_ppo, "PPO_HYPERPARAMS",
        dict(neural_ppo.PPO_HYPERPARAMS, batch_size=32, n_epochs=1, learning_rate=2e-5),
    )

    baseline_dir = tmp_path / "select-baseline"
    baseline_dir.mkdir()
    monkeypatch.setattr(
        paired,
        "_load_validated_rows",
        lambda path: dict(
            suite="select",
            split="validation",
            manifest_fingerprint=paired.FROZEN_FINGERPRINTS["select"],
            checkpoint_sha256=parent_sha,
            rows={},
        ),
    )

    search_ckpts = []
    select_calls = []

    def fake_search_run(pool, drawn, split):
        assert split == "train"
        return [
            dict(
                attack=spec, split="train", family=spec["family"], label=spec["family"],
                reason="contact" if i % 2 == 0 else "goal_reached",
                failed=(i % 2 == 0), elapsed_s=1.0, minimum_clearance_m=0.0, closest_m=0.1,
                unfair_draws=unfair,
            )
            for i, (spec, unfair) in enumerate(drawn)
        ]

    class DummyPool:
        def __init__(self, ckpt, workers):
            search_ckpts.append(str(ckpt))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(attack, "_pool", DummyPool)
    monkeypatch.setattr(attack, "_run", fake_search_run)

    def fake_run_suite(suite, checkpoint, out, workers):
        assert suite == "select"
        select_calls.append((Path(checkpoint).name, workers))
        Path(out).mkdir(parents=True, exist_ok=False)
        return {}

    def fake_compare(base, cand):
        # Deliberately report a bad selection to verify all 3 loops still complete.
        slice_bad = dict(n=10, fixed=0, newly_failed=3, net_gain=-3, p_value=0.25,
                         baseline=dict(failures=1), candidate=dict(failures=4))
        return dict(
            groups=dict(static=slice_bad, carts=slice_bad, cart_plain=slice_bad, cart_attack=slice_bad),
            families=dict(
                open=slice_bad, box=slice_bad, aisle=slice_bad, bay=slice_bad, racks=slice_bad,
                crossing=slice_bad, aisle_traffic=slice_bad, warehouse=slice_bad,
                bay_narrow=slice_bad, bay_wide=slice_bad,
            ),
        )

    monkeypatch.setattr(paired, "run_suite", fake_run_suite)
    monkeypatch.setattr(paired, "compare_dirs", fake_compare)

    out_dir = _fresh_dir("neural-ppo-smoke")
    summary = neural_ppo.run_neural_ppo(seed=11, out=out_dir, workers=2, baseline=baseline_dir)

    assert len(search_ckpts) == 4
    assert [Path(p).name for p in search_ckpts] == ["init.zip", "loop-1.zip", "loop-2.zip", "loop-3.zip"]
    assert select_calls == [("loop-1.zip", 2), ("loop-2.zip", 2), ("loop-3.zip", 2)]
    assert summary["loops_completed"] == 3
    for idx in range(4):
        rows = [json.loads(l) for l in (out_dir / f"search-{idx}.jsonl").read_text().splitlines()]
        assert len(rows) == 4
    for loop in (1, 2, 3):
        assert (out_dir / f"loop-{loop}.zip").is_file()
    events = [json.loads(l) for l in (out_dir / "progress.jsonl").read_text().splitlines()]
    assert [e["index"] for e in events if e["event"] == "search"] == [0, 1, 2, 3]
    assert [e["loop"] for e in events if e["event"] == "select"] == [1, 2, 3]
    assert [e["loop"] for e in events if e["event"] == "loop_done"] == [1, 2, 3]
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == parent_sha


def test_actor_update_does_not_depend_on_the_size_of_the_value_error():
    import torch
    from stable_baselines3 import PPO
    from uc2_learning.rl import neural_ppo

    parent = PPO.load(CHECKPOINT, device="cpu")
    spec = dict(attack.NEUTRAL, family="bay", seed=_find_bay_seed("bay_narrow"))
    updated = []
    for scale in (1.0, 1000.0):
        student = neural_ppo.build_student_model(
            parent, seed=11, loop_index=1, parent_sha="x", n_steps=64, n_envs=1,
            hyperparams=dict(batch_size=32, n_epochs=2),
        )
        with torch.no_grad():
            student.policy.action_net.bias.add_(0.1)  # gives the drift penalty something to undo
        env = neural_ppo.SamplingMixedEnv("vector", 101, 13, [], [spec], 0.0)
        local = neural_ppo.init_local_collector(env, student.policy.state_dict(), 64, student.policy_kwargs, 101)
        chunk = neural_ppo.collect_chunk(local, 64)
        env.close()
        chunk["returns"] = chunk["returns"] * scale
        bank = neural_ppo.StaticRetentionBank()
        bank.add(chunk["static_obs"], chunk["static_is_narrow"], parent.policy)
        neural_ppo.load_chunks_into_buffer(student, [chunk])
        hook = student.policy.optimizer.register_step_pre_hook(
            neural_ppo.make_drift_pre_hook(student, bank, np.random.default_rng(9), 2.0, 16, 0.25, []))
        np.random.seed(4)
        try:
            neural_ppo.train_step(student)
        finally:
            hook.remove()
        updated.append(neural_ppo._snapshot_actor(student.policy))
    actor = {id(p) for module in (student.policy.pi_features_extractor, student.policy.mlp_extractor.policy_net,
                                  student.policy.action_net) for p in module.parameters()}
    actor.add(id(student.policy.log_std))
    assert {id(p) for _, p in neural_ppo._actor_named_params(student.policy)} == actor
    for name, value in updated[0].items():
        torch.testing.assert_close(updated[1][name], value, atol=1e-7, rtol=1e-5)
