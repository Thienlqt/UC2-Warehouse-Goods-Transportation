import hashlib
import json
import math
from pathlib import Path
import uuid

import numpy as np
import pytest

from uc2_learning.export.scratch_policy import export, open_policy, predict
from uc2_learning.rl import aisle, aisle_switch
from uc2_learning.rl.switch_policy import GATE_THRESHOLD, SwitchPolicy, build_switch_model, make_gate

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "pred_astar_ppo.zip"
TMP_RUNS = Path(__file__).resolve().parents[1] / "runs" / "adversarial" / "tmp"


def _fresh_dir(prefix):
    TMP_RUNS.mkdir(parents=True, exist_ok=True)
    return TMP_RUNS / f"{prefix}-{uuid.uuid4().hex[:8]}"


def _make_specialist_copy(dst_dir, delta=0.45):
    import torch
    from stable_baselines3 import PPO

    dst_dir.mkdir(parents=True, exist_ok=True)
    spec = PPO.load(CHECKPOINT, device="cpu")
    with torch.no_grad():
        spec.policy.action_net.bias.add_(torch.tensor([delta, -delta], dtype=torch.float32))
    spec.probe_action = spec.predict(spec.probe_obs, deterministic=True)[0]
    path = dst_dir / "specialist.zip"
    spec.save(path)
    return path


def _synthetic_obs_pair():
    rng = np.random.default_rng(123)
    aisle_obs = np.full((16, 4, 128), 0.25, dtype=np.float32)
    aisle_obs[:, :, :72] = np.clip(0.15 + rng.normal(0.0, 0.02, (16, 4, 72)), 0.0, 1.0)
    ret_obs = np.full((24, 4, 128), 0.25, dtype=np.float32)
    ret_obs[:, :, :72] = np.clip(0.85 + rng.normal(0.0, 0.02, (24, 4, 72)), 0.0, 1.0)
    return aisle_obs, ret_obs


def test_switch_policy_mixed_batch_and_scan_only_gate():
    import torch
    from stable_baselines3 import PPO

    parent = PPO.load(CHECKPOINT, device="cpu")
    spec_path = _make_specialist_copy(_fresh_dir("sw-spec"), delta=0.6)
    specialist = PPO.load(spec_path, device="cpu")

    # Build a deterministic gate whose logit depends only on mean(1 - scan).
    gate = make_gate()
    with torch.no_grad():
        for layer in gate:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
        gate[0].weight[:, :] = 1.0 / 72.0
        gate[2].weight[:, :] = 1.0 / 64.0
        gate[4].weight[:, :] = 10.0 / 32.0
        gate[4].bias.fill_(-5.0 + GATE_THRESHOLD)

    model = build_switch_model(parent, specialist, gate, seed=5, parent_sha="p" * 64, specialist_sha="s" * 64)
    assert isinstance(model.policy, SwitchPolicy)
    assert model.policy_class is SwitchPolicy
    assert math.isclose(GATE_THRESHOLD, math.log(19.0), rel_tol=1e-12)

    aisle_obs, ret_obs = _synthetic_obs_pair()
    mixed = np.concatenate([aisle_obs[:4], ret_obs[:4]], axis=0)
    obs_t = torch.as_tensor(mixed)

    with torch.no_grad():
        gate_logits = model.policy.aisle_gate(1.0 - obs_t[:, -1, :72]).squeeze(-1)
        assert torch.all(gate_logits[:4] > GATE_THRESHOLD)
        assert torch.all(gate_logits[4:] <= GATE_THRESHOLD)

        switched = model.policy._predict(obs_t, deterministic=True)
        p_out = parent.policy._predict(obs_t, deterministic=True)
        s_out = specialist.policy._predict(obs_t, deterministic=True)

    np.testing.assert_allclose(switched[:4].numpy(), s_out[:4].numpy(), atol=1e-6)
    np.testing.assert_allclose(switched[4:].numpy(), p_out[4:].numpy(), atol=1e-6)
    assert not np.allclose(p_out[:4].numpy(), s_out[:4].numpy(), atol=1e-2)

    # Gate logits must ignore history frames 0..2 and non-scan features 72..127 of frame 3.
    perturbed = mixed.copy()
    perturbed[:, :3, :] = 0.99
    perturbed[:, 3, 72:] = -3.5
    with torch.no_grad():
        logits_after = model.policy.aisle_gate(1.0 - torch.as_tensor(perturbed)[:, -1, :72]).squeeze(-1)
    np.testing.assert_allclose(logits_after.numpy(), gate_logits.numpy(), atol=1e-6)


def test_switch_policy_safety_guards_and_nested_rejection():
    import torch
    from stable_baselines3 import PPO

    parent = PPO.load(CHECKPOINT, device="cpu")
    spec_path = _make_specialist_copy(_fresh_dir("sw-safe"))
    specialist = PPO.load(spec_path, device="cpu")
    gate = make_gate()
    model = build_switch_model(parent, specialist, gate, seed=3, parent_sha="a" * 64, specialist_sha="b" * 64)
    obs = np.zeros((1, 4, 128), dtype=np.float32)
    obs_t = torch.as_tensor(obs)

    with pytest.raises(RuntimeError, match="(?i)inference"):
        model.policy.train(True)
    with pytest.raises(ValueError, match="(?i)deterministic"):
        model.policy._predict(obs_t, deterministic=False)
    with pytest.raises(ValueError, match="(?i)deterministic"):
        model.predict(obs[0], deterministic=False)
    with pytest.raises(RuntimeError, match="(?i)inference"):
        model.policy.forward(obs_t)
    with pytest.raises(RuntimeError, match="(?i)inference"):
        model.policy.evaluate_actions(obs_t, torch.zeros((1, 2)))
    with pytest.raises(RuntimeError, match="(?i)inference"):
        model.policy.get_distribution(obs_t)

    # Reject nested switch policies.
    with pytest.raises(ValueError, match="(?i)nested|switch|inference"):
        build_switch_model(model, specialist, gate, seed=3, parent_sha="a" * 64, specialist_sha="b" * 64)
    with pytest.raises(ValueError, match="(?i)nested|switch|inference"):
        build_switch_model(parent, model, gate, seed=3, parent_sha="a" * 64, specialist_sha="b" * 64)

    # Reject dict / non-vector observation inputs.
    with pytest.raises(ValueError, match="(?i)vector"):
        model.policy._predict({"vector": obs_t}, deterministic=True)


def test_aisle_switch_train_only_mocked_repeatability_save_load_and_onnx(monkeypatch):
    from stable_baselines3 import PPO

    before_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    spec_path = _make_specialist_copy(_fresh_dir("sw-run-spec"), delta=0.5)
    aisle_obs, ret_obs = _synthetic_obs_pair()
    seen_jobs = []

    class DummyPool:
        def __init__(self, workers, mp_context=None):
            self.workers = workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, jobs):
            seen_jobs.extend(jobs)
            return [fn(job) for job in jobs]

    def fake_collect(job):
        _ckpt, student, kind, _items, _seed, pass_idx = job
        assert pass_idx == 3
        assert Path(student).resolve() == spec_path.resolve()
        if kind == "aisle":
            return list(aisle_obs[:4]), [], ["aisle"], []
        return list(ret_obs[:6]), [], ["open", "bay", "bay_narrow"], [False, False, False, False, True, True]

    monkeypatch.setattr(aisle_switch, "ProcessPoolExecutor", DummyPool)
    monkeypatch.setattr(aisle, "_collect_with_mask", fake_collect)

    # Output protection.
    with pytest.raises(ValueError, match="learning/runs"):
        aisle_switch.train_switch(CHECKPOINT, spec_path, Path("/tmp") / f"sw-out-{uuid.uuid4().hex[:8]}", episodes=4, steps=10)

    out1 = _fresh_dir("sw-out-1")
    out2 = _fresh_dir("sw-out-2")
    aisle_switch.train_switch(CHECKPOINT, spec_path, out1, seed=21, workers=2, episodes=8, steps=60)
    aisle_switch.train_switch(CHECKPOINT, spec_path, out2, seed=21, workers=2, episodes=8, steps=60)

    # Existing directory refused.
    with pytest.raises(FileExistsError):
        aisle_switch.train_switch(CHECKPOINT, spec_path, out1, seed=21, workers=2, episodes=8, steps=60)

    # Verify both kinds used the specialist driver and pass 3.
    assert seen_jobs
    assert {j[2] for j in seen_jobs} == {"aisle", "retention"}
    assert all(j[5] == 3 and Path(j[1]).resolve() == spec_path.resolve() for j in seen_jobs)

    # Only student.zip and progress.jsonl exist in out1.
    assert {p.name for p in out1.iterdir()} == {"student.zip", "progress.jsonl"}
    prog1 = json.loads((out1 / "progress.jsonl").read_text().strip())
    prog2 = json.loads((out2 / "progress.jsonl").read_text().strip())
    assert prog1["positive_samples"] == 16
    assert prog1["negative_samples"] == 24
    assert prog1["loss"] == pytest.approx(prog2["loss"], abs=1e-7)
    assert prog1["mean_loss"] == pytest.approx(prog2["mean_loss"], abs=1e-7)

    # Reload via PPO.load and verify repeatability, frozen actors, metadata, and probe.
    parent = PPO.load(CHECKPOINT, device="cpu")
    specialist = PPO.load(spec_path, device="cpu")
    sw1 = PPO.load(out1 / "student.zip", device="cpu")
    sw2 = PPO.load(out2 / "student.zip", device="cpu")

    assert isinstance(sw1.policy, SwitchPolicy)
    for key in sw1.policy.state_dict():
        assert sw1.policy.state_dict()[key].equal(sw2.policy.state_dict()[key])
    for key, val in parent.policy.state_dict().items():
        assert val.equal(sw1.policy.state_dict()[key])
    for src_mod, dst_mod in (
        (specialist.policy.pi_features_extractor, sw1.policy.specialist_actor[0]),
        (specialist.policy.mlp_extractor.policy_net, sw1.policy.specialist_actor[1]),
        (specialist.policy.action_net, sw1.policy.specialist_actor[2]),
    ):
        for k, v in src_mod.state_dict().items():
            assert v.equal(dst_mod.state_dict()[k])

    assert sw1.pilot["inference_only"] is True
    assert sw1.pilot["switch_policy"] is True
    assert sw1.pilot["switch_seed"] == 21
    assert sw1.pilot["switch_parent_sha256"] == before_sha
    assert sw1.pilot["switch_specialist_sha256"] == hashlib.sha256(spec_path.read_bytes()).hexdigest()
    np.testing.assert_allclose(
        sw1.predict(sw1.probe_obs, deterministic=True)[0],
        sw1.probe_action,
        atol=1e-5,
        rtol=1e-4,
    )

    # Parent checkpoint untouched.
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == before_sha

    # ONNX export parity via existing exporter.
    onnx_path = out1 / "switch.onnx"
    error = export(out1 / "student.zip", onnx_path)
    assert error <= 1e-5
    session, contract = open_policy(onnx_path)
    assert contract["inference_only"] is True
    for obs in (aisle_obs[0], ret_obs[0]):
        expected, _ = sw1.predict(obs, deterministic=True)
        actual = predict(session, obs)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
