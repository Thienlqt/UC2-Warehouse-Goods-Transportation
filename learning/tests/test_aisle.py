import hashlib
import json
import math
from pathlib import Path
import uuid

import numpy as np
import pytest

from uc2_learning.env.observations import wrap_angle
from uc2_learning.rl import aisle
from uc2_learning.rl.attack import label
from uc2_learning.rl.mixed import PREDICTIVE_FAMILIES, MixedWarehouse

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "pred_astar_ppo.zip"
TMP_RUNS = Path(__file__).resolve().parents[1] / "runs" / "adversarial" / "tmp"


def _fresh_runs_dir(prefix):
    TMP_RUNS.mkdir(parents=True, exist_ok=True)
    return TMP_RUNS / f"{prefix}-{uuid.uuid4().hex[:8]}"


def test_aisle_action_straight_turn_and_wrap():
    path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    goal = (2.0, 0.0, 0.0)

    straight = aisle.aisle_action(path, (0.0, 0.0, 0.0), goal)
    assert straight.dtype == np.float32
    np.testing.assert_allclose(straight, [1.0, 0.0], atol=1e-6)

    left = aisle.aisle_action(path, (0.0, 0.0, -0.175), goal)
    np.testing.assert_allclose(left, [1.0 - 0.175 / 0.6, 0.5], atol=1e-5)

    right = aisle.aisle_action(path, (0.0, 0.0, 0.175), goal)
    np.testing.assert_allclose(right, [1.0 - 0.175 / 0.6, -0.5], atol=1e-5)

    sharp = aisle.aisle_action(path, (0.0, 0.0, -0.9), goal)
    np.testing.assert_allclose(sharp, [0.0, 1.0], atol=1e-6)

    # Wrap across +/-pi: robot faces pi-0.1, waypoint is near -pi+0.1 relative heading.
    wrapped_path = [(0.0, 0.0), (-1.0, -0.1), (-2.0, -0.2)]
    wrapped_goal = (-2.0, -0.2, math.pi)
    pose = (0.0, 0.0, math.pi - 0.1)
    act = aisle.aisle_action(wrapped_path, pose, wrapped_goal)
    expected_err = wrap_angle(math.atan2(-0.1, -1.0) - pose[2])
    assert 0.0 < expected_err < 0.3
    assert act[0] > 0.5
    assert 0.0 < act[1] < 1.0

    # Uses 0.5 m lookahead rather than a 2.0 m endpoint.
    bend = [(0.0, 0.0), (0.6, 0.0), (0.6, 2.0)]
    act_bend = aisle.aisle_action(bend, (0.0, 0.0, 0.0), (0.6, 2.0, math.pi / 2))
    np.testing.assert_allclose(act_bend, [1.0, 0.0], atol=1e-6)


def test_build_jobs_has_no_aisle_in_retention_and_is_uniform():
    assert set(aisle.RETENTION_FAMILIES) == set(PREDICTIVE_FAMILIES) - {"aisle"}
    assert "aisle" not in aisle.RETENTION_FAMILIES
    assert "bay" in aisle.RETENTION_FAMILIES
    assert len(aisle.RETENTION_FAMILIES) == 7

    jobs_a = aisle.build_jobs(str(CHECKPOINT), None, seed=11, pass_idx=1, episodes=14)
    jobs_b = aisle.build_jobs(str(CHECKPOINT), None, seed=11, pass_idx=1, episodes=14)
    jobs_pass2 = aisle.build_jobs(str(CHECKPOINT), None, seed=11, pass_idx=2, episodes=14)
    jobs_seed2 = aisle.build_jobs(str(CHECKPOINT), None, seed=12, pass_idx=1, episodes=14)
    assert jobs_a == jobs_b
    assert len(jobs_a) == 2 * aisle.CHUNKS
    assert 4 <= aisle.CHUNKS <= 6

    aisle_items = [item for job in jobs_a if job[2] == "aisle" for item in job[3]]
    ret_items = [item for job in jobs_a if job[2] == "retention" for item in job[3]]
    assert len(aisle_items) == 14
    assert len(ret_items) == 14
    assert all(fam == "aisle" for fam, _ in aisle_items)
    assert all(fam != "aisle" for fam, _ in ret_items)
    counts = {fam: sum(1 for f, _ in ret_items if f == fam) for fam in aisle.RETENTION_FAMILIES}
    assert all(c == 2 for c in counts.values())

    aisle_seeds_p1 = {s for _, s in aisle_items}
    aisle_seeds_p2 = {s for job in jobs_pass2 if job[2] == "aisle" for _, s in job[3]}
    aisle_seeds_s2 = {s for job in jobs_seed2 if job[2] == "aisle" for _, s in job[3]}
    assert aisle_seeds_p1.isdisjoint(aisle_seeds_p2)
    assert aisle_seeds_p1.isdisjoint(aisle_seeds_s2)


def test_collect_train_only_subsampling_bay_narrow_and_reproducibility():
    # Find a train seed that produces a narrow bay.
    narrow_seed = None
    for seed in range(40):
        env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", "bay", seed))
        env.reset()
        if label("bay", env.layout) == "bay_narrow":
            narrow_seed = seed
            env.close()
            break
        env.close()
    assert narrow_seed is not None

    job_ret = (str(CHECKPOINT), None, "retention", [("bay", narrow_seed), ("open", 3)], 11, 1)
    obs1, tgt1, fams1 = aisle._collect(job_ret)
    obs2, tgt2, fams2 = aisle._collect(job_ret)
    assert tgt1 == []  # Retention targets are batch-precomputed from raw source means.
    assert len(obs1) == len(obs2) and len(obs1) > 0
    assert fams1 == fams2
    assert "bay" in fams1 and "bay_narrow" in fams1 and "open" in fams1
    assert "aisle" not in fams1
    for a, b in zip(obs1, obs2):
        np.testing.assert_array_equal(a, b)

    job_aisle = (str(CHECKPOINT), None, "aisle", [("aisle", 5)], 11, 1)
    a_obs1, a_tgt1, a_fams1 = aisle._collect(job_aisle)
    a_obs2, a_tgt2, a_fams2 = aisle._collect(job_aisle)
    assert len(a_obs1) == len(a_tgt1) == len(a_obs2) > 0
    assert a_fams1 == a_fams2 and set(a_fams1) == {"aisle"}
    for a, b, ta, tb in zip(a_obs1, a_obs2, a_tgt1, a_tgt2):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ta, tb)

    # Confirm retention refuses "aisle".
    with pytest.raises(ValueError, match="aisle"):
        aisle._collect((str(CHECKPOINT), None, "retention", [("aisle", 5)], 11, 1))


def test_raw_action_means_match_unclipped_actor_output():
    import torch
    from stable_baselines3 import PPO

    source = PPO.load(CHECKPOINT, device="cpu")
    env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", "open", 1))
    obs, _ = env.reset()
    env.close()
    batch = np.stack([obs, obs * 0.5], axis=0).astype(np.float32)

    raw = aisle._raw_action_means(source, batch)
    assert raw.shape == (2, 2) and raw.dtype == np.float32
    policy = source.policy
    policy.eval()
    with torch.no_grad():
        t = torch.as_tensor(batch)
        expected = policy.action_net(policy.mlp_extractor.forward_actor(policy.pi_features_extractor(t))).numpy()
    np.testing.assert_allclose(raw, expected, atol=1e-6, rtol=1e-5)

    # Verify _raw_action_means does not clip values outside [-1, 1].
    with torch.no_grad():
        orig_bias = policy.action_net.bias.clone()
        policy.action_net.bias.copy_(orig_bias + 5.0)
        unclipped = aisle._raw_action_means(source, batch)
        policy.action_net.bias.copy_(orig_bias)
    np.testing.assert_allclose(unclipped, raw + 5.0, atol=1e-5)
    assert np.any(unclipped > 1.0)


def test_teach_aisle_output_protection_actor_only_and_smoke_load():
    from stable_baselines3 import PPO

    before_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()

    # Refuse outside learning/runs/.
    with pytest.raises(ValueError, match="learning/runs"):
        aisle.teach_aisle(CHECKPOINT, Path("/tmp") / f"aisle-outside-{uuid.uuid4().hex[:8]}", episodes=2, steps=2)

    out_dir = _fresh_runs_dir("aisle-smoke")
    assert not out_dir.exists()
    summary = aisle.teach_aisle(CHECKPOINT, out_dir, seed=17, workers=2, episodes=7, steps=6)
    assert summary["student"].endswith("student.zip")

    # Refuse overwriting existing directory.
    with pytest.raises(FileExistsError):
        aisle.teach_aisle(CHECKPOINT, out_dir, seed=17, workers=2, episodes=7, steps=6)

    # Parent checkpoint untouched.
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == before_sha

    # Only student.zip and progress.jsonl remain in out_dir.
    assert {p.name for p in out_dir.iterdir()} == {"student.zip", "progress.jsonl"}
    progress = [json.loads(line) for line in (out_dir / "progress.jsonl").read_text().splitlines()]
    assert [row["pass"] for row in progress] == [1, 2]
    for row in progress:
        assert row["aisle_samples"] > 0 and row["retention_samples"] > 0
        assert "seconds" in row and "loss" in row and math.isfinite(row["loss"])
        assert "aisle" not in row["retention_families"]
    assert progress[1]["aisle_samples"] > progress[0]["aisle_samples"]
    assert progress[1]["retention_samples"] > progress[0]["retention_samples"]

    source = PPO.load(CHECKPOINT, device="cpu")
    student = PPO.load(out_dir / "student.zip", device="cpu")
    before, after = source.policy.state_dict(), student.policy.state_dict()
    actor = (
        "features_extractor.",
        "pi_features_extractor.",
        "mlp_extractor.policy_net.",
        "action_net.",
    )
    changed = [name for name in before if not before[name].equal(after[name])]
    assert changed and all(name.startswith(actor) for name in changed)
    assert student.seed == source.seed
    assert student.pilot["lesson"] == "aisle_follow_0.5"
    assert student.pilot["aisle_seed"] == 17
    np.testing.assert_allclose(
        student.predict(student.probe_obs, deterministic=True)[0],
        student.probe_action,
        atol=1e-5,
        rtol=1e-4,
    )

    env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", "aisle", 99))
    obs, _ = env.reset()
    act, _ = student.predict(obs, deterministic=True)
    env.close()
    assert act.shape == (2,) and np.all(np.isfinite(act))


def _find_bay_seed(target_label):
    for seed in range(60):
        env = MixedWarehouse("vector", 0, reward_version=13, fixed=("train", "bay", seed))
        env.reset()
        kind = label("bay", env.layout)
        env.close()
        if kind == target_label:
            return seed
    raise AssertionError(f"No train seed found for {target_label}")


def test_narrow_mask_aligned_and_deterministic():
    narrow_seed = _find_bay_seed("bay_narrow")
    wide_seed = _find_bay_seed("bay_wide")

    job = (str(CHECKPOINT), None, "retention", [("bay", narrow_seed), ("bay", wide_seed), ("open", 3)], 11, 1)
    obs1, tgt1, fams1, mask1 = aisle._collect_with_mask(job)
    obs2, tgt2, fams2, mask2 = aisle._collect_with_mask(job)
    assert tgt1 == tgt2 == []
    assert fams1 == fams2
    assert len(mask1) == len(obs1) > 0
    assert mask1 == mask2
    assert all(isinstance(v, bool) for v in mask1)
    assert any(mask1) and not all(mask1)

    wide_job = (str(CHECKPOINT), None, "retention", [("bay", wide_seed)], 11, 1)
    w_obs, _, _, w_mask = aisle._collect_with_mask(wide_job)
    assert len(w_obs) == len(w_mask) > 0
    assert not any(w_mask)

    # Preserve 3-tuple caller compatibility on _collect.
    c_obs, c_tgt, c_fams = aisle._collect(job)
    assert c_tgt == [] and c_fams == fams1
    assert len(c_obs) == len(obs1)
    for a, b in zip(c_obs, obs1):
        np.testing.assert_array_equal(a, b)


def test_retention_sampling_counts_and_invalid_values():
    narrow_idx = np.array([2, 5, 9], dtype=np.int64)
    total = 20

    # Default narrow_samples=0 matches baseline RNG draw identically.
    picks_0 = aisle._retention_indices(total, narrow_idx, 0, np.random.default_rng(7))
    expected_0 = np.random.default_rng(7).integers(total, size=aisle.BATCH_RETENTION)
    np.testing.assert_array_equal(picks_0, expected_0)

    # Reserved slots draw from narrow_idx, remainder from all retention.
    picks_96 = aisle._retention_indices(total, narrow_idx, 96, np.random.default_rng(7))
    assert picks_96.shape == (aisle.BATCH_RETENTION,)
    assert np.all(np.isin(picks_96[:96], narrow_idx))
    assert np.any(~np.isin(picks_96[96:], narrow_idx))

    picks_all = aisle._retention_indices(total, narrow_idx, aisle.BATCH_RETENTION, np.random.default_rng(7))
    assert picks_all.shape == (aisle.BATCH_RETENTION,)
    assert np.all(np.isin(picks_all, narrow_idx))

    for bad in (-1, aisle.BATCH_RETENTION + 1, True):
        with pytest.raises(ValueError, match="narrow_samples"):
            aisle._retention_indices(total, narrow_idx, bad, np.random.default_rng(7))

    with pytest.raises(ValueError, match="(?i)bay_narrow|narrow"):
        aisle._retention_indices(total, np.array([], dtype=np.int64), 16, np.random.default_rng(7))


def test_teach_aisle_narrow_samples_validation_no_data_metadata_and_cli(monkeypatch):
    import subprocess
    import sys
    from stable_baselines3 import PPO

    # Invalid values rejected before creating output directory.
    for bad in (-1, aisle.BATCH_RETENTION + 1, True):
        bad_dir = _fresh_runs_dir("aisle-bad-narrow")
        with pytest.raises(ValueError, match="narrow_samples"):
            aisle.teach_aisle(CHECKPOINT, bad_dir, episodes=2, steps=2, narrow_samples=bad)
        assert not bad_dir.exists()

    # No bay_narrow data collected with narrow_samples > 0 fails clearly.
    no_narrow_dir = _fresh_runs_dir("aisle-no-narrow")
    with pytest.raises(ValueError, match="(?i)bay_narrow|narrow"):
        aisle.teach_aisle(CHECKPOINT, no_narrow_dir, seed=11, workers=1, episodes=1, steps=2, narrow_samples=16)

    # CLI rejects invalid --narrow-samples.
    for bad in ("-1", "385"):
        proc = subprocess.run(
            [
                sys.executable, "-m", "uc2_learning.rl.aisle",
                "--checkpoint", str(CHECKPOINT),
                "--out", str(_fresh_runs_dir("aisle-cli-bad")),
                "--narrow-samples", bad,
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode != 0
        assert "narrow" in (proc.stderr + proc.stdout).lower()

    # Deterministic small smoke run with narrow_samples=32.
    narrow_seed = _find_bay_seed("bay_narrow")

    def tiny_jobs(checkpoint, student, seed, pass_idx, episodes):
        return [
            (str(checkpoint), student, "aisle", [("aisle", pass_idx)], seed, pass_idx),
            (str(checkpoint), student, "retention", [("bay", narrow_seed), ("open", pass_idx)], seed, pass_idx),
        ]

    monkeypatch.setattr(aisle, "build_jobs", tiny_jobs)
    out_dir = _fresh_runs_dir("aisle-narrow-smoke")
    aisle.teach_aisle(CHECKPOINT, out_dir, seed=19, workers=2, episodes=2, steps=4, narrow_samples=32)

    progress = [json.loads(line) for line in (out_dir / "progress.jsonl").read_text().splitlines()]
    assert [row["pass"] for row in progress] == [1, 2]
    assert all(row["narrow_samples"] == 32 for row in progress)
    assert progress[0]["narrow_observations"] > 0
    assert progress[1]["narrow_observations"] >= progress[0]["narrow_observations"]

    student = PPO.load(out_dir / "student.zip", device="cpu")
    assert student.pilot["narrow_samples"] == 32
    assert student.pilot["aisle_seed"] == 19
