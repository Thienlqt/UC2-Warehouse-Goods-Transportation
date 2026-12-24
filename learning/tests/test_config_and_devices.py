"""Tests for Step 5 configuration resolution and Step 6 device profiles."""

from pathlib import Path
import sys

import pytest

from uc2_learning.config import default_learning_root, format_resolved_config, load_config


def test_load_all_configs_and_profiles_share_schema_and_sim_settings():
    root = Path(default_learning_root())
    smoke = load_config("configs/smoke.yaml")
    assert smoke["seed"] == 11
    assert smoke["device"] == "cpu"
    from uc2_learning.env.observations import OBSERVATION_SCHEMA_VERSION
    assert smoke["feature_schema"]["version"] == OBSERVATION_SCHEMA_VERSION
    assert smoke["simulator"]["robot_radius_m"] == 0.25

    for cfg_name in ("ppo.yaml", "world_model.yaml", "evaluation.yaml"):
        other = load_config(f"configs/{cfg_name}")
        assert other["feature_schema"] == smoke["feature_schema"]
        assert other["simulator"] == smoke["simulator"]

    profiles = sorted((root / "configs" / "profiles").glob("*.yaml"))
    assert len(profiles) == 5
    for prof_path in profiles:
        merged = load_config("configs/smoke.yaml", profile_path=str(prof_path))
        assert merged["feature_schema"] == smoke["feature_schema"]
        assert merged["simulator"] == smoke["simulator"]
        summary = format_resolved_config(merged)
        assert "seed:" in summary
        assert "input_dir:" in summary
        assert "output_dir:" in summary


def test_profile_cannot_override_feature_schema_or_simulator(tmp_path):
    bad_profile = tmp_path / "bad_profile.yaml"
    bad_profile.write_text("simulator:\n  robot_radius_m: 0.99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="feature_schema"):
        load_config("configs/smoke.yaml", profile_path=str(bad_profile))


@pytest.mark.skipif(sys.version_info < (3, 10), reason="PyTorch learning environment requires Python >= 3.10")
def test_cpu_and_available_accelerators_pass_tensor_self_test():
    from uc2_learning.devices import check_all_available_devices, resolve_device, run_tensor_self_test

    dev, fell_back, _ = resolve_device("cpu")
    assert dev == "cpu"
    assert fell_back is False
    cpu_res = run_tensor_self_test("cpu")
    assert cpu_res["passed"] is True
    assert cpu_res["finite"] is True

    all_res = check_all_available_devices()
    assert all_res["all_passed"] is True
    assert "cpu" in all_res["self_tests"]
