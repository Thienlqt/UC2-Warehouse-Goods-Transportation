"""Unit tests for Step 1 run manifest generation and verification."""

import json
import os

from uc2_learning.data.manifest import (
    build_run_manifest,
    default_repo_root,
    verify_manifest,
    write_run_manifest,
)


def test_build_and_verify_manifest(tmp_path):
    repo_root = default_repo_root()
    manifest = build_run_manifest(
        repo_root=repo_root,
        launch_overrides={"perception": True, "map_file": ""},
        map_mode="known_empty_grid",
        run_options={"rate": 1.0, "scan_seed": 0, "parallel": 1},
    )

    assert manifest["git"]["short_commit"].startswith("88d91af") or len(manifest["git"]["commit"]) == 40
    assert manifest["launch"]["command_path_preserved"] is True
    assert manifest["launch"]["args"]["rviz"]["default"] == "true"
    assert manifest["map"]["mode"] == "known_empty_grid"
    assert manifest["configs"]["move_base"]["params"]["DWAPlannerROS"]["max_vel_x"] == 0.35
    assert manifest["configs"]["perception"]["params"]["predicted_obstacles"]["horizon"] == 2.0
    assert manifest["configs"]["learning"]["params"]["navigation_mode"] == "baseline"
    assert manifest["configs"]["learning"]["params"]["rl_navigation"]["enabled"] is False
    assert "catkin_ws/src/unity_slam_example/unity_slam_example/cmd_vel_guard.py" in manifest["key_files"]

    out_path = tmp_path / "run_manifest.json"
    write_run_manifest(str(out_path), manifest)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert verify_manifest(loaded, repo_root) == []


def test_verify_manifest_detects_tampering(tmp_path):
    repo_root = default_repo_root()
    manifest = build_run_manifest(repo_root=repo_root)
    manifest["configs"]["move_base"]["sha256"] = "0" * 64
    manifest["launch"]["command_path_preserved"] = False

    errors = verify_manifest(manifest, repo_root)
    assert any("move_base" in err for err in errors)
    assert any("command_path_preserved" in err for err in errors)


def test_manifest_detects_changed_map(tmp_path):
    path = tmp_path / "map.yaml"
    path.write_text("resolution: 0.05")
    root = default_repo_root()
    manifest = build_run_manifest(repo_root=root, map_file=str(path))
    assert not verify_manifest(manifest, root)
    path.write_text("resolution: 0.10")
    assert any("Map file" in err for err in verify_manifest(manifest, root))
