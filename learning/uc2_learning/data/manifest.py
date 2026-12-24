"""Baseline run manifest builder and verifier (Step 1)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

import yaml

SCHEMA_VERSION = "1.0"
EXPECTED_STARTING_REVISION = "88d91af"

CONFIG_FILES = [
    "catkin_ws/src/unity_slam_example/config/move_base.yaml",
    "catkin_ws/src/unity_slam_example/config/move_base_predicted.yaml",
    "catkin_ws/src/unity_slam_example/config/perception.yaml",
    "catkin_ws/src/unity_slam_example/config/amcl.yaml",
    "catkin_ws/src/unity_slam_example/config/slam_toolbox.yaml",
    "catkin_ws/src/unity_slam_example/config/stations.yaml",
    "catkin_ws/src/unity_slam_example/config/learning.yaml",
]

KEY_FILES = [
    "catkin_ws/src/unity_slam_example/launch/unity_slam_example.launch",
    "catkin_ws/src/unity_slam_example/unity_slam_example/predicted_obstacles.py",
    "catkin_ws/src/unity_slam_example/unity_slam_example/cmd_vel_guard.py",
    "catkin_ws/src/unity_slam_example/unity_slam_example/reverse_limit.py",
    "catkin_ws/src/unity_slam_example/unity_slam_example/guard_math.py",
    "catkin_ws/src/unity_slam_example/unity_slam_example/avoidance_math.py",
    "catkin_ws/src/unity_slam_example/test/scenarios.py",
    "catkin_ws/src/unity_slam_example/test/busy_traffic.py",
    "catkin_ws/src/unity_slam_example/test/unity_stall_monitor.py",
    "UnityProject/Assets/Scripts/WarehouseMover.cs",
    "docs/delivery_requests.md",
]


def default_repo_root():
    """Return repository root inferred from this file's location."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def sha256_file(path):
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(repo_root, args):
    result = subprocess.run(
        ["git", "-C", repo_root] + list(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_info(repo_root):
    """Capture git commit, branch, and dirty state."""
    commit = _run_git(repo_root, ["rev-parse", "HEAD"]) or ""
    short_commit = _run_git(repo_root, ["rev-parse", "--short", "HEAD"]) or ""
    branch = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]) or ""
    status_raw = _run_git(repo_root, ["status", "--porcelain"])
    dirty_files = []
    if status_raw:
        for line in status_raw.splitlines():
            if line.strip():
                dirty_files.append(line.strip())
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "starting_revision_expected": EXPECTED_STARTING_REVISION,
    }


def parse_launch_file(launch_path):
    """Parse launch <arg>, key node <param> entries, remaps, and command path integrity."""
    tree = ET.parse(launch_path)
    root = tree.getroot()

    args = {}
    for elem in root.iter("arg"):
        name = elem.attrib.get("name")
        if name and "default" in elem.attrib:
            args[name] = {
                "default": elem.attrib.get("default", ""),
                "doc": elem.attrib.get("doc", ""),
            }

    target_nodes = {"move_base", "reverse_limit", "cmd_vel_guard", "teleop_assist", "delivery_controller"}
    nodes = {}

    def _walk_baseline(elem):
        for child in elem:
            if child.tag == "group":
                cond = child.attrib.get("if", "")
                if "scratch_policy" in cond and "!=" in cond:
                    continue
                _walk_baseline(child)
            elif child.tag == "node":
                name = child.attrib.get("name") or child.attrib.get("type")
                if name not in target_nodes or name in nodes:
                    continue
                params = {}
                for p in child.findall("param"):
                    pname = p.attrib.get("name")
                    if pname:
                        params[pname] = p.attrib.get("value", "")
                remaps = [
                    {"from": r.attrib.get("from", ""), "to": r.attrib.get("to", "")}
                    for r in child.findall("remap")
                ]
                nodes[name] = {
                    "pkg": child.attrib.get("pkg", ""),
                    "type": child.attrib.get("type", ""),
                    "params": params,
                    "remaps": remaps,
                }

    _walk_baseline(root)

    move_base_remaps = nodes.get("move_base", {}).get("remaps", [])
    move_base_to_dwa = any(
        r.get("from") == "cmd_vel" and r.get("to") == "cmd_vel_dwa" for r in move_base_remaps
    )
    reverse_remaps = nodes.get("reverse_limit", {}).get("remaps", [])
    reverse_intact = "reverse_limit" in nodes and not any(
        r.get("to") == "cmd_vel_selected" or r.get("to") == "/cmd_vel_selected"
        for r in reverse_remaps
    )
    guard_remaps = nodes.get("cmd_vel_guard", {}).get("remaps", [])
    guard_intact = "cmd_vel_guard" in nodes and not any(
        r.get("from") == "cmd_vel" for r in guard_remaps
    )

    return {
        "args": args,
        "nodes": nodes,
        "command_path": [
            "move_base",
            "/cmd_vel_dwa",
            "reverse_limit",
            "/cmd_vel_nav",
            "cmd_vel_guard",
            "/cmd_vel",
        ],
        "command_path_preserved": bool(move_base_to_dwa and reverse_intact and guard_intact),
    }


def _load_yaml_record(repo_root, rel_path):
    abs_path = os.path.join(repo_root, rel_path)
    with open(abs_path, "r", encoding="utf-8") as handle:
        parsed = yaml.safe_load(handle)
    return {
        "path": rel_path,
        "sha256": sha256_file(abs_path),
        "params": parsed if parsed is not None else {},
    }


def build_run_manifest(
    repo_root,
    launch_overrides=None,
    map_mode="known_empty_grid",
    map_file="",
    run_options=None,
    navigation_mode="baseline",
):
    """Build a complete Step 1 run manifest capturing code revision, launch, map, and configs."""
    repo_root = os.path.abspath(repo_root)
    launch_rel = "catkin_ws/src/unity_slam_example/launch/unity_slam_example.launch"
    launch_abs = os.path.join(repo_root, launch_rel)
    launch_info = parse_launch_file(launch_abs)
    launch_info["path"] = launch_rel
    launch_info["sha256"] = sha256_file(launch_abs)
    launch_info["overrides"] = dict(launch_overrides or {})

    configs = {}
    for rel_path in CONFIG_FILES:
        key = os.path.splitext(os.path.basename(rel_path))[0]
        configs[key] = _load_yaml_record(repo_root, rel_path)

    key_files = {}
    for rel_path in KEY_FILES:
        abs_path = os.path.join(repo_root, rel_path)
        key_files[rel_path] = sha256_file(abs_path)

    map_path = os.path.join(repo_root, map_file) if map_file else ""
    if map_path and not os.path.isfile(map_path):
        raise FileNotFoundError(map_path)
    map_record = {
        "mode": map_mode,
        "map_file": map_file,
        "map_file_sha256": sha256_file(map_path) if map_path else "",
        "scenario_default_grid": {
            "frame_id": "map",
            "resolution": 0.05,
            "width": 600,
            "height": 400,
            "origin_xy": [-10.0, -10.0],
        },
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "navigation_mode": navigation_mode,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_info(repo_root),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "ros_distro": os.environ.get("ROS_DISTRO", ""),
        },
        "launch": launch_info,
        "map": map_record,
        "configs": configs,
        "key_files": key_files,
        "run_options": dict(run_options or {}),
    }


def write_run_manifest(path, manifest):
    """Write manifest to strict JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def verify_manifest(manifest, repo_root):
    """Return a list of validation errors for a manifest against repo_root (empty = valid)."""
    errors = []
    repo_root = os.path.abspath(repo_root)
    for required_key in ("schema_version", "git", "launch", "map", "configs", "key_files"):
        if required_key not in manifest:
            errors.append(f"Missing required top-level key: {required_key}")
    if errors:
        return errors

    git = manifest.get("git", {})
    if not git.get("commit"):
        errors.append("git.commit is empty")

    nav_mode = manifest.get("navigation_mode", "baseline")
    launch = manifest.get("launch", {})
    if nav_mode == "baseline" and not launch.get("command_path_preserved"):
        errors.append("launch.command_path_preserved is False")
    launch_path = launch.get("path", "")
    if not launch_path or not os.path.isfile(os.path.join(repo_root, launch_path)):
        errors.append(f"Launch file missing: {launch_path}")
    elif sha256_file(os.path.join(repo_root, launch_path)) != launch.get("sha256"):
        errors.append(f"Launch file sha256 mismatch: {launch_path}")

    map_record = manifest.get("map", {})
    if map_record.get("map_file"):
        path = os.path.join(repo_root, map_record["map_file"])
        if not os.path.isfile(path) or sha256_file(path) != map_record.get("map_file_sha256"):
            errors.append(f"Map file missing or sha256 mismatch: {path}")

    configs = manifest.get("configs", {})
    for rel_path in CONFIG_FILES:
        key = os.path.splitext(os.path.basename(rel_path))[0]
        rec = configs.get(key)
        if not rec:
            errors.append(f"Missing config record: {key}")
            continue
        abs_path = os.path.join(repo_root, rec.get("path", rel_path))
        if not os.path.isfile(abs_path):
            errors.append(f"Config file missing: {abs_path}")
        elif sha256_file(abs_path) != rec.get("sha256"):
            errors.append(f"Config sha256 mismatch: {rec.get('path')}")

    key_files = manifest.get("key_files", {})
    for rel_path in KEY_FILES:
        expected_hash = key_files.get(rel_path)
        if not expected_hash:
            errors.append(f"Missing key_files hash: {rel_path}")
            continue
        abs_path = os.path.join(repo_root, rel_path)
        if not os.path.isfile(abs_path):
            errors.append(f"Key file missing: {abs_path}")
        elif sha256_file(abs_path) != expected_hash:
            errors.append(f"Key file sha256 mismatch: {rel_path}")

    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and verify a Step 1 baseline run manifest.")
    parser.add_argument("--repo-root", default=default_repo_root(), help="Path to git repository root")
    parser.add_argument("--output", default="", help="Output JSON manifest path")
    parser.add_argument("--map-mode", default="known_empty_grid", help="Map mode label")
    parser.add_argument("--map-file", default="", help="Optional saved map YAML path")
    parser.add_argument("--rate", type=float, default=1.0, help="Scenario runner sim rate")
    parser.add_argument("--perception", action="store_true", default=True, help="Perception enabled")
    parser.add_argument("--no-perception", action="store_false", dest="perception")
    parser.add_argument("--slam", action="store_true", default=False, help="Live SLAM mode")
    parser.add_argument("--scan-seed", type=int, default=0, help="Scan noise base seed")
    parser.add_argument(
        "--verify",
        nargs="?",
        const="__OUTPUT__",
        default="",
        help="Verify the written manifest (or a specified manifest JSON file)",
    )
    args = parser.parse_args(argv)

    if args.output:
        manifest = build_run_manifest(
            repo_root=args.repo_root,
            launch_overrides={
                "perception": args.perception,
                "map_file": args.map_file,
            },
            map_mode="slam" if args.slam else args.map_mode,
            map_file=args.map_file,
            run_options={
                "rate": args.rate,
                "perception": args.perception,
                "slam": args.slam,
                "scan_seed": args.scan_seed,
                "parallel": 1,
            },
        )
        write_run_manifest(args.output, manifest)
        print(f"Wrote manifest: {args.output}")
        print(
            f"Revision: {manifest['git']['short_commit']} "
            f"(branch={manifest['git']['branch']}, dirty={manifest['git']['dirty']}, "
            f"command_path_preserved={manifest['launch']['command_path_preserved']})"
        )

    if args.verify:
        target = args.output if args.verify == "__OUTPUT__" else args.verify
        if not target:
            parser.error("--verify requires --output or an explicit manifest path")
        with open(target, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        errors = verify_manifest(loaded, args.repo_root)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"Manifest verified OK: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
