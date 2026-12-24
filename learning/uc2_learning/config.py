"""Configuration loader, profile merger, and resolved-settings printer (Steps 5–6)."""

from __future__ import annotations

import argparse
import copy
import os
import sys

import yaml

LOCKED_PROFILE_SECTIONS = ("feature_schema", "simulator")


def default_learning_root():
    """Return absolute path to the learning/ directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _resolve_input_file(path, learning_root):
    expanded = os.path.expanduser(os.path.expandvars(str(path)))
    if os.path.isabs(expanded):
        return expanded
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    candidate = os.path.join(learning_root, expanded)
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)
    return os.path.abspath(expanded)


def _resolve_dir(path, learning_root):
    expanded = os.path.expanduser(os.path.expandvars(str(path)))
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.abspath(os.path.join(learning_root, expanded))


def _deep_merge(base, patch):
    merged = copy.deepcopy(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_config(config_path, profile_path=None, overrides=None, learning_root=None):
    """Load base YAML config, merge an optional host profile, apply CLI overrides, and resolve paths."""
    root = os.path.abspath(learning_root or default_learning_root())
    resolved_cfg_path = _resolve_input_file(config_path, root)
    cfg = _load_yaml(resolved_cfg_path)
    cfg.setdefault("profile", "default")
    cfg.setdefault("resume", "auto")
    cfg.setdefault("stages", "all")
    cfg.setdefault("headless", True)

    resolved_profile_path = ""
    if profile_path:
        resolved_profile_path = _resolve_input_file(profile_path, root)
        profile_data = _load_yaml(resolved_profile_path)
        for locked in LOCKED_PROFILE_SECTIONS:
            if locked in profile_data:
                raise ValueError(
                    f"Host profile {resolved_profile_path} must not override locked section {locked!r}; "
                    "feature_schema and simulator settings must remain identical across profiles."
                )
        cfg = _deep_merge(cfg, profile_data)

    for key, val in (overrides or {}).items():
        if val is None:
            continue
        if key == "data":
            cfg.setdefault("paths", {})["data_dir"] = val
        elif key == "output":
            cfg.setdefault("paths", {})["output_dir"] = val
        elif key == "max_wall_seconds":
            cfg.setdefault("budget", {})["max_wall_seconds"] = int(val)
        else:
            cfg[key] = val

    paths = cfg.setdefault("paths", {})
    for path_key in ("data_dir", "output_dir", "persistent_dir"):
        if path_key in paths and paths[path_key]:
            paths[path_key] = _resolve_dir(paths[path_key], root)

    cfg["_meta"] = {
        "learning_root": root,
        "config_path": resolved_cfg_path,
        "profile_path": resolved_profile_path,
    }
    return cfg


def format_resolved_config(cfg):
    """Return a concise human-readable summary of resolved seed, device, and paths."""
    paths = cfg.get("paths", {})
    schema_ver = (cfg.get("feature_schema") or {}).get("version", "")
    lines = [
        f"experiment: {cfg.get('experiment_name', 'unnamed')}",
        f"profile: {cfg.get('profile', 'default')}",
        f"seed: {cfg.get('seed')}",
        f"device: {cfg.get('device')}",
        f"input_dir: {paths.get('data_dir', '')}",
        f"output_dir: {paths.get('output_dir', '')}",
        f"stages: {cfg.get('stages', 'all')}",
        f"resume: {cfg.get('resume', 'auto')}",
        f"headless: {cfg.get('headless', True)}",
        f"feature_schema_version: {schema_ver}",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Resolve and print UC2 learning configuration.")
    parser.add_argument("--config", required=True, help="Path to base YAML config (e.g. configs/smoke.yaml)")
    parser.add_argument("--profile", default="", help="Optional host profile YAML path")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, mps, auto)")
    parser.add_argument("--data", default=None, help="Override input data directory")
    parser.add_argument("--output", default=None, help="Override output run directory")
    parser.add_argument("--stages", default=None, help="Override stage selection")
    parser.add_argument("--resume", default=None, help="Override resume policy")
    args = parser.parse_args(argv)

    cfg = load_config(
        args.config,
        profile_path=args.profile or None,
        overrides={
            "seed": args.seed,
            "device": args.device,
            "data": args.data,
            "output": args.output,
            "stages": args.stages,
            "resume": args.resume,
        },
    )
    print(format_resolved_config(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
