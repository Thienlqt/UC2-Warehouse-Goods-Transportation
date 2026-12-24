"""Headless training and evaluation entry point (Step 7)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib
import json
import os
import platform
import shutil
import sys
import time

from uc2_learning.config import format_resolved_config, load_config
from uc2_learning.devices import check_all_available_devices, resolve_device
from uc2_learning.packaging import sha256_file, verify_extracted_bundle

REQUIRED_PACKAGES = (
    "numpy",
    "yaml",
    "gymnasium",
    "torch",
    "stable_baselines3",
    "onnx",
    "onnxruntime",
    "matplotlib",
)


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _package_versions():
    versions = {}
    for mod_name in REQUIRED_PACKAGES:
        mod = importlib.import_module(mod_name)
        versions[mod_name] = getattr(mod, "__version__", "installed")
    return versions


def _append_progress(progress_path, event, payload):
    record = {"timestamp_utc": _utc_now(), "event": event, **payload}
    with open(progress_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


def _init_episodes_csv(csv_path):
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["episode_id", "stage", "seed", "steps", "reward", "goal_reached", "contact"])


def _write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _enforce_headless():
    import tempfile

    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "uc2_mplconfig"))


def _check_disk_space_mb(path):
    target = path if os.path.exists(path) else os.path.dirname(os.path.abspath(path))
    while target and not os.path.exists(target):
        parent = os.path.dirname(target)
        if parent == target:
            break
        target = parent
    usage = shutil.disk_usage(target)
    return round(usage.free / (1024 * 1024), 2)


def run_headless(
    config_path,
    profile_path=None,
    stages="all",
    headless=True,
    device="auto",
    data_dir=None,
    output_dir=None,
    resume="auto",
    seed=None,
    max_wall_seconds=None,
    verify_bundle=True,
):
    """Execute configured stages headlessly with bounded runtime and full diagnostics."""
    t_start = time.monotonic()
    if headless:
        _enforce_headless()

    cfg = load_config(
        config_path,
        profile_path=profile_path,
        overrides={
            "stages": stages,
            "headless": headless,
            "device": device,
            "data": data_dir,
            "output": output_dir,
            "resume": resume,
            "seed": seed,
            "max_wall_seconds": max_wall_seconds,
        },
    )

    out_dir = cfg["paths"]["output_dir"]
    in_dir = cfg["paths"]["data_dir"]
    os.makedirs(out_dir, exist_ok=True)
    progress_path = os.path.join(out_dir, "progress.jsonl")
    episodes_csv_path = os.path.join(out_dir, "episodes.csv")
    config_report_path = os.path.join(out_dir, "config_report.json")
    completion_manifest_path = os.path.join(out_dir, "completion_manifest.json")
    failure_diag_path = os.path.join(out_dir, "failure_diagnostics.json")

    _init_episodes_csv(episodes_csv_path)
    _append_progress(progress_path, "start", {"experiment": cfg.get("experiment_name"), "stages": stages})

    try:
        if cfg.get("render_mode") is not None:
            raise ValueError(f"Headless run requires render_mode=None, got {cfg.get('render_mode')!r}")

        learning_root = cfg["_meta"]["learning_root"]
        if verify_bundle:
            bundle_errors = verify_extracted_bundle(learning_root)
            if bundle_errors:
                raise RuntimeError("Bundle verification failed: " + "; ".join(bundle_errors))

        pkg_versions = _package_versions()
        free_mb = _check_disk_space_mb(out_dir)
        min_mb = float((cfg.get("budget") or {}).get("min_free_disk_mb", 64))
        if free_mb < min_mb:
            raise RuntimeError(f"Insufficient free disk space: {free_mb} MB < {min_mb} MB")

        resolved_device, fell_back, device_reason = resolve_device(
            cfg.get("device", "auto"),
            fallback=cfg.get("fallback_device", "cpu"),
            strict=False,
        )
        cfg["resolved_device"] = resolved_device

        all_stages = list(cfg.get("all_stages") or ["config"])
        enabled_stages = list(cfg.get("enabled_stages") or ["config"])
        requested = all_stages if stages == "all" else [s.strip() for s in stages.split(",") if s.strip()]
        if not requested:
            raise ValueError("No stages selected")

        unknown = [s for s in requested if s not in all_stages]
        if unknown:
            raise ValueError(f"Unknown stage(s): {unknown}")

        if stages != "all":
            unimplemented = [s for s in requested if s not in enabled_stages]
            if unimplemented:
                raise NotImplementedError(
                    f"Requested stage(s) {unimplemented} are not yet implemented in this setup step; "
                    f"enabled_stages={enabled_stages}"
                )

        stage_statuses = {}
        device_report = None
        for st in requested:
            wall_budget = float((cfg.get("budget") or {}).get("max_wall_seconds", 300))
            if (time.monotonic() - t_start) > wall_budget:
                raise TimeoutError(f"Exceeded max_wall_seconds={wall_budget}")
            if st not in enabled_stages:
                stage_statuses[st] = "pending_implementation"
                continue
            if st == "config":
                device_report = check_all_available_devices()
                if not device_report["all_passed"]:
                    raise RuntimeError("Device tensor self-test failed")
                stage_statuses[st] = "completed"
                _append_progress(
                    progress_path,
                    "stage_completed",
                    {"stage": "config", "resolved_device": resolved_device},
                )

        config_report = {
            "schema_version": "1.0",
            "created_utc": _utc_now(),
            "baseline_label": cfg.get("baseline_label", "Python approximation"),
            "headless": bool(headless),
            "display_env": {
                "DISPLAY": os.environ.get("DISPLAY"),
                "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"),
                "MPLBACKEND": os.environ.get("MPLBACKEND"),
            },
            "resolved_config": {k: v for k, v in cfg.items() if k != "_meta"},
            "source_files": cfg["_meta"],
            "runtime": {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "packages": pkg_versions,
                "free_disk_mb": free_mb,
            },
            "device_resolution": {
                "requested": cfg.get("device"),
                "resolved": resolved_device,
                "fell_back": fell_back,
                "reason": device_reason,
            },
            "device_checks": device_report,
            "stage_statuses": stage_statuses,
            "data_dir": in_dir,
            "output_dir": out_dir,
        }
        _write_json(config_report_path, config_report)

        wall_elapsed = round(time.monotonic() - t_start, 3)
        _append_progress(progress_path, "finished", {"wall_seconds": wall_elapsed})

        artifacts = {}
        for name, path in (
            ("config_report.json", config_report_path),
            ("progress.jsonl", progress_path),
            ("episodes.csv", episodes_csv_path),
        ):
            artifacts[name] = {
                "path": path,
                "sha256": sha256_file(path),
                "bytes": os.path.getsize(path),
            }

        completion_manifest = {
            "schema_version": "1.0",
            "status": "completed",
            "created_utc": _utc_now(),
            "wall_seconds": wall_elapsed,
            "experiment_name": cfg.get("experiment_name"),
            "baseline_label": cfg.get("baseline_label", "Python approximation"),
            "resolved_device": resolved_device,
            "stage_statuses": stage_statuses,
            "artifacts": artifacts,
        }
        # Write completion manifest strictly last
        _write_json(completion_manifest_path, completion_manifest)

        print(format_resolved_config(cfg))
        print(f"resolved_device: {resolved_device} ({device_reason})")
        print(f"completion_manifest: {completion_manifest_path}")
        return completion_manifest
    except Exception as exc:
        wall_elapsed = round(time.monotonic() - t_start, 3)
        _append_progress(progress_path, "failed", {"error": str(exc), "wall_seconds": wall_elapsed})
        _write_json(
            failure_diag_path,
            {
                "schema_version": "1.0",
                "status": "failed",
                "created_utc": _utc_now(),
                "wall_seconds": wall_elapsed,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "config_path": config_path,
                "stages": stages,
            },
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run UC2 learning stages headlessly.")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/smoke.yaml)")
    parser.add_argument("--profile", default="", help="Optional host profile YAML path")
    parser.add_argument("--stages", default="all", help="Comma-separated stages or 'all'")
    parser.add_argument("--headless", action="store_true", default=True, help="Unset display vars and use Agg")
    parser.add_argument("--device", default=None, help="Device override (cpu, cuda, mps, auto)")
    parser.add_argument("--data", default=None, help="Input data directory")
    parser.add_argument("--output", default=None, help="Output run directory")
    parser.add_argument("--resume", default="auto", help="Resume policy (auto, never, strict)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--max-wall-seconds", type=int, default=None, help="Wall-clock budget override")
    parser.add_argument("--no-verify-bundle", action="store_true", help="Skip bundle_manifest.json check")
    args = parser.parse_args(argv)

    try:
        run_headless(
            config_path=args.config,
            profile_path=args.profile or None,
            stages=args.stages,
            headless=args.headless,
            device=args.device,
            data_dir=args.data,
            output_dir=args.output,
            resume=args.resume,
            seed=args.seed,
            max_wall_seconds=args.max_wall_seconds,
            verify_bundle=not args.no_verify_bundle,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
