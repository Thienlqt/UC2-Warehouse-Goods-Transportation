"""Accelerator detection, device resolution, and FP32 tensor self-tests (Step 6)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import shutil
import subprocess
import sys
import time


def _nvidia_smi_summary():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    res = subprocess.run(
        [
            exe,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    gpus = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append(
                {
                    "name": parts[0],
                    "vram_mb": int(float(parts[1])),
                    "driver_version": parts[2],
                }
            )
    return gpus


def detect_accelerators():
    """Probe CPU, CUDA, and Apple MPS availability."""
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    cuda_devices = []
    if cuda_avail:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            cuda_devices.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_mb": int(props.total_memory // (1024 * 1024)),
                }
            )
    mps_backend = getattr(torch.backends, "mps", None)
    mps_avail = bool(mps_backend is not None and mps_backend.is_available())
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": cuda_avail,
        "cuda_devices": cuda_devices,
        "mps_available": mps_avail,
        "nvidia_smi": _nvidia_smi_summary(),
    }


def resolve_device(requested="auto", fallback="cpu", strict=False):
    """Resolve requested device ('cpu', 'cuda', 'mps', 'auto') with safe fallback."""
    import torch

    req = str(requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu", False, "explicit_cpu"
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda", False, "auto_selected_cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps", False, "auto_selected_mps"
        return "cpu", False, "auto_selected_cpu"
    if req == "cuda" or req.startswith("cuda:"):
        if torch.cuda.is_available():
            return req, False, "explicit_cuda"
        if strict:
            raise RuntimeError(f"Requested device {requested!r} is unavailable")
        return fallback, True, "cuda_unavailable_fallback"
    if req == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps", False, "explicit_mps"
        if strict:
            raise RuntimeError(f"Requested device {requested!r} is unavailable")
        return fallback, True, "mps_unavailable_fallback"
    raise ValueError(f"Unsupported device specification: {requested!r}")


def _small_workload(device_obj):
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    x = torch.randn(8, 10, 16, dtype=torch.float32).to(device_obj)
    w = torch.randn(16, 16, dtype=torch.float32).to(device_obj)
    proj = torch.matmul(x, w)
    gru = nn.GRU(input_size=16, hidden_size=32, batch_first=True)
    for param in gru.parameters():
        nn.init.constant_(param, 0.05)
    gru = gru.to(device_obj)
    out, _ = gru(proj)
    return out


def run_tensor_self_test(device_str):
    """Run a deterministic FP32 matmul + GRU forward self-test on device_str."""
    import torch

    device_obj = torch.device(device_str)
    t0 = time.perf_counter()
    out = _small_workload(device_obj)
    if device_obj.type == "cuda":
        torch.cuda.synchronize()
    elif device_obj.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    finite = bool(torch.isfinite(out).all().item())
    cpu_ref = _small_workload(torch.device("cpu"))
    max_diff = float((out.detach().to("cpu") - cpu_ref).abs().max().item())
    passed = finite and max_diff < 1e-4
    return {
        "device": str(device_obj),
        "passed": bool(passed),
        "finite": finite,
        "output_shape": list(out.shape),
        "max_abs_diff_vs_cpu": max_diff,
        "elapsed_ms": elapsed_ms,
    }


def check_all_available_devices():
    """Run self-tests on CPU and every available PyTorch accelerator."""
    info = detect_accelerators()
    tests = {"cpu": run_tensor_self_test("cpu")}
    if info["cuda_available"]:
        tests["cuda"] = run_tensor_self_test("cuda")
    if info["mps_available"]:
        tests["mps"] = run_tensor_self_test("mps")
    all_passed = all(entry["passed"] for entry in tests.values())
    return {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerators": info,
        "self_tests": tests,
        "all_passed": all_passed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect available training devices and run FP32 tensor checks.")
    parser.add_argument("--device", default="auto", help="Requested device (cpu, cuda, mps, auto)")
    parser.add_argument("--strict", action="store_true", help="Fail if requested device is unavailable")
    parser.add_argument("--output", default="", help="Optional path to write JSON device check report")
    args = parser.parse_args(argv)

    resolved, fell_back, reason = resolve_device(args.device, strict=args.strict)
    report = check_all_available_devices()
    report["requested_device"] = args.device
    report["resolved_device"] = resolved
    report["fell_back"] = fell_back
    report["resolution_reason"] = reason

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
