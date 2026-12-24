"""Private headless Kaggle setup check. Run with the local Kaggle environment.

From the repository root, set up once with Python 3.12:
    python3.12 -m venv learning/runs/kaggle/cli
    learning/runs/kaggle/cli/bin/pip install kaggle==2.2.6 six
Supply KAGGLE_API_TOKEN or use the Kaggle CLI's saved credentials.
    learning/runs/kaggle/cli/bin/python learning/run_kaggle.py
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import secrets
import time
import zipfile

from build_kaggle import build_notebook

ROOT = Path(__file__).resolve().parent / "runs/kaggle"


def prepare(folder, owner, gpu):
    folder.mkdir(parents=True)
    notebook = folder / "uc2-kaggle.ipynb"
    build_notebook(notebook)
    metadata = {
        "id": f"{owner}/{folder.name}",
        "title": "UC2 Setup " + folder.name.split("-")[-1],
        "code_file": notebook.name,
        "kernel_type": "notebook", "language": "python",
        "is_private": True, "enable_gpu": gpu, "enable_internet": True,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def verify(path, gpu):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("completion_manifest.json"))
        report = json.loads(archive.read("config_report.json"))
        checks = json.loads(archive.read("device_check.json"))
        if (manifest["status"] != "completed" or manifest["stage_statuses"]["config"] != "completed"
                or report["resolved_config"]["profile"] != "kaggle" or not report["headless"]
                or report["display_env"]["MPLBACKEND"] != "Agg" or not checks["all_passed"]
                or not checks["self_tests"]["cpu"]["passed"]):
            raise SystemExit("Kaggle headless checks failed")
        if gpu and (checks["resolved_device"] != "cuda" or not checks["self_tests"]["cuda"]["passed"]):
            raise SystemExit("Requested CUDA check did not pass")
        for name in ("config_report.json", "episodes.csv", "progress.jsonl"):
            if hashlib.sha256(archive.read(name)).hexdigest() != manifest["artifacts"][name]["sha256"]:
                raise SystemExit(f"Checksum mismatch for {name}")
        print(f"Verified headless setup on {checks['resolved_device']} in {path}")


def monitor(api, folder, metadata):
    job = metadata["id"]
    print(f"Resume monitoring with --resume {folder.name}", flush=True)
    previous = None
    while True:
        result = api.kernels_status(job)
        status = result.status.name
        if status != previous:
            print(job, status, flush=True)
            previous = status
        if status == "COMPLETE":
            break
        if status not in {"NEW_SCRIPT", "QUEUED", "RUNNING"}:
            raise SystemExit(result.failure_message or status)
        time.sleep(20)
    files, _ = api.kernels_output(job, str(folder), file_pattern=r"^uc2-setup\.zip$", force=True)
    path = folder / "uc2-setup.zip"
    if str(path) not in files:
        raise SystemExit(f"Missing output for {job}. Check the log in {folder}")
    verify(path, metadata["enable_gpu"])


def main():
    parser = argparse.ArgumentParser(description="Run a private Kaggle setup check")
    parser.add_argument("--gpu", action="store_true", help="Request and verify CUDA")
    parser.add_argument("--dry-run", action="store_true", help="Build only, without contacting Kaggle")
    parser.add_argument("--resume", metavar="SLUG", help="Monitor an existing job without resubmitting")
    args = parser.parse_args()
    if args.resume and (args.gpu or args.dry_run or not re.fullmatch(r"uc2-setup-[0-9a-f]{12}", args.resume)):
        parser.error("Use --resume alone with a previously printed job slug")
    folder = ROOT / (args.resume or "uc2-setup-" + secrets.token_hex(6))
    if args.dry_run:
        prepare(folder, "offline", args.gpu)
        print(f"Built locally in {folder}. Nothing submitted.")
        return

    from kaggle import api
    owner = api.config_values.get("username")
    if not owner:
        raise SystemExit("Kaggle authentication required. No job submitted.")
    if args.resume:
        metadata = json.loads((folder / "kernel-metadata.json").read_text())
        if metadata["id"] != f"{owner}/{folder.name}":
            raise SystemExit("Job does not match the current account")
    else:
        metadata = prepare(folder, owner, args.gpu)
        print("Submitting private job", metadata["id"], flush=True)
        result = api.kernels_push(str(folder))
        if result is None or result.error:
            raise SystemExit(result.error if result else "Kaggle submission failed")
    monitor(api, folder, metadata)


if __name__ == "__main__":
    main()
