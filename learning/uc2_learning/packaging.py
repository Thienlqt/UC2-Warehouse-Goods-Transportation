"""Build and verify clean, portable archives for Colab, Kaggle, and offline jobs (Step 7)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import tarfile

FORBIDDEN_SUBSTRINGS = (
    "UnityProject",
    "catkin_ws",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "/runs/",
    "credentials",
    ".env",
)

FORBIDDEN_EXTENSIONS = (".onnx", ".pt", ".pth", ".mp4", ".bag", ".pyc", ".pyo", ".so")


def default_learning_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_forbidden(rel_path):
    norm = "/" + rel_path.replace(os.sep, "/").lstrip("/")
    if any(tok in norm for tok in FORBIDDEN_SUBSTRINGS):
        return True
    if norm.lower().endswith(FORBIDDEN_EXTENSIONS):
        return True
    return False


def collect_bundle_files(learning_dir):
    """Collect relative paths (sorted) inside learning_dir eligible for the portable archive."""
    learning_dir = os.path.abspath(learning_dir)
    selected = []

    for name in ("pyproject.toml", "train.py", "build_kaggle.py"):
        if os.path.isfile(os.path.join(learning_dir, name)):
            selected.append(name)

    include_dirs = (
        ("uc2_learning", (".py",)),
        ("configs", (".yaml", ".yml", ".txt")),
        ("fixtures", (".json",)),
        ("notebooks", (".ipynb",)),
        ("tests", (".py",)),
    )
    for subdir, exts in include_dirs:
        base = os.path.join(learning_dir, subdir)
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".venv"))
            for fname in sorted(files):
                if not fname.endswith(exts) and not (root == base and subdir == "configs" and fname == "unity_motor.json"):
                    continue
                abs_p = os.path.join(root, fname)
                rel_p = os.path.relpath(abs_p, learning_dir).replace(os.sep, "/")
                if not _is_forbidden(rel_p):
                    selected.append(rel_p)

    return sorted(set(selected))


def build_archive(learning_dir, output_path):
    """Create a .tar.gz archive with code, configs, fixtures, notebooks, and bundle_manifest.json."""
    learning_dir = os.path.abspath(learning_dir)
    output_path = os.path.abspath(output_path)
    rel_files = collect_bundle_files(learning_dir)
    if not rel_files:
        raise RuntimeError(f"No bundle files found under {learning_dir}")

    file_records = {}
    total_bytes = 0
    for rel_p in rel_files:
        abs_p = os.path.join(learning_dir, rel_p)
        size = os.path.getsize(abs_p)
        total_bytes += size
        file_records[rel_p] = {
            "sha256": sha256_file(abs_p),
            "bytes": size,
        }

    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(file_records),
        "total_bytes": total_bytes,
        "files": file_records,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with tarfile.open(output_path, "w:gz") as tar:
        for rel_p in rel_files:
            tar.add(os.path.join(learning_dir, rel_p), arcname=rel_p)
        info = tarfile.TarInfo(name="bundle_manifest.json")
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))

    return {
        "archive_path": output_path,
        "archive_sha256": sha256_file(output_path),
        "archive_bytes": os.path.getsize(output_path),
        "file_count": len(file_records),
        "total_uncompressed_bytes": total_bytes,
    }


def verify_archive(archive_path):
    """Verify every member of a portable bundle archive against bundle_manifest.json and exclusions."""
    archive_path = os.path.abspath(archive_path)
    with tarfile.open(archive_path, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        for name in members:
            if name != "bundle_manifest.json" and _is_forbidden(name):
                raise ValueError(f"Forbidden entry present in archive: {name}")
        if "bundle_manifest.json" not in members:
            raise ValueError("Archive missing bundle_manifest.json")
        manifest_raw = tar.extractfile(members["bundle_manifest.json"]).read()
        manifest = json.loads(manifest_raw.decode("utf-8"))
        expected_files = manifest.get("files", {})
        if set(expected_files.keys()) != (set(members.keys()) - {"bundle_manifest.json"}):
            raise ValueError("Archive file set does not match bundle_manifest.json")
        for rel_p, rec in expected_files.items():
            data = tar.extractfile(members[rel_p]).read()
            if sha256_bytes(data) != rec["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {rel_p} inside {archive_path}")

    return {
        "archive_path": archive_path,
        "archive_sha256": sha256_file(archive_path),
        "file_count": len(expected_files),
        "verified": True,
    }


def verify_extracted_bundle(root_dir):
    """Verify file hashes against bundle_manifest.json if present in an extracted directory."""
    root_dir = os.path.abspath(root_dir)
    manifest_path = os.path.join(root_dir, "bundle_manifest.json")
    if not os.path.isfile(manifest_path):
        return []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    errors = []
    for rel_p, rec in (manifest.get("files") or {}).items():
        abs_p = os.path.join(root_dir, rel_p)
        if not os.path.isfile(abs_p):
            errors.append(f"Missing bundle file: {rel_p}")
        elif sha256_file(abs_p) != rec.get("sha256"):
            errors.append(f"Bundle SHA-256 mismatch: {rel_p}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and verify a portable uc2_learning archive.")
    parser.add_argument("--learning-dir", default=default_learning_root(), help="Path to learning/")
    parser.add_argument("--output", required=True, help="Output .tar.gz path")
    parser.add_argument("--verify", action="store_true", help="Verify archive contents after creation")
    args = parser.parse_args(argv)

    build_summary = build_archive(args.learning_dir, args.output)
    print(json.dumps(build_summary, indent=2, sort_keys=True))
    if args.verify:
        ver_summary = verify_archive(args.output)
        print(json.dumps(ver_summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
