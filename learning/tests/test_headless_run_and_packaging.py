"""Tests for Step 7 headless runner, portable packaging, and notebook execution."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from uc2_learning.config import default_learning_root
from uc2_learning.packaging import build_archive, verify_archive


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Headless ML runner requires Python >= 3.10")
def test_headless_smoke_command_and_failure_diagnostics(tmp_path):
    root = Path(default_learning_root())
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run_ok"
    data_dir.mkdir()

    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["MPLBACKEND"] = "Agg"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "uc2_learning.run",
            "--config",
            "configs/smoke.yaml",
            "--stages",
            "all",
            "--headless",
            "--device",
            "cpu",
            "--data",
            str(data_dir),
            "--output",
            str(run_dir),
            "--resume",
            "auto",
        ],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (run_dir / "progress.jsonl").is_file()
    assert (run_dir / "episodes.csv").is_file()

    cfg_rep = json.loads((run_dir / "config_report.json").read_text(encoding="utf-8"))
    comp = json.loads((run_dir / "completion_manifest.json").read_text(encoding="utf-8"))
    assert cfg_rep["baseline_label"] == "Python approximation"
    assert cfg_rep["display_env"]["DISPLAY"] is None
    assert cfg_rep["display_env"]["WAYLAND_DISPLAY"] is None
    assert cfg_rep["display_env"]["MPLBACKEND"] == "Agg"
    assert comp["status"] == "completed"
    assert comp["stage_statuses"]["config"] == "completed"
    assert "config_report.json" in comp["artifacts"]

    # Explicit unimplemented stage must fail nonzero and write failure_diagnostics.json
    bad_dir = tmp_path / "run_fail"
    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "uc2_learning.run",
            "--config",
            "configs/smoke.yaml",
            "--stages",
            "ppo",
            "--headless",
            "--device",
            "cpu",
            "--data",
            str(data_dir),
            "--output",
            str(bad_dir),
        ],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert fail_proc.returncode != 0
    diag = json.loads((bad_dir / "failure_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["status"] == "failed"


def test_build_and_verify_portable_archive(tmp_path):
    root = Path(default_learning_root())
    archive_path = tmp_path / "uc2_bundle.tar.gz"
    summary = build_archive(str(root), str(archive_path))
    assert summary["file_count"] > 10
    verified = verify_archive(str(archive_path))
    assert verified["verified"] is True


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Notebook execution test requires Python >= 3.10 + nbformat")
def test_colab_and_kaggle_notebooks_execute_headlessly(tmp_path):
    import nbformat

    root = Path(default_learning_root())
    archive_path = tmp_path / "uc2_bundle.tar.gz"
    build_archive(str(root), str(archive_path))

    for nb_name, profile_rel in (
        ("colab.ipynb", "configs/profiles/colab.yaml"),
        ("kaggle.ipynb", "configs/profiles/kaggle.yaml"),
    ):
        nb_path = root / "notebooks" / nb_name
        nb = nbformat.read(str(nb_path), as_version=4)
        nbformat.validate(nb)

        work_dir = tmp_path / f"work_{nb_path.stem}"
        data_dir = tmp_path / f"data_{nb_path.stem}"
        run_dir = tmp_path / f"run_{nb_path.stem}"
        data_dir.mkdir(parents=True, exist_ok=True)

        env_backup = os.environ.copy()
        cwd_backup = os.getcwd()
        try:
            os.environ["UC2_WORK_DIR"] = str(work_dir)
            os.environ["UC2_DATA_DIR"] = str(data_dir)
            os.environ["UC2_RUN_DIR"] = str(run_dir)
            os.environ["UC2_BUNDLE_PATH"] = str(archive_path)
            os.environ["UC2_PROFILE"] = profile_rel
            os.environ["UC2_CONFIG"] = "configs/smoke.yaml"
            os.environ["UC2_STAGES"] = "all"
            os.environ["UC2_DEVICE"] = "cpu"
            os.environ["UC2_MOUNT_DRIVE"] = "0"
            ns = {}
            for cell in nb.cells:
                if cell.cell_type == "code":
                    exec(compile(cell.source, f"{nb_name}:{cell.id}", "exec"), ns)
        finally:
            os.chdir(cwd_backup)
            os.environ.clear()
            os.environ.update(env_backup)

        assert (run_dir / "config_report.json").is_file()
        comp = json.loads((run_dir / "completion_manifest.json").read_text(encoding="utf-8"))
        assert comp["status"] == "completed"
