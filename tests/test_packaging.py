"""Empacotamento: dados no wheel, versão em fonte única e `uv build`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata, resources
from pathlib import Path

import pytest

import chainbench

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "dataset_en.csv",
    "dataset_pt.csv",
    "devices.toml",
    "models.toml",
    "scenario_en.toml",
    "scenario_pt.toml",
}


def test_version_is_single_source() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert chainbench.__version__ == project["project"]["version"]
    assert chainbench.__version__ == metadata.version("chainbench")


def test_release_versions_and_lock_are_synchronized() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / ".release-please-manifest.json").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "release-please-config.json").read_text())
    version = project["project"]["version"]
    packages = {package["name"]: package for package in lock["package"]}
    assert manifest["."] == version
    assert packages["chainbench"]["version"] == version
    assert {
        "type": "toml",
        "path": "uv.lock",
        "jsonpath": "$.package[?(@.name.value=='chainbench')].version",
    } in config["packages"]["."]["extra-files"]


def test_data_resources_are_available() -> None:
    data = resources.files("chainbench") / "data"
    assert {entry.name for entry in data.iterdir()} >= DATA_FILES


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv não está disponível")
def test_uv_build_wheel_contains_data_and_entrypoint(tmp_path: Path) -> None:
    result = subprocess.run(
        ["uv", "build", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    wheels = list(tmp_path.glob("chainbench-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        assert {f"chainbench/data/{name}" for name in DATA_FILES} <= names
        entry_points = next(name for name in names if name.endswith("entry_points.txt"))
        assert "chainbench = chainbench.presentation.cli:main" in wheel.read(entry_points).decode()
        metadata_name = next(name for name in names if name.endswith("/METADATA"))
        assert f"Version: {chainbench.__version__}" in wheel.read(metadata_name).decode()
