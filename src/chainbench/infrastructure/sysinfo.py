"""Especificações do dispositivo hospedeiro (com ou sem GPU)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import psutil

PACKAGES = (
    "chainbench",
    "click",
    "rich",
    "torch",
    "transformers",
    "accelerate",
    "numpy",
    "matplotlib",
)


def _first_match(path: Path, prefix: str) -> str | None:
    try:
        for line in path.read_text().splitlines():
            if line.lower().startswith(prefix):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def cpu_model(path: Path = Path("/proc/cpuinfo")) -> str:
    """Nome do processador."""
    return _first_match(path, "model name") or platform.processor() or platform.machine()


def board_model(path: Path = Path("/proc/device-tree/model")) -> str | None:
    """Modelo da placa (preenchido em Jetson e outros ARM)."""
    try:
        return path.read_text().strip("\x00\n ") or None
    except OSError:
        return None


def gpus() -> list[str]:
    """GPUs NVIDIA visíveis via ``nvidia-smi``; lista vazia se não houver."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def package_versions() -> dict[str, str]:
    """Versões dos pacotes relevantes instalados."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def collect() -> dict[str, object]:
    """Retrato do hospedeiro, serializável em JSON."""
    return {
        "sistema": platform.platform(),
        "arquitetura": platform.machine(),
        "placa": board_model() or "não informado",
        "processador": cpu_model(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "swap_gb": round(psutil.swap_memory().total / 1e9, 2),
        "disco_livre_gb": round(shutil.disk_usage(".").free / 1e9, 2),
        "gpus": gpus() or ["nenhuma GPU detectada por nvidia-smi"],
        "python": platform.python_version(),
        "pacotes": package_versions(),
    }
