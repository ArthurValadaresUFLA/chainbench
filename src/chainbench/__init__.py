"""chainbench: cadeia de modelos pequenos vs. modelo maior com carga dinâmica."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("chainbench")
except PackageNotFoundError:  # pragma: no cover - execução direta da árvore sem instalar
    __version__ = "0+unknown"
