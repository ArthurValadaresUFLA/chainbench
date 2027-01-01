"""Backends de execução e sua fábrica."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chainbench.backends.analytic import AnalyticBackend
from chainbench.backends.base import Backend
from chainbench.domain.errors import ChainbenchError

BACKENDS = ("analytic", "hf")


@dataclass(frozen=True)
class BackendConfig:
    """Configuração serializável (pode ser enviada a um subprocesso)."""

    name: str = "analytic"
    models_dir: Path = Path("models")
    device: str = "auto"
    count_flops: bool = True

    def create(self) -> Backend:
        """Factory Method: instancia o backend escolhido."""
        if self.name == "analytic":
            return AnalyticBackend()
        if self.name == "hf":
            from chainbench.backends.huggingface import HuggingFaceBackend

            return HuggingFaceBackend(self.models_dir, self.device, self.count_flops)
        raise ChainbenchError(f"backend desconhecido: {self.name}")
