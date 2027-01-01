"""Backends de execução e sua fábrica."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from chainbench.backends.analytic import AnalyticBackend
from chainbench.backends.base import Backend
from chainbench.domain.errors import ChainbenchError


@dataclass(frozen=True)
class BackendConfig:
    """Configuração serializável (pode ser enviada a um subprocesso)."""

    name: str = "analytic"
    models_dir: Path = Path("models")
    device: str = "auto"
    count_flops: bool = True

    def create(self) -> Backend:
        """Factory Method: instancia o backend escolhido."""
        try:
            factory = BACKEND_FACTORIES[self.name]
        except KeyError as error:
            raise ChainbenchError(f"backend desconhecido: {self.name}") from error
        return factory(self)


def _create_analytic(config: BackendConfig) -> Backend:
    return AnalyticBackend()


def _create_hf(config: BackendConfig) -> Backend:
    from chainbench.backends.huggingface import HuggingFaceBackend

    return HuggingFaceBackend(config.models_dir, config.device, config.count_flops)


BACKEND_FACTORIES: dict[str, Callable[[BackendConfig], Backend]] = {
    "analytic": _create_analytic,
    "hf": _create_hf,
}
BACKENDS = tuple(BACKEND_FACTORIES)
