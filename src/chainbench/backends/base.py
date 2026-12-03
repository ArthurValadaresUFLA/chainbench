"""Contrato dos backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from chainbench.domain import PipelineSpec, Sample, Scenario, StageResult


class Backend(ABC):
    """Executa um pipeline. Ciclo: ``prepare`` -> ``run_sample``* -> ``close``."""

    @abstractmethod
    def prepare(self, pipeline: PipelineSpec, scenario: Scenario) -> None:
        """Carrega o que for necessário para o pipeline."""

    @abstractmethod
    def run_sample(self, sample: Sample) -> list[StageResult]:
        """Executa STT, NLU e TTS, nessa ordem."""

    def warmup(self, sample: Sample) -> None:
        """Execução descartada antes das medições; por padrão não faz nada."""
        return None

    def close(self) -> None:
        """Libera recursos; por padrão não faz nada."""
        return None
