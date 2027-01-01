"""Resultado agregado de uma execução do cenário."""

from __future__ import annotations

from dataclasses import dataclass

from chainbench.domain import StageRecord


@dataclass(frozen=True)
class RunResult:
    """Registros dos pipelines concluídos e falhas por pipeline."""

    records: list[StageRecord]
    failures: dict[str, str]
