"""Contexto de análise compartilhado entre exportação, gráficos e relatório."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from chainbench.analysis import metrics
from chainbench.analysis.metrics import Interaction, Summary
from chainbench.analysis.projection import Device, Projection, project
from chainbench.domain import StageRecord


@dataclass(frozen=True)
class AnalysisContext:
    """Agregados calculados uma única vez a partir dos registros."""

    interactions: tuple[Interaction, ...]
    summaries: tuple[Summary, ...]
    projections: tuple[Projection, ...]


def analyze(
    records: Sequence[StageRecord], devices: Sequence[Device], budget_s: float
) -> AnalysisContext:
    """Agrupa interações uma vez e deriva resumos e projeções."""
    items = tuple(metrics.interactions(records))
    return AnalysisContext(
        interactions=items,
        summaries=tuple(metrics.summarize_interactions(items)),
        projections=tuple(project(records, devices, budget_s)),
    )
