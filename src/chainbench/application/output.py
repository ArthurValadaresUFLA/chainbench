"""Serviço de geração das saídas da execução (CSVs, gráficos e relatório)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from chainbench.analysis.metrics import Summary, summarize
from chainbench.analysis.projection import load_devices, project
from chainbench.domain import Scenario, StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure import export, sysinfo
from chainbench.presentation import plots, report


def write_outputs(
    out: Path,
    scenario: Scenario,
    backend: str,
    records: Sequence[StageRecord],
    failures: dict[str, str],
    devices_file: Path | None,
) -> list[Summary]:
    """Gera CSVs, contexto, gráficos e relatório."""
    devices = load_devices(devices_file) if devices_file else load_devices()
    if scenario.reference_device not in {d.key for d in devices}:
        raise ChainbenchError(f"dispositivo de referência ausente: {scenario.reference_device}")
    summaries = summarize(records)
    projections = project(records, devices, scenario.latency_budget_s)
    host = sysinfo.collect()
    context = export.build_context(scenario, backend, host, devices, failures)
    export.export_all(out, scenario, records, summaries, projections, context)
    data = plots.PlotData(
        records,
        summaries,
        projections,
        devices,
        scenario.models,
        scenario.reference_device,
        scenario.latency_budget_s,
    )
    charts = plots.render_all(data, out / "charts")
    report.write_report(
        out, scenario, backend, host, summaries, projections, devices, charts, failures
    )
    return summaries
