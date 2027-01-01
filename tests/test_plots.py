from __future__ import annotations

from pathlib import Path

import pytest

from chainbench.analysis.context import analyze
from chainbench.analysis.projection import load_devices
from chainbench.domain import Scenario, StageRecord
from chainbench.presentation import plots


def _data(scenario: Scenario, records: list[StageRecord]) -> plots.PlotData:
    devices = load_devices()
    analysis = analyze(records, devices, scenario.latency_budget_s)
    return plots.PlotData(
        records,
        analysis.interactions,
        analysis.summaries,
        analysis.projections,
        devices,
        scenario.models,
        scenario.reference_device,
        scenario.latency_budget_s,
    )


def test_plot_data_and_box_values_directly(scenario: Scenario, measured: list[StageRecord]) -> None:
    data = _data(scenario, measured)
    name = scenario.pipelines[0].name
    expected = [i for i in data.interactions if i.pipeline == name]
    assert data.names == [p.name for p in scenario.pipelines]
    assert plots.GflopsBox().values(data, name) == [i.gflops for i in expected]
    assert plots.WallBox().values(data, name) == pytest.approx([i.wall_s for i in expected])
    assert plots.CpuBox().values(data, name) == pytest.approx([i.cpu_s for i in expected])
    assert plots.RssBox().values(data, name) == [i.peak_rss_mb for i in expected]
    assert plots.DiskReadBox().values(data, name) == [i.disk_read_mb for i in expected]
    reference = next(
        p for p in data.projections if p.pipeline == name and p.device == data.reference_device
    )
    assert plots.LatencyBox().values(data, name) == list(reference.latencies_s)


def test_charts_without_measurements_skip_measured_charts(
    scenario: Scenario, records: list[StageRecord], tmp_path: Path
) -> None:
    data = _data(scenario, records)
    assert not plots.WallBox().available(data)
    assert not plots.AccuracyChart().available(data)
    assert not plots.WerChart().available(data)
    rendered = {path.stem for _, path in plots.render_all(data, tmp_path / "charts")}
    assert "boxplot_latencia_projetada" in rendered
    assert "boxplot_tempo_medido" not in rendered


def test_latency_heatmap_requires_complete_projections(
    scenario: Scenario, records: list[StageRecord]
) -> None:
    data = _data(scenario, records)
    assert plots.LatencyHeatmap().available(data)
    incomplete = plots.PlotData(
        data.records,
        data.interactions,
        data.summaries,
        data.projections[:-1],
        data.devices,
        data.models,
        data.reference_device,
        data.budget_s,
    )
    assert not plots.LatencyHeatmap().available(incomplete)
