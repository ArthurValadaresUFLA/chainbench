from __future__ import annotations

import csv
import json
import queue
from dataclasses import replace
from pathlib import Path

import pytest

from chainbench.application.output import write_outputs
from chainbench.application.runner import BenchmarkRunner, _child, run_isolated
from chainbench.backends import BackendConfig
from chainbench.backends.analytic import AnalyticBackend
from chainbench.domain import Scenario, StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.presentation import plots
from chainbench.presentation.progress import NullProgress


def test_analytic_backend_requires_prepare(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError):
        AnalyticBackend().run_sample(scenario.samples[0])


def test_unknown_backend() -> None:
    with pytest.raises(ChainbenchError):
        BackendConfig("onnx").create()


def test_runner_reports_progress(scenario: Scenario) -> None:
    observer = NullProgress()
    records = BenchmarkRunner(BackendConfig(), observer=observer).run(scenario)
    assert len(observer.labels) == 3 * 3 * 2
    assert len(records) == len(observer.labels) * 3


def test_isolated_run_matches_in_process(scenario: Scenario) -> None:
    observer = NullProgress()
    isolated = run_isolated(BackendConfig(), scenario, scenario.pipelines[0], observer)
    local = BenchmarkRunner(BackendConfig()).run(
        replace(scenario, pipelines=scenario.pipelines[:1])
    )
    assert isolated == local
    assert len(observer.labels) == 6


def test_isolated_errors_are_propagated(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError, match="backend desconhecido"):
        run_isolated(BackendConfig("nope"), scenario, scenario.pipelines[0], NullProgress())


def test_child_process_messages(scenario: Scenario, monkeypatch: pytest.MonkeyPatch) -> None:
    channel: queue.Queue[tuple[str, object]] = queue.Queue()
    _child(channel, BackendConfig(), scenario, scenario.pipelines[0])
    assert [channel.get()[0] for _ in range(channel.qsize())] == ["tick"] * 6 + ["done"]

    def boom(*args: object, **kwargs: object) -> list[StageRecord]:
        raise ChainbenchError("falha no filho")

    monkeypatch.setattr("chainbench.application.runner.run_pipeline", boom)
    _child(channel, BackendConfig(), scenario, scenario.pipelines[0])
    assert channel.get()[0] == "error"


def test_all_pipelines_failing_raises(scenario: Scenario) -> None:
    runner = BenchmarkRunner(BackendConfig("nope"))
    with pytest.raises(ChainbenchError, match="nenhum pipeline"):
        runner.run(scenario)
    assert len(runner.failures) == 3


def test_outputs_analytic(scenario: Scenario, records: list[StageRecord], out: Path) -> None:
    write_outputs(out, scenario, "analytic", records, {"x": "", "y": "a\nboom"}, None)
    with (out / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(records)
    assert rows[0]["measured_wall_s"] == ""
    context = json.loads((out / "context.json").read_text())
    assert context["falhas"]["y"].endswith("boom")
    report = (out / "report.md").read_text()
    assert "Execução analítica" in report and "boom" in report
    names = {p.stem for p in (out / "charts").glob("*.svg")}
    assert {"boxplot_gflops", "boxplot_latencia_projetada", "mapa_dispositivos"} <= names
    assert "boxplot_tempo_medido" not in names
    assert (out / "dataset.csv").exists()


def test_outputs_with_measurements(
    scenario: Scenario, measured: list[StageRecord], out: Path
) -> None:
    write_outputs(out, scenario, "hf", measured, {}, None)
    names = {p.stem for p in (out / "charts").glob("*.svg")}
    assert names == {chart.name for chart in plots.CHARTS}


def test_reference_device_must_exist(
    scenario: Scenario, records: list[StageRecord], out: Path
) -> None:
    with pytest.raises(ChainbenchError, match="referência"):
        write_outputs(out, replace(scenario, reference_device="tpu"), "analytic", records, {}, None)


def test_latency_box_without_reference_is_empty(records: list[StageRecord]) -> None:
    data = plots.PlotData(records, [], [], [], {}, "none", 1.0)
    assert plots.LatencyBox().values(data, "chain-distilled") == []


def test_render_all_handles_empty_data(tmp_path: Path) -> None:
    data = plots.PlotData([], [], [], [], {}, "none", 1.0)
    assert plots.render_all(data, tmp_path / "charts") == []


def test_render_all_skips_charts_without_data(
    scenario: Scenario, records: list[StageRecord], tmp_path: Path
) -> None:
    data = plots.PlotData(
        records, [], [], [], scenario.models, scenario.reference_device, scenario.latency_budget_s
    )
    assert plots.render_all(data, tmp_path / "charts") == []
