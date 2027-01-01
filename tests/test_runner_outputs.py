from __future__ import annotations

import csv
import json
import queue
from dataclasses import replace
from pathlib import Path

import pytest

from chainbench.application.output import write_outputs
from chainbench.application.progress import NullProgress, ProgressObserver
from chainbench.application.runner import (
    BenchmarkRunner,
    Done,
    Failed,
    RunMessage,
    Tick,
    _child,
    _finish_process,
    run_isolated,
    run_pipeline,
)
from chainbench.backends import BackendConfig
from chainbench.backends.analytic import AnalyticBackend
from chainbench.backends.base import Backend
from chainbench.domain import PipelineSpec, Sample, Scenario, StageRecord, StageResult
from chainbench.domain.errors import ChainbenchError
from chainbench.presentation import plots


def test_analytic_backend_requires_prepare(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError):
        AnalyticBackend().run_sample(scenario.samples[0])


def test_backend_context_manager_closes() -> None:
    class Spy(Backend):
        def __init__(self) -> None:
            self.closed = False

        def prepare(self, pipeline: PipelineSpec, scenario: Scenario) -> None:
            return None

        def run_sample(self, sample: Sample) -> list[StageResult]:
            return []

        def close(self) -> None:
            self.closed = True

    spy = Spy()
    with spy as entered:
        assert entered is spy
        assert not spy.closed
    assert spy.closed


def test_unknown_backend() -> None:
    with pytest.raises(ChainbenchError):
        BackendConfig("onnx").create()


def test_analytic_backend_reports_missing_workload(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chainbench.backends.analytic.WORKLOADS", {})
    with pytest.raises(ChainbenchError, match="workload"):
        AnalyticBackend().prepare(scenario.pipelines[0], scenario)


def test_runner_reports_progress(scenario: Scenario) -> None:
    observer = NullProgress()
    result = BenchmarkRunner(BackendConfig(), observer=observer).run(scenario)
    assert len(observer.labels) == 3 * 3 * 2
    assert len(result.records) == len(observer.labels) * 3
    assert result.failures == {}


def test_isolated_run_matches_in_process(scenario: Scenario) -> None:
    observer = NullProgress()
    isolated = run_isolated(BackendConfig(), scenario, scenario.pipelines[0], observer)
    local = BenchmarkRunner(BackendConfig()).run(
        replace(scenario, pipelines=scenario.pipelines[:1])
    )
    assert isolated == local.records
    assert len(observer.labels) == 6


def test_isolated_errors_are_propagated(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError, match="backend desconhecido"):
        run_isolated(BackendConfig("nope"), scenario, scenario.pipelines[0], NullProgress())


def test_child_process_messages(scenario: Scenario, monkeypatch: pytest.MonkeyPatch) -> None:
    channel: queue.Queue[RunMessage] = queue.Queue()
    _child(channel, BackendConfig(), scenario, scenario.pipelines[0])
    messages = [channel.get() for _ in range(channel.qsize())]
    assert len(messages) == 7
    assert all(isinstance(message, Tick) for message in messages[:6])
    assert isinstance(messages[-1], Done)

    def boom(*args: object, **kwargs: object) -> list[StageRecord]:
        raise ChainbenchError("falha no filho")

    monkeypatch.setattr("chainbench.application.runner.run_pipeline", boom)
    _child(channel, BackendConfig(), scenario, scenario.pipelines[0])
    failed = channel.get()
    assert isinstance(failed, Failed) and failed.message == "falha no filho"


def test_all_pipelines_failing_raises(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError, match="nenhum pipeline") as error:
        BenchmarkRunner(BackendConfig("nope")).run(scenario)
    assert "chain-distilled" in str(error.value)


def test_runner_keeps_partial_failures(scenario: Scenario, monkeypatch: pytest.MonkeyPatch) -> None:
    def flaky(
        config: BackendConfig,
        target: Scenario,
        pipeline: PipelineSpec,
        observer: ProgressObserver,
    ) -> list[StageRecord]:
        if pipeline.name == "chain-distilled":
            raise ChainbenchError("explodiu")
        return run_pipeline(config, target, pipeline, observer)

    monkeypatch.setattr("chainbench.application.runner.run_pipeline", flaky)
    result = BenchmarkRunner(BackendConfig()).run(scenario)
    assert set(result.failures) == {"chain-distilled"}
    assert result.failures["chain-distilled"] == "explodiu"
    assert result.records


def test_finish_process_terminates_then_kills() -> None:
    class FakeProcess:
        def __init__(self) -> None:
            self.calls: list[tuple[str, object]] = []
            self.stage = 0

        def join(self, timeout: float | None = None) -> None:
            self.calls.append(("join", timeout))

        def is_alive(self) -> bool:
            return self.stage < 2

        def terminate(self) -> None:
            self.calls.append(("terminate", None))
            self.stage += 1

        def kill(self) -> None:
            self.calls.append(("kill", None))
            self.stage += 1

    process = FakeProcess()
    _finish_process(process)
    assert process.calls == [
        ("join", 30),
        ("terminate", None),
        ("join", 5),
        ("kill", None),
        ("join", None),
    ]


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
    data = plots.PlotData(records, [], [], [], [], {}, "none", 1.0)
    assert plots.LatencyBox().values(data, "chain-distilled") == []


def test_render_all_handles_empty_data(tmp_path: Path) -> None:
    data = plots.PlotData([], [], [], [], [], {}, "none", 1.0)
    assert plots.render_all(data, tmp_path / "charts") == []


def test_render_all_skips_charts_without_data(
    scenario: Scenario, records: list[StageRecord], tmp_path: Path
) -> None:
    data = plots.PlotData(
        records,
        [],
        [],
        [],
        [],
        scenario.models,
        scenario.reference_device,
        scenario.latency_budget_s,
    )
    assert plots.render_all(data, tmp_path / "charts") == []


class _FakeQueue:
    def __init__(self, messages: list[object]) -> None:
        self.messages = messages
        self.closed = False

    def get(self, timeout: float) -> object:
        if self.messages:
            return self.messages.pop(0)
        raise queue.Empty

    def empty(self) -> bool:
        return not self.messages

    def close(self) -> None:
        self.closed = True

    def join_thread(self) -> None:
        return None


class _FakeProcess:
    def __init__(self, exitcode: int = 137) -> None:
        self.exitcode = exitcode
        self.closed = False

    def start(self) -> None:
        return None

    def is_alive(self) -> bool:
        return False

    def join(self, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _fake_context(
    messages: list[object], exitcode: int = 137
) -> tuple[object, _FakeQueue, _FakeProcess]:
    channel = _FakeQueue(messages)
    process = _FakeProcess(exitcode)

    class Context:
        def Queue(self) -> _FakeQueue:
            return channel

        def Process(self, target: object, args: tuple[object, ...]) -> _FakeProcess:
            return process

    return Context(), channel, process


def test_isolated_dead_process_reports_exit_code(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, channel, process = _fake_context([])
    monkeypatch.setattr(
        "chainbench.application.runner.multiprocessing.get_context", lambda name: context
    )
    with pytest.raises(ChainbenchError, match=r"processo encerrado.*137"):
        run_isolated(BackendConfig(), scenario, scenario.pipelines[0], NullProgress())
    assert channel.closed and process.closed


def test_isolated_unexpected_message(scenario: Scenario, monkeypatch: pytest.MonkeyPatch) -> None:
    context, channel, process = _fake_context([object()])
    monkeypatch.setattr(
        "chainbench.application.runner.multiprocessing.get_context", lambda name: context
    )
    with pytest.raises(ChainbenchError, match="mensagem inesperada"):
        run_isolated(BackendConfig(), scenario, scenario.pipelines[0], NullProgress())
    assert channel.closed and process.closed
