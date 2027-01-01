from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from chainbench.analysis import metrics
from chainbench.analysis.context import analyze
from chainbench.analysis.metrics import Interaction
from chainbench.analysis.projection import Device, load_devices, project
from chainbench.application.runner import build_records
from chainbench.domain import Sample, Scenario, StageRecord, StageResult, Task, Workload
from chainbench.domain.errors import ChainbenchError
from chainbench.presentation import plots
from chainbench.presentation.report import recommend


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [("Turn it on.", "turn it on", 0), ("a b c d", "a x c", 0.5), ("", "", 0), ("", "a", 1)],
)
def test_word_error_rate(reference: str, hypothesis: str, expected: float) -> None:
    assert metrics.word_error_rate(reference, hypothesis) == expected


def test_percentile_interpolates() -> None:
    assert metrics.percentile([4, 1, 3, 2], 0.5) == 2.5


def test_build_records_output_semantics_in_single_pass(scenario: Scenario) -> None:
    sample = Sample("1", "stop now", "stop")
    results = [
        StageResult(Task.STT, Workload(1, output_tokens=2), text=""),
        StageResult(Task.NLU, Workload(input_tokens=10), text="ignorado", intent="stop"),
        StageResult(Task.TTS, Workload(1), text=""),
    ]

    class CountingResults(list[StageResult]):
        iterations = 0

        def __iter__(self) -> Any:
            CountingResults.iterations += 1
            return super().__iter__()

    counted = CountingResults(results)
    stt, nlu, tts = build_records(scenario, scenario.pipelines[0], sample, 0, counted)
    assert CountingResults.iterations == 1
    assert stt.output == "" and stt.wer == 1.0
    assert nlu.output == "stop" and nlu.intent_ok is True
    assert tts.output == "" and tts.intent_ok is None


def test_analysis_computes_interactions_once(
    records: list[StageRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    original = metrics.interactions

    def counting(records: list[StageRecord] | tuple[StageRecord, ...]) -> list[Interaction]:
        nonlocal calls
        calls += 1
        return original(records)

    monkeypatch.setattr(metrics, "interactions", counting)
    context = analyze(records, load_devices(), 2.0)
    assert calls == 1
    assert len(context.interactions) == 18
    assert len(context.summaries) == 3
    assert len(context.projections) == len(load_devices()) * 3


def test_project_empty_records() -> None:
    assert project([], load_devices(), 1.0) == []


def test_charts_use_shared_interactions(records: list[StageRecord]) -> None:
    interactions = [
        Interaction(
            "p", "s", 0, 2.0, 0.1, 0.0, 0.5, None, None, None, None, None, None, None, None
        ),
        Interaction(
            "p", "s", 1, 4.0, 0.1, 0.0, 0.5, None, None, None, None, None, None, None, None
        ),
    ]
    data = plots.PlotData([], interactions, [], [], [], {}, "none", 1.0)
    assert plots.GflopsBox().values(data, "p") == [2.0, 4.0]


def test_quality_comes_from_backend_output(scenario: Scenario) -> None:
    sample = Sample("1", "stop now", "stop")
    results = [
        StageResult(Task.STT, Workload(1, output_tokens=2), text="stop how"),
        StageResult(Task.NLU, Workload(input_tokens=10), intent="chat"),
        StageResult(Task.TTS, Workload(1), text="ok"),
    ]
    stt, nlu, _ = build_records(scenario, scenario.pipelines[0], sample, 0, results)
    assert stt.wer == 0.5
    assert nlu.intent_ok is False


def test_summary_without_measurements(records: list[StageRecord]) -> None:
    summaries = metrics.summarize(records)
    assert len(summaries) == 3
    assert summaries[0].interactions == 6
    assert summaries[0].wall_s_median is None
    assert summaries[0].intent_accuracy is None


def test_summary_with_measurements(measured: list[StageRecord]) -> None:
    summary = metrics.summarize(measured)[0]
    assert summary.wall_s_median == pytest.approx(0.3)
    assert summary.cpu_s_median == pytest.approx(0.6)
    assert summary.peak_rss_mb == 100
    assert summary.intent_accuracy == 1


def test_projection_and_recommendation(
    records: list[StageRecord], measured: list[StageRecord]
) -> None:
    devices = load_devices()
    projections = project(records, devices, 2.0)
    assert len(projections) == len(devices) * 3
    by_key = {(p.device, p.pipeline): p for p in projections}
    slow, fast = (
        by_key["nano-4gb", "chain-distilled"],
        by_key["agx-orin-64gb", "chain-distilled"],
    )
    assert slow.median_s > fast.median_s
    agx = devices[-1]
    summaries = metrics.summarize(records)
    assert "qualidade não medida" in recommend(agx, summaries, projections)
    scored = [
        replace(s, intent_accuracy=1.0 if s.pipeline == "large-stream-14" else 0.5)
        for s in metrics.summarize(measured)
    ]
    assert "large-stream-14" in recommend(agx, scored, projections)


def test_nothing_viable(records: list[StageRecord]) -> None:
    devices = load_devices()
    projections = project(records, devices, 1e-9)
    assert recommend(devices[0], metrics.summarize(records), projections).startswith("nenhum")


def test_invalid_device_profile(tmp_path: Path) -> None:
    path = tmp_path / "d.toml"
    path.write_text('[x]\nname = "x"\n')
    with pytest.raises(ChainbenchError):
        load_devices(path)


def test_device_requires_positive_fields() -> None:
    device = Device("x", "x", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, True)
    for field in (
        "memory_gb",
        "usable_memory_gb",
        "tflops_fp16",
        "bandwidth_gbs",
        "disk_gbs",
        "compute_efficiency",
        "bandwidth_efficiency",
    ):
        with pytest.raises(ChainbenchError, match="não positivos"):
            replace(device, **cast(Any, {field: 0.0}))
