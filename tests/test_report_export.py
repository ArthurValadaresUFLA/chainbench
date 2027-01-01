from __future__ import annotations

from pathlib import Path

import pytest

from chainbench.analysis.context import AnalysisContext, analyze
from chainbench.analysis.metrics import Interaction
from chainbench.analysis.projection import load_devices, project
from chainbench.domain import Scenario, StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.export import RESULT_COLUMNS, build_context, export_all, write_csv
from chainbench.infrastructure.serialization import columns_of, rows_of, to_plain
from chainbench.presentation.report import ReportBuilder


def test_serialization_centralizes_dataclasses_and_enums(scenario: Scenario) -> None:
    pipeline = scenario.pipelines[0]
    plain = to_plain(pipeline)
    assert plain["policy"] == pipeline.policy.value
    model = to_plain(scenario.models[pipeline.stt])
    assert model["task"] == "stt"
    assert to_plain((pipeline,)) == [plain]
    assert rows_of([model], exclude=("task",))[0].get("task") is None
    assert "task" not in columns_of(type(scenario.models[pipeline.stt]), exclude=("task",))


def test_write_csv_empty_requires_explicit_columns(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    with pytest.raises(ChainbenchError, match="colunas"):
        write_csv(path, [])
    write_csv(path, [], ["a", "b"])
    assert path.read_text(encoding="utf-8") == "a,b\n"
    write_csv(path, [{"a": 1, "b": ""}])
    assert path.read_text(encoding="utf-8") == "a,b\n1,\n"


def test_export_all_writes_empty_tables_with_headers(scenario: Scenario, out: Path) -> None:
    empty = AnalysisContext((), (), ())
    paths = export_all(out, scenario, [], empty, {})
    assert len(paths) == 7
    assert (out / "results.csv").read_text(encoding="utf-8").strip() == ",".join(RESULT_COLUMNS)
    assert (out / "models.csv").read_text(encoding="utf-8").splitlines() == [
        ",".join(columns_of(type(next(iter(scenario.models.values())))))
    ]
    assert (out / "interactions.csv").read_text(encoding="utf-8").splitlines() == [
        ",".join(columns_of(Interaction))
    ]
    assert (out / "summary.csv").read_text(encoding="utf-8").startswith("pipeline,interactions")
    assert (out / "projections.csv").read_text(encoding="utf-8").startswith("device,pipeline")


def test_analyze_and_project_edge_cases(scenario: Scenario, records: list[StageRecord]) -> None:
    devices = load_devices()
    analysis = analyze(records, devices, scenario.latency_budget_s)
    assert len(analysis.projections) == len(devices) * len(scenario.pipelines)
    assert project([], devices, 1.0) == []


def test_report_builder_sections(scenario: Scenario, records: list[StageRecord], out: Path) -> None:
    devices = load_devices()
    analysis = analyze(records, devices, scenario.latency_budget_s)
    builder = ReportBuilder(
        out,
        scenario,
        "analytic",
        {"sistema": "Linux"},
        analysis.summaries,
        analysis.projections,
        devices,
        [("Título", out / "charts" / "x.svg")],
        {"p": "a\nboom"},
    )
    sections = builder.sections()
    assert sections[0][0].startswith("# Comparativo de pipelines")
    assert "Execução analítica" in sections[0][-1]
    assert sections[1][0] == "## Dispositivo que executou"
    assert sections[2][0] == "## Métricas independentes de hardware (por interação, mediana)"
    assert sections[3] == []
    assert sections[4][0] == "## Decisão por placa Jetson"
    assert sections[5] == ["## Pipelines que falharam", "- `p`: boom"]
    assert "![Título](charts/x.svg)" in sections[6]
    assert sections[7][0] == "## Limitações"
    assert builder.build().endswith("\n")


def test_report_builder_measured_section(
    scenario: Scenario, records: list[StageRecord], out: Path
) -> None:
    devices = load_devices()
    analysis = analyze(records, devices, scenario.latency_budget_s)
    builder = ReportBuilder(
        out,
        scenario,
        "hf",
        {},
        analysis.summaries,
        analysis.projections,
        devices,
        [],
        {},
    )
    assert not any("Execução analítica" in block for block in builder.header())
    assert builder.measured_section()[0] == "## Medições no hospedeiro e qualidade"
    assert builder.failures_section() == []


def test_build_context_serializes_enums(scenario: Scenario) -> None:
    devices = load_devices()
    context = build_context(scenario, "analytic", {"sistema": "Linux"}, devices, {"p": "erro"})
    assert context["pipelines"][0]["policy"] == scenario.pipelines[0].policy.value
    assert context["perfis_de_dispositivo"][0]["key"] == devices[0].key
    assert context["falhas"] == {"p": "erro"}
