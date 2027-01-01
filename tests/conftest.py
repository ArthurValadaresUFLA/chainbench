from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chainbench.application.runner import BenchmarkRunner
from chainbench.backends import BackendConfig
from chainbench.domain import Measurement, Scenario, StageRecord
from chainbench.infrastructure.catalog import load_scenario


@pytest.fixture
def scenario() -> Scenario:
    full = load_scenario("en")
    wanted = {"chain-distilled", "chain-llm-135m-seq", "large-stream-14"}
    return replace(
        full,
        repetitions=2,
        samples=full.samples[:3],
        pipelines=tuple(p for p in full.pipelines if p.name in wanted),
    )


@pytest.fixture
def records(scenario: Scenario) -> list[StageRecord]:
    return BenchmarkRunner(BackendConfig()).run(scenario).records


@pytest.fixture
def measured(records: list[StageRecord]) -> list[StageRecord]:
    """Registros com valores sintéticos, só para exercitar agregação e gráficos."""
    measurement = Measurement(0.1, 0.2, 100.0, 1.0, 50.0, 2.0)
    return [replace(r, measurement=measurement, wer=0.1, intent_ok=True) for r in records]


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "out"
