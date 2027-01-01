"""Integração real com o extra ``hf``: opcional, marcada e desativada por padrão."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from chainbench.application.runner import run_pipeline
from chainbench.backends import BackendConfig
from chainbench.domain import Task
from chainbench.infrastructure.catalog import load_scenario
from chainbench.presentation.progress import NullProgress

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("CHAINBENCH_HF_INTEGRATION") != "1",
        reason="defina CHAINBENCH_HF_INTEGRATION=1 para rodar a integração real com HF",
    ),
]


def test_real_hf_backend_runs_smallest_pipeline(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    scenario = load_scenario("en")
    pipeline = next(p for p in scenario.pipelines if p.name == "chain-tiny-nli")
    single = replace(
        scenario,
        samples=scenario.samples[:1],
        repetitions=1,
        pipelines=(pipeline,),
    )
    models_dir = Path(os.environ.get("CHAINBENCH_MODELS_DIR", "models"))
    records = run_pipeline(
        BackendConfig("hf", models_dir, count_flops=False),
        single,
        pipeline,
        NullProgress(),
    )
    assert {r.task for r in records} == set(Task)
    assert all(r.measurement is not None for r in records)
