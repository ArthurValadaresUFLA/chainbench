"""Orquestra a execução (Facade) e isola pipelines em processos."""

from __future__ import annotations

import multiprocessing
import queue
import traceback
from collections.abc import Callable
from typing import Any

from chainbench.analysis.costs import CostRegistry, weights_gb
from chainbench.analysis.metrics import word_error_rate
from chainbench.analysis.policies import Footprint, policy_for
from chainbench.backends import BackendConfig
from chainbench.domain import (
    PipelineSpec,
    Sample,
    Scenario,
    StageRecord,
    StageResult,
    Task,
)
from chainbench.domain.errors import ChainbenchError
from chainbench.presentation.progress import NullProgress, ProgressObserver


def build_records(
    scenario: Scenario,
    pipeline: PipelineSpec,
    sample: Sample,
    repetition: int,
    results: list[StageResult],
) -> list[StageRecord]:
    """Combina os resultados do backend com os custos analíticos e a política."""
    stages: dict[Task, Footprint] = {}
    for result in results:
        spec = scenario.models[pipeline.model_key(result.task)]
        compute = CostRegistry.estimate(spec, result.workload, scenario.dtype_bytes)
        stages[result.task] = Footprint(spec, weights_gb(spec, scenario.dtype_bytes), compute)
    policy = policy_for(pipeline)
    peak = policy.peak_memory_gb(stages)
    records = []
    for result in results:
        footprint = stages[result.task]
        records.append(
            StageRecord(
                pipeline=pipeline.name,
                sample_id=sample.id,
                repetition=repetition,
                task=result.task,
                model=footprint.spec.key,
                gflops=footprint.compute.gflops,
                mem_traffic_gb=footprint.compute.mem_traffic_gb,
                disk_gb=policy.disk_gb(result.task, stages),
                peak_mem_gb=peak,
                measurement=result.measurement,
                output=result.text or result.intent,
                wer=(
                    word_error_rate(sample.text, result.text)
                    if result.task is Task.STT and result.text is not None
                    else None
                ),
                intent_ok=None if result.intent is None else result.intent == sample.intent,
            )
        )
    return records


def run_pipeline(
    config: BackendConfig,
    scenario: Scenario,
    pipeline: PipelineSpec,
    observer: ProgressObserver,
) -> list[StageRecord]:
    """Executa todas as amostras e repetições de um pipeline."""
    backend = config.create()
    records: list[StageRecord] = []
    try:
        backend.prepare(pipeline, scenario)
        backend.warmup(scenario.samples[0])
        for repetition in range(scenario.repetitions):
            for sample in scenario.samples:
                results = backend.run_sample(sample)
                records += build_records(scenario, pipeline, sample, repetition, results)
                observer.advance(pipeline.name)
    finally:
        backend.close()
    return records


class _QueueObserver:
    def __init__(self, channel: Any) -> None:
        self._channel = channel

    def advance(self, label: str) -> None:
        self._channel.put(("tick", label))


def _child(channel: Any, config: BackendConfig, scenario: Scenario, pipeline: PipelineSpec) -> None:
    try:
        records = run_pipeline(config, scenario, pipeline, _QueueObserver(channel))
        channel.put(("done", records))
    except Exception as error:  # fronteira de processo: tudo vira mensagem
        detail = str(error) if isinstance(error, ChainbenchError) else traceback.format_exc()
        channel.put(("error", detail))


def run_isolated(
    config: BackendConfig,
    scenario: Scenario,
    pipeline: PipelineSpec,
    observer: ProgressObserver,
) -> list[StageRecord]:
    """Como :func:`run_pipeline`, em um processo novo (memória sem contaminação)."""
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    process = context.Process(target=_child, args=(channel, config, scenario, pipeline))
    process.start()
    try:
        while True:
            try:
                kind, payload = channel.get(timeout=0.5)
            except queue.Empty:
                if not process.is_alive() and channel.empty():
                    raise ChainbenchError(
                        f"processo encerrado (código {process.exitcode}); falta de memória?"
                    ) from None
                continue
            if kind == "tick":
                observer.advance(payload)
            elif kind == "error":
                raise ChainbenchError(payload)
            else:
                return list(payload)
    finally:
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()


class BenchmarkRunner:
    """Executa o cenário inteiro; um pipeline que falha não derruba os demais."""

    def __init__(
        self,
        config: BackendConfig,
        isolate: bool = False,
        observer: ProgressObserver | None = None,
    ) -> None:
        self.config = config
        self.observer = observer or NullProgress()
        self._execute: Callable[..., list[StageRecord]] = run_isolated if isolate else run_pipeline
        self.failures: dict[str, str] = {}

    def run(self, scenario: Scenario) -> list[StageRecord]:
        """Devolve os registros de todos os pipelines bem-sucedidos."""
        records: list[StageRecord] = []
        self.failures = {}
        for pipeline in scenario.pipelines:
            try:
                records += self._execute(self.config, scenario, pipeline, self.observer)
            except Exception as error:
                self.failures[pipeline.name] = str(error)
        if not records:
            raise ChainbenchError(f"nenhum pipeline concluiu: {self.failures}")
        return records
