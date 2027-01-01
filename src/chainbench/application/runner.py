"""Orquestra a execução (Facade) e isola pipelines em processos."""

from __future__ import annotations

import multiprocessing
import queue
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from chainbench.analysis.costs import CostRegistry, weights_gb
from chainbench.analysis.metrics import word_error_rate
from chainbench.analysis.policies import Footprint, policy_for
from chainbench.application.progress import NullProgress, ProgressObserver
from chainbench.application.result import RunResult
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


@dataclass(frozen=True)
class Tick:
    """Avanço de uma unidade de trabalho no processo filho."""

    label: str


@dataclass(frozen=True)
class Done:
    """Registros produzidos pelo processo filho."""

    records: list[StageRecord]


@dataclass(frozen=True)
class Failed:
    """Erro fatal reportado pelo processo filho."""

    message: str


RunMessage = Tick | Done | Failed


def _stage_output(result: StageResult) -> str | None:
    """STT/TTS expõem texto; NLU expõe a intenção."""
    return result.intent if result.task is Task.NLU else result.text


def build_records(
    scenario: Scenario,
    pipeline: PipelineSpec,
    sample: Sample,
    repetition: int,
    results: list[StageResult],
) -> list[StageRecord]:
    """Combina os resultados do backend com os custos analíticos e a política."""
    stages: dict[Task, Footprint] = {}
    prepared: list[tuple[StageResult, Footprint]] = []
    for result in results:
        spec = scenario.models[pipeline.model_key(result.task)]
        compute = CostRegistry.estimate(spec, result.workload, scenario.dtype_bytes)
        footprint = Footprint(spec, weights_gb(spec, scenario.dtype_bytes), compute)
        stages[result.task] = footprint
        prepared.append((result, footprint))
    policy = policy_for(pipeline)
    peak = policy.peak_memory_gb(stages)
    return [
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
            output=_stage_output(result),
            wer=(
                word_error_rate(sample.text, result.text)
                if result.task is Task.STT and result.text is not None
                else None
            ),
            intent_ok=None if result.intent is None else result.intent == sample.intent,
        )
        for result, footprint in prepared
    ]


def run_pipeline(
    config: BackendConfig,
    scenario: Scenario,
    pipeline: PipelineSpec,
    observer: ProgressObserver,
) -> list[StageRecord]:
    """Executa todas as amostras e repetições de um pipeline."""
    records: list[StageRecord] = []
    with config.create() as backend:
        backend.prepare(pipeline, scenario)
        backend.warmup(scenario.samples[0])
        for repetition in range(scenario.repetitions):
            for sample in scenario.samples:
                results = backend.run_sample(sample)
                records += build_records(scenario, pipeline, sample, repetition, results)
                observer.advance(pipeline.name)
    return records


class _QueueObserver:
    def __init__(self, channel: Any) -> None:
        self._channel = channel

    def advance(self, label: str) -> None:
        self._channel.put(Tick(label))


def _child(channel: Any, config: BackendConfig, scenario: Scenario, pipeline: PipelineSpec) -> None:
    try:
        records = run_pipeline(config, scenario, pipeline, _QueueObserver(channel))
        channel.put(Done(records))
    except Exception as error:  # fronteira de processo: tudo vira mensagem
        detail = str(error) if isinstance(error, ChainbenchError) else traceback.format_exc()
        channel.put(Failed(detail))


def _finish_process(process: Any) -> None:
    """Garante que o processo filho termine e libere seus recursos."""
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join()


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
                message: RunMessage = channel.get(timeout=0.5)
            except queue.Empty:
                if not process.is_alive() and channel.empty():
                    raise ChainbenchError(
                        f"processo encerrado (código {process.exitcode}); falta de memória?"
                    ) from None
                continue
            if isinstance(message, Tick):
                observer.advance(message.label)
            elif isinstance(message, Failed):
                raise ChainbenchError(message.message)
            elif isinstance(message, Done):
                return list(message.records)
            else:
                raise ChainbenchError(f"mensagem inesperada do processo: {message!r}")
    finally:
        try:
            _finish_process(process)
        finally:
            channel.close()
            channel.join_thread()
            process.close()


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

    def run(self, scenario: Scenario) -> RunResult:
        """Devolve registros e falhas de todos os pipelines."""
        records: list[StageRecord] = []
        failures: dict[str, str] = {}
        for pipeline in scenario.pipelines:
            try:
                records += self._execute(self.config, scenario, pipeline, self.observer)
            except Exception as error:
                failures[pipeline.name] = str(error)
        if not records:
            raise ChainbenchError(f"nenhum pipeline concluiu: {failures}")
        return RunResult(records, failures)
