"""Backend real: executa os modelos com PyTorch/transformers e mede os recursos."""

from __future__ import annotations

import gc
from dataclasses import replace
from pathlib import Path
from typing import Any

from chainbench.backends.audio_cache import AudioCache
from chainbench.backends.base import Backend
from chainbench.backends.device import resolve_device
from chainbench.backends.registry import runtime_for
from chainbench.backends.runtimes import Context, Runtime
from chainbench.backends.strategies import (
    LoadingStrategy,
    ResidentStrategy,
    loading_strategy,
)
from chainbench.domain import (
    Measurement,
    PipelineSpec,
    Sample,
    Scenario,
    StageResult,
    Task,
)
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.download import ModelDownloader, import_optional, model_dir
from chainbench.infrastructure.monitor import ResourceMonitor


class HuggingFaceBackend(Backend):
    """Encadeia os modelos de verdade: a saída de uma etapa alimenta a próxima."""

    def __init__(self, models_dir: Path, device: str = "auto", count_flops: bool = True) -> None:
        self.models_dir = models_dir
        self._requested_device = device
        self._count_flops = count_flops
        self._runtimes: dict[Task, Runtime] = {}
        self._audio: dict[str, Any] = {}
        self._counted: set[str] = set()
        self._ctx: Context | None = None
        self._strategy: LoadingStrategy = ResidentStrategy()

    @property
    def context(self) -> Context:
        """Contexto de execução criado por ``prepare``."""
        if self._ctx is None:
            raise ChainbenchError("prepare() deve ser chamado antes de usar o contexto")
        return self._ctx

    def _context(self, scenario: Scenario) -> Context:
        torch = import_optional("torch")
        device = resolve_device(torch, self._requested_device)
        torch.manual_seed(scenario.seed)
        return Context(
            torch=torch,
            transformers=import_optional("transformers"),
            device=device,
            language=scenario.language,
            offload_dir=self.models_dir / "offload",
        )

    def _runtime(self, scenario: Scenario, key: str, resident_layers: int | None = None) -> Runtime:
        spec = scenario.models[key]
        path = model_dir(self.models_dir, spec)
        return runtime_for(spec.family)(spec, path, self.context, resident_layers)

    def prepare(self, pipeline: PipelineSpec, scenario: Scenario) -> None:
        self._ctx = self._context(scenario)
        self._scenario = scenario
        self._strategy = loading_strategy(pipeline)
        downloader = ModelDownloader(self.models_dir)
        for key in {pipeline.stt, pipeline.nlu, pipeline.tts, scenario.reference_tts}:
            downloader.download(scenario.models[key])
        self._audio = AudioCache(self.models_dir, self._runtime, self.context.torch).load(scenario)
        self._runtimes = {
            task: self._runtime(
                scenario,
                pipeline.model_key(task),
                self._strategy.resident_layers(task),
            )
            for task in Task
        }
        self._strategy.prepare(self._runtimes, self.context)

    def _execute(self, task: Task, payload: Any) -> tuple[Any, StageResult]:
        runtime = self._runtimes[task]
        self._strategy.before_infer(task, runtime, self.context)
        cuda = self.context.torch.cuda if self.context.device == "cuda" else None
        monitor = ResourceMonitor(cuda=cuda)
        try:
            with monitor, self.context.torch.inference_mode():
                self._strategy.enter(task, runtime)
                output, load = runtime.infer(payload)
            measurement = monitor.result
            if measurement is None:
                raise ChainbenchError("medição de recursos indisponível")
            measurement = self._with_flops(measurement, runtime, payload)
            return output, StageResult(task, load, measurement)
        finally:
            self._strategy.exit(task, runtime, self._free)

    def _with_flops(self, measurement: Measurement, runtime: Runtime, payload: Any) -> Measurement:
        """Conta FLOPs numa passada extra, não cronometrada, uma vez por etapa."""
        if not self._count_flops or runtime.spec.key in self._counted:
            return measurement
        self._counted.add(runtime.spec.key)
        counter_module = import_optional("torch.utils.flop_counter")
        counter = counter_module.FlopCounterMode(display=False)
        with self.context.torch.inference_mode(), counter:
            runtime.infer(payload)
        return replace(measurement, gflops=counter.get_total_flops() / 1e9)

    def run_sample(self, sample: Sample) -> list[StageResult]:
        if not self._runtimes:
            raise ChainbenchError("prepare() deve ser chamado antes de run_sample()")
        intents = self._scenario.intents
        text, stt = self._execute(Task.STT, self._audio[sample.id])
        intent, nlu = self._execute(Task.NLU, (text, intents))
        response = next(i.response for i in intents if i.name == intent)
        _, tts = self._execute(Task.TTS, response)
        return [replace(stt, text=text), replace(nlu, intent=intent), replace(tts, text=response)]

    def warmup(self, sample: Sample) -> None:
        # Sem contar FLOPs: a contagem deve cair em um registro que será mantido.
        count, self._count_flops = self._count_flops, False
        try:
            self.run_sample(sample)
        finally:
            self._count_flops = count

    def _free(self) -> None:
        gc.collect()
        if self.context.device == "cuda":
            self.context.torch.cuda.empty_cache()

    def close(self) -> None:
        for runtime in self._runtimes.values():
            runtime.unload()
        self._runtimes = {}
        if self._ctx is not None:
            self._free()
            self._ctx = None
