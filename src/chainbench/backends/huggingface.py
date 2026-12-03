"""Backend real: executa os modelos com PyTorch/transformers e mede os recursos."""

from __future__ import annotations

import gc
from dataclasses import replace
from pathlib import Path
from typing import Any

from chainbench.audio import read_wav, write_wav
from chainbench.backends.base import Backend
from chainbench.backends.runtimes import (
    RUNTIMES,
    SAMPLE_RATE,
    Context,
    DecoderLMRuntime,
    Runtime,
)
from chainbench.domain import (
    Measurement,
    PipelineSpec,
    Policy,
    Sample,
    Scenario,
    StageResult,
    Task,
)
from chainbench.download import ModelDownloader, import_optional, model_dir
from chainbench.errors import ChainbenchError
from chainbench.monitor import ResourceMonitor, drop_page_cache


class HuggingFaceBackend(Backend):
    """Encadeia os modelos de verdade: a saída de uma etapa alimenta a próxima."""

    def __init__(self, models_dir: Path, device: str = "auto", count_flops: bool = True) -> None:
        self.models_dir = models_dir
        self._requested_device = device
        self._count_flops = count_flops
        self._runtimes: dict[Task, Runtime] = {}
        self._audio: dict[str, Any] = {}
        self._counted: set[str] = set()

    def _context(self, scenario: Scenario) -> Context:
        torch = import_optional("torch")
        device = self._requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(scenario.seed)
        return Context(
            torch=torch,
            transformers=import_optional("transformers"),
            device=device,
            language=scenario.language,
            offload_dir=self.models_dir / "offload",
        )

    def _runtime(self, scenario: Scenario, key: str) -> Runtime:
        spec = scenario.models[key]
        path = model_dir(self.models_dir, spec)
        return RUNTIMES[spec.family](spec, path, self.context)

    def prepare(self, pipeline: PipelineSpec, scenario: Scenario) -> None:
        self.context = self._context(scenario)
        self._pipeline = pipeline
        self._scenario = scenario
        downloader = ModelDownloader(self.models_dir)
        for key in {pipeline.stt, pipeline.nlu, pipeline.tts, scenario.reference_tts}:
            downloader.download(scenario.models[key])
        self._prepare_audio(scenario)
        self._runtimes = {t: self._runtime(scenario, pipeline.model_key(t)) for t in Task}
        if pipeline.policy is Policy.LAYER_STREAMING:
            nlu = self._runtimes[Task.NLU]
            if not isinstance(nlu, DecoderLMRuntime):
                raise ChainbenchError("layer_streaming exige um LLM decoder")
            import_optional("accelerate")
            nlu.resident_layers = pipeline.resident_layers
        if pipeline.policy is not Policy.SEQUENTIAL:
            for runtime in self._runtimes.values():
                runtime.load()

    def _prepare_audio(self, scenario: Scenario) -> None:
        """Usa o WAV do dataset ou sintetiza com o TTS de referência (com cache)."""
        cache = self.models_dir / "audio" / f"{scenario.name}-{scenario.reference_tts}"
        synthesizer: Runtime | None = None
        for sample in scenario.samples:
            path = Path(sample.audio_path) if sample.audio_path else cache / f"{sample.id}.wav"
            # O texto acompanha o cache para invalidá-lo se o dataset mudar.
            stamp = path.with_suffix(".txt")
            stale = not sample.audio_path and (
                not path.exists() or not stamp.exists() or stamp.read_text() != sample.text
            )
            if stale:
                if synthesizer is None:
                    synthesizer = self._runtime(scenario, scenario.reference_tts)
                    synthesizer.load()
                with self.context.torch.inference_mode():
                    waveform, _ = synthesizer.infer(sample.text)
                write_wav(path, waveform.float().cpu().numpy(), SAMPLE_RATE)
                stamp.write_text(sample.text)
            self._audio[sample.id] = read_wav(path, SAMPLE_RATE)

    def _execute(self, task: Task, payload: Any) -> tuple[Any, StageResult]:
        runtime = self._runtimes[task]
        sequential = self._pipeline.policy is Policy.SEQUENTIAL
        streaming = self._pipeline.policy is Policy.LAYER_STREAMING and task is Task.NLU
        if sequential or streaming:
            drop_page_cache(runtime.path)
            if streaming:
                drop_page_cache(self.context.offload_dir)
        cuda = self.context.torch.cuda if self.context.device == "cuda" else None
        monitor = ResourceMonitor(cuda=cuda)
        with monitor, self.context.torch.inference_mode():
            if sequential:
                runtime.load()
            output, load = runtime.infer(payload)
        measurement = monitor.result
        assert measurement is not None
        measurement = self._with_flops(measurement, runtime, payload)
        if sequential:
            runtime.unload()
            self._free()
        return output, StageResult(task, load, measurement)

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
        if hasattr(self, "context"):
            self._free()
