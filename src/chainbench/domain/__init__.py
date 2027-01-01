"""Objetos de valor do domínio (imutáveis e sem dependências externas)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from chainbench.domain.constants import DTYPE_BYTES, LANGUAGES
from chainbench.domain.errors import ChainbenchError
from chainbench.domain.families import family_meta


class Task(str, Enum):
    """Etapa do encadeamento."""

    STT = "stt"
    NLU = "nlu"
    TTS = "tts"


class Policy(str, Enum):
    """Política de carregamento dos pesos."""

    RESIDENT = "resident"
    SEQUENTIAL = "sequential"
    LAYER_STREAMING = "layer_streaming"


@dataclass(frozen=True)
class ModelSpec:
    """Descrição arquitetural de um modelo, base das métricas analíticas."""

    key: str
    repo_id: str
    task: Task
    family: str
    params_m: float
    layers: int
    hidden: int
    distilled: bool = False
    multilingual: bool = False
    vocab: int = 0
    encoder_params_m: float = 0.0
    encoder_layers: int = 0
    gmacs_per_audio_s: float = 0.0


@dataclass(frozen=True)
class Intent:
    """Intenção reconhecida pelo robô e a resposta falada correspondente."""

    name: str
    description: str
    response: str


@dataclass(frozen=True)
class Sample:
    """Uma interação do conjunto de dados."""

    id: str
    text: str
    intent: str
    audio_path: str | None = None


@dataclass(frozen=True)
class PipelineSpec:
    """Combinação de modelos e política de carga a ser comparada."""

    name: str
    stt: str
    nlu: str
    tts: str
    policy: Policy = Policy.RESIDENT
    resident_layers: int = 0
    group: str = "chain"

    def model_key(self, task: Task) -> str:
        """Chave do modelo usado na etapa ``task``."""
        return {Task.STT: self.stt, Task.NLU: self.nlu, Task.TTS: self.tts}[task]


@dataclass(frozen=True)
class Scenario:
    """Contexto completo de uma simulação; valida suas invariantes ao construir."""

    name: str
    language: str
    dtype: str
    repetitions: int
    seed: int
    latency_budget_s: float
    reference_tts: str
    reference_device: str
    models: Mapping[str, ModelSpec]
    intents: tuple[Intent, ...]
    samples: tuple[Sample, ...]
    pipelines: tuple[PipelineSpec, ...]

    def __post_init__(self) -> None:
        models = MappingProxyType(dict(self.models))
        object.__setattr__(self, "models", models)
        self._validate()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "models": dict(self.models)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "models", MappingProxyType(dict(state["models"])))
        for key, value in state.items():
            if key != "models":
                object.__setattr__(self, key, value)

    def _validate(self) -> None:
        if self.dtype not in DTYPE_BYTES:
            raise ChainbenchError(f"dtype desconhecido: {self.dtype}")
        if self.repetitions < 1 or self.latency_budget_s <= 0:
            raise ChainbenchError("repetitions e latency_budget_s devem ser positivos")
        if not self.samples or not self.pipelines or not self.intents:
            raise ChainbenchError("cenário sem amostras, pipelines ou intenções")
        if self.language not in LANGUAGES:
            raise ChainbenchError(f"idioma sem suporte: {self.language}")
        if len({sample.id for sample in self.samples}) != len(self.samples):
            raise ChainbenchError("ids de amostra repetidos")
        if len({intent.name for intent in self.intents}) != len(self.intents):
            raise ChainbenchError("nomes de intenção repetidos")
        names = [p.name for p in self.pipelines]
        if len(names) != len(set(names)):
            raise ChainbenchError("nomes de pipeline repetidos")
        if self.reference_tts not in self.models:
            raise ChainbenchError(f"reference_tts desconhecido: {self.reference_tts}")
        if self.models[self.reference_tts].task is not Task.TTS:
            raise ChainbenchError(f"reference_tts não é TTS: {self.reference_tts}")
        intents = {intent.name for intent in self.intents}
        unknown = sorted({s.intent for s in self.samples} - intents)
        if unknown:
            raise ChainbenchError(f"intenções do dataset não declaradas: {unknown}")
        for pipeline in self.pipelines:
            self._validate_pipeline(pipeline)

    def _validate_pipeline(self, pipeline: PipelineSpec) -> None:
        for task in Task:
            key = pipeline.model_key(task)
            spec = self.models.get(key)
            if spec is None or spec.task is not task:
                raise ChainbenchError(f"{pipeline.name}: modelo '{key}' inválido para {task.value}")
            meta = family_meta(spec.family)
            if meta.task != task.value:
                raise ChainbenchError(
                    f"{pipeline.name}: família '{spec.family}' não é de {task.value}"
                )
        if pipeline.policy is Policy.LAYER_STREAMING:
            spec = self.models[pipeline.nlu]
            if not family_meta(spec.family).supports_layer_streaming:
                raise ChainbenchError(f"{pipeline.name}: layer_streaming exige um LLM decoder")
            if not 0 <= pipeline.resident_layers < spec.layers:
                raise ChainbenchError(
                    f"{pipeline.name}: resident_layers fora de [0, {spec.layers})"
                )

    @property
    def dtype_bytes(self) -> int:
        """Bytes por parâmetro no tipo numérico escolhido."""
        return DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class Workload:
    """Tamanho da entrada/saída de uma etapa."""

    audio_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    candidates: int = 1


@dataclass(frozen=True)
class Compute:
    """Custo independente de hardware de uma etapa."""

    gflops: float
    mem_traffic_gb: float
    activation_gb: float
    weight_passes: int = 1


@dataclass(frozen=True)
class Measurement:
    """Valores medidos no hospedeiro (dependentes de hardware)."""

    wall_s: float
    cpu_s: float
    peak_rss_mb: float | None = None
    disk_read_mb: float | None = None
    gpu_peak_mb: float | None = None
    gflops: float | None = None


@dataclass(frozen=True)
class StageResult:
    """O que um backend devolve para cada etapa executada."""

    task: Task
    workload: Workload
    measurement: Measurement | None = None
    text: str | None = None
    intent: str | None = None


@dataclass(frozen=True)
class StageRecord:
    """Linha final do relatório: etapa + custo analítico + medições."""

    pipeline: str
    sample_id: str
    repetition: int
    task: Task
    model: str
    gflops: float
    mem_traffic_gb: float
    disk_gb: float
    peak_mem_gb: float
    measurement: Measurement | None = None
    output: str | None = None
    wer: float | None = None
    intent_ok: bool | None = None
