"""Objetos de valor do domínio (imutáveis e sem dependências externas)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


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


DTYPE_BYTES: dict[str, int] = {"fp32": 4, "fp16": 2}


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
    """Contexto completo de uma simulação."""

    name: str
    language: str
    dtype: str
    repetitions: int
    seed: int
    latency_budget_s: float
    reference_tts: str
    reference_device: str
    models: dict[str, ModelSpec]
    intents: tuple[Intent, ...]
    samples: tuple[Sample, ...]
    pipelines: tuple[PipelineSpec, ...]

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
