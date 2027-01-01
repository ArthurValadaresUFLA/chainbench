"""Estimativas analíticas de custo por família de arquitetura (Strategy).

Convenções: FLOPs = 2 x MACs; o tráfego de memória é o número de bytes de pesos e
ativações que precisam sair da DRAM, supondo que nada caiba em cache. São
aproximações de primeira ordem, próprias para comparar arquiteturas.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from chainbench.domain import Compute, ModelSpec, Workload
from chainbench.domain.constants import SAMPLE_RATE
from chainbench.domain.errors import ChainbenchError
from chainbench.domain.families import family_meta

GIGA = 1e9
WHISPER_AUDIO_POSITIONS = 1500  # janela fixa de 30 s


class CostModel(ABC):
    """Interface de estimativa de custo."""

    @abstractmethod
    def estimate(self, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        """Custo de uma inferência com a carga ``load``."""


def weights_gb(spec: ModelSpec, dtype_bytes: int) -> float:
    """Tamanho dos pesos em GB."""
    return spec.params_m * 1e6 * dtype_bytes / GIGA


def _non_embedding_params(spec: ModelSpec) -> float:
    return spec.params_m * 1e6 - spec.vocab * spec.hidden


def _attention_macs(positions: int, others: int, hidden: int, layers: int) -> float:
    return 2.0 * positions * others * hidden * layers


def _activation_bytes(tokens: int, hidden: int, dtype_bytes: int) -> float:
    return 4.0 * tokens * hidden * dtype_bytes  # expansão típica do MLP


class DecoderLMCost(CostModel):
    """LLM decoder: passadas em lote, sem reaproveitamento de cache KV."""

    def estimate(self, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        tokens = load.input_tokens + load.output_tokens
        batch_tokens = tokens * load.candidates
        # O produto com a matriz de vocabulário (pesos atados) é contado em params.
        macs = batch_tokens * spec.params_m * 1e6 + load.candidates * _attention_macs(
            tokens, tokens, spec.hidden, spec.layers
        )
        activation = _activation_bytes(batch_tokens, spec.hidden, dtype_bytes)
        logits = batch_tokens * spec.vocab * dtype_bytes
        traffic = weights_gb(spec, dtype_bytes) * GIGA + 2 * activation * spec.layers + logits
        return Compute(2 * macs / GIGA, traffic / GIGA, (activation + logits) / GIGA)


class NliCost(CostModel):
    """Encoder de inferência textual: um par (frase, hipótese) por intenção."""

    def estimate(self, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        tokens = load.input_tokens
        macs = load.candidates * (
            tokens * _non_embedding_params(spec)
            + _attention_macs(tokens, tokens, spec.hidden, spec.layers)
        )
        activation = _activation_bytes(tokens * load.candidates, spec.hidden, dtype_bytes)
        traffic = weights_gb(spec, dtype_bytes) * GIGA + 2 * activation * spec.layers
        return Compute(2 * macs / GIGA, traffic / GIGA, activation / GIGA)


class WhisperCost(CostModel):
    """Whisper: encoder de janela fixa + decoder autorregressivo com cache."""

    def estimate(self, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        positions = WHISPER_AUDIO_POSITIONS
        steps = max(load.output_tokens, 1)
        encoder = spec.encoder_params_m * 1e6
        decoder = spec.params_m * 1e6 - encoder
        encoder_macs = positions * encoder + _attention_macs(
            positions, positions, spec.hidden, spec.encoder_layers
        )
        cross_and_self = _attention_macs(steps, positions + steps // 2, spec.hidden, spec.layers)
        macs = encoder_macs + steps * decoder + cross_and_self
        activation = _activation_bytes(positions, spec.hidden, dtype_bytes)
        kv_cache = 2.0 * (positions + steps) * spec.hidden * spec.layers * dtype_bytes
        traffic = (
            (encoder + steps * decoder) * dtype_bytes
            + 2 * activation * spec.encoder_layers
            + steps * kv_cache
        )
        return Compute(2 * macs / GIGA, traffic / GIGA, (activation + kv_cache) / GIGA, steps)


class VitsCost(CostModel):
    """VITS: custo proporcional à duração do áudio (dominado pelo vocoder)."""

    def estimate(self, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        gflops = 2 * spec.gmacs_per_audio_s * load.audio_seconds
        activation = SAMPLE_RATE * load.audio_seconds * 64 * dtype_bytes
        traffic = weights_gb(spec, dtype_bytes) * GIGA + 8 * activation
        return Compute(gflops, traffic / GIGA, activation / GIGA)


class CostRegistry:
    """Seleciona a estratégia de custo pela família do modelo."""

    _models: ClassVar[dict[str, CostModel]] = {
        "decoder_lm": DecoderLMCost(),
        "nli": NliCost(),
        "whisper": WhisperCost(),
        "vits": VitsCost(),
    }

    @classmethod
    def estimate(cls, spec: ModelSpec, load: Workload, dtype_bytes: int) -> Compute:
        """Delega à estratégia registrada para ``spec.family``."""
        family = family_meta(spec.family)
        model = cls._models.get(family.name)
        if model is None:
            raise ChainbenchError(f"família sem modelo de custo: {spec.family}")
        return model.estimate(spec, load, dtype_bytes)
