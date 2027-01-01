"""Políticas de carga: determinam pico de memória e bytes lidos do disco (Strategy)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from chainbench.domain import Compute, ModelSpec, PipelineSpec, Policy, Task


@dataclass(frozen=True)
class Footprint:
    """Memória de uma etapa: pesos e ativações."""

    spec: ModelSpec
    weights_gb: float
    compute: Compute


class LoadingPolicy(ABC):
    """Comportamento em regime permanente (após a inicialização)."""

    @abstractmethod
    def peak_memory_gb(self, stages: Mapping[Task, Footprint]) -> float:
        """Maior ocupação de memória durante uma interação."""

    @abstractmethod
    def disk_gb(self, task: Task, stages: Mapping[Task, Footprint]) -> float:
        """GB lidos do disco pela etapa em cada interação."""


class ResidentPolicy(LoadingPolicy):
    """Todos os modelos permanecem carregados."""

    def peak_memory_gb(self, stages: Mapping[Task, Footprint]) -> float:
        return sum(s.weights_gb for s in stages.values()) + max(
            s.compute.activation_gb for s in stages.values()
        )

    def disk_gb(self, task: Task, stages: Mapping[Task, Footprint]) -> float:
        return 0.0


class SequentialPolicy(LoadingPolicy):
    """Um modelo por vez: carrega, executa e descarrega."""

    def peak_memory_gb(self, stages: Mapping[Task, Footprint]) -> float:
        return max(s.weights_gb + s.compute.activation_gb for s in stages.values())

    def disk_gb(self, task: Task, stages: Mapping[Task, Footprint]) -> float:
        return stages[task].weights_gb


class LayerStreamingPolicy(LoadingPolicy):
    """O LLM mantém ``resident_layers`` camadas; as demais vêm do disco uma a uma."""

    def __init__(self, resident_layers: int) -> None:
        self.resident_layers = resident_layers

    def _layer_gb(self, stage: Footprint) -> float:
        # Embeddings ficam sempre residentes; o restante é dividido entre as camadas.
        embedding_fraction = stage.spec.vocab * stage.spec.hidden / (stage.spec.params_m * 1e6)
        return stage.weights_gb * (1 - embedding_fraction) / stage.spec.layers

    def peak_memory_gb(self, stages: Mapping[Task, Footprint]) -> float:
        nlu = stages[Task.NLU]
        layer = self._layer_gb(nlu)
        streamed = layer * (nlu.spec.layers - self.resident_layers)
        nlu_resident = nlu.weights_gb - streamed + layer
        others = sum(s.weights_gb for task, s in stages.items() if task is not Task.NLU)
        return others + nlu_resident + max(s.compute.activation_gb for s in stages.values())

    def disk_gb(self, task: Task, stages: Mapping[Task, Footprint]) -> float:
        if task is not Task.NLU:
            return 0.0
        nlu = stages[Task.NLU]
        streamed_layers = nlu.spec.layers - self.resident_layers
        return self._layer_gb(nlu) * streamed_layers * nlu.compute.weight_passes


POLICY_BUILDERS: dict[Policy, Callable[[PipelineSpec], LoadingPolicy]] = {
    Policy.RESIDENT: lambda pipeline: ResidentPolicy(),
    Policy.SEQUENTIAL: lambda pipeline: SequentialPolicy(),
    Policy.LAYER_STREAMING: lambda pipeline: LayerStreamingPolicy(pipeline.resident_layers),
}


def policy_for(pipeline: PipelineSpec) -> LoadingPolicy:
    """Factory das políticas de carga."""
    return POLICY_BUILDERS[pipeline.policy](pipeline)
