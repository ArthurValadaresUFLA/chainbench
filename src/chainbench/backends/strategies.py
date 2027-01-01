"""Estratégias de carregamento dos runtimes conforme a política do pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping

from chainbench.backends.runtimes import Context, Runtime
from chainbench.domain import PipelineSpec, Policy, Task
from chainbench.domain.errors import ChainbenchError
from chainbench.domain.families import family_meta
from chainbench.infrastructure.download import import_optional
from chainbench.infrastructure.monitor import drop_page_cache


class LoadingStrategy(ABC):
    """Hooks do ciclo de vida dos modelos; o backend não conhece a política."""

    @classmethod
    def from_pipeline(cls, pipeline: PipelineSpec) -> LoadingStrategy:
        """Cria a estratégia com os parâmetros do pipeline."""
        return cls()

    def resident_layers(self, task: Task) -> int | None:
        """Camadas residentes para o runtime da etapa, se houver streaming."""
        return None

    @abstractmethod
    def prepare(self, runtimes: Mapping[Task, Runtime], context: Context) -> None:
        """Valida a política e carrega o que fica residente."""

    def before_infer(self, task: Task, runtime: Runtime, context: Context) -> None:
        """Antes de cronometrar a inferência (ex.: descartar cache de disco)."""
        return None

    def enter(self, task: Task, runtime: Runtime) -> None:
        """Dentro da medição, antes da inferência."""
        return None

    def exit(self, task: Task, runtime: Runtime, free: Callable[[], None]) -> None:
        """Depois da inferência, mesmo em falha."""
        return None


class ResidentStrategy(LoadingStrategy):
    """Todos os modelos carregados durante toda a execução."""

    def prepare(self, runtimes: Mapping[Task, Runtime], context: Context) -> None:
        for runtime in runtimes.values():
            runtime.load()


class SequentialStrategy(LoadingStrategy):
    """Um modelo por vez, carregado e descarregado em cada etapa."""

    def prepare(self, runtimes: Mapping[Task, Runtime], context: Context) -> None:
        return None

    def before_infer(self, task: Task, runtime: Runtime, context: Context) -> None:
        drop_page_cache(runtime.path)

    def enter(self, task: Task, runtime: Runtime) -> None:
        runtime.load()

    def exit(self, task: Task, runtime: Runtime, free: Callable[[], None]) -> None:
        runtime.unload()
        free()


class LayerStreamingStrategy(LoadingStrategy):
    """NLU com camadas residentes e o restante lido do disco sob demanda."""

    def __init__(self, resident_layers: int) -> None:
        self._resident_layers = resident_layers

    @classmethod
    def from_pipeline(cls, pipeline: PipelineSpec) -> LoadingStrategy:
        return cls(pipeline.resident_layers)

    def resident_layers(self, task: Task) -> int | None:
        return self._resident_layers if task is Task.NLU else None

    def prepare(self, runtimes: Mapping[Task, Runtime], context: Context) -> None:
        if not family_meta(runtimes[Task.NLU].spec.family).supports_layer_streaming:
            raise ChainbenchError("layer_streaming exige um LLM decoder")
        import_optional("accelerate")
        for runtime in runtimes.values():
            runtime.load()

    def before_infer(self, task: Task, runtime: Runtime, context: Context) -> None:
        if task is Task.NLU:
            drop_page_cache(runtime.path)
            drop_page_cache(context.offload_dir)


LOADING_STRATEGIES: dict[Policy, type[LoadingStrategy]] = {
    Policy.RESIDENT: ResidentStrategy,
    Policy.SEQUENTIAL: SequentialStrategy,
    Policy.LAYER_STREAMING: LayerStreamingStrategy,
}


def loading_strategy(pipeline: PipelineSpec) -> LoadingStrategy:
    """Seleciona a estratégia de carregamento pela política do pipeline."""
    return LOADING_STRATEGIES[pipeline.policy].from_pipeline(pipeline)
