"""Backend sem modelos: deriva a carga do texto. Não mede tempo nem qualidade."""

from __future__ import annotations

import math
from typing import Any

from chainbench.backends.base import Backend
from chainbench.domain import PipelineSpec, Sample, Scenario, StageResult, Task, Workload
from chainbench.domain.errors import ChainbenchError

WORDS_PER_SECOND = 2.5
CHARS_PER_TOKEN = 4
LLM_PROMPT_TOKENS = 110
NLI_HYPOTHESIS_TOKENS = 12


def tokens_of(text: str) -> int:
    """Aproximação usual de tokens por caracteres."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def seconds_of(text: str) -> float:
    """Duração aproximada da fala."""
    return max(1.0, len(text.split()) / WORDS_PER_SECOND)


class AnalyticBackend(Backend):
    """Gera cargas determinísticas, que variam conforme a amostra."""

    def __init__(self) -> None:
        self._family: str | None = None
        self._intents: dict[str, Any] = {}

    def prepare(self, pipeline: PipelineSpec, scenario: Scenario) -> None:
        self._family = scenario.models[pipeline.nlu].family
        self._intents = {i.name: i for i in scenario.intents}

    def run_sample(self, sample: Sample) -> list[StageResult]:
        if self._family is None:
            raise ChainbenchError("prepare() deve ser chamado antes de run_sample()")
        text_tokens = tokens_of(sample.text)
        if self._family == "nli":
            nlu = Workload(
                input_tokens=text_tokens + NLI_HYPOTHESIS_TOKENS, candidates=len(self._intents)
            )
        else:
            nlu = Workload(input_tokens=text_tokens + LLM_PROMPT_TOKENS)
        response = self._intents[sample.intent].response
        return [
            StageResult(
                Task.STT,
                Workload(audio_seconds=seconds_of(sample.text), output_tokens=text_tokens),
            ),
            StageResult(Task.NLU, nlu),
            StageResult(Task.TTS, Workload(audio_seconds=seconds_of(response))),
        ]
