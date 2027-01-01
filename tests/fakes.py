"""Dublês mínimos de torch/transformers/accelerate, baseados em numpy."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


class Batch(dict[str, Any]):
    def to(self, *args: Any) -> Batch:
        return self


class Wave:
    def __len__(self) -> int:
        return 16000

    def float(self) -> Wave:
        return self

    def cpu(self) -> Wave:
        return self

    def numpy(self) -> Any:
        return np.zeros(16000, dtype=np.float32)


class Processor:
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if "sampling_rate" in kwargs:
            features = SimpleNamespace(to=lambda *a: "features")
            return SimpleNamespace(input_features=features)
        if "add_special_tokens" in kwargs:
            text = args[0]
            ids = [int(text)] if text.isdigit() else [0] * 20
            return SimpleNamespace(input_ids=ids)
        if len(args) == 2:
            return Batch(input_ids=np.zeros((len(args[0]), 12)))
        return Batch(input_ids=np.zeros((1, 5)))

    def batch_decode(self, tokens: Any, **kwargs: Any) -> list[str]:
        return [" stop now "]

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return messages[0]["content"]


@dataclass
class Fakes:
    """Estado local de uma instalação de dublês; cada teste cria o seu."""

    loads: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=lambda: {"contradiction": 0, "Entailment": 1})
    generate_error: Exception | None = None
    modules: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Any:
        return self.modules[name]


class Model:
    """Escolhe sempre a segunda intenção."""

    def __init__(self, kind: str, state: Fakes) -> None:
        self.kind = kind
        self.state = state
        self.config = SimpleNamespace(label2id=state.labels, sampling_rate=16000)

    def to(self, device: str) -> Model:
        return self

    def eval(self) -> Model:
        return self

    def generate(self, features: Any, **options: Any) -> Any:
        if self.state.generate_error is not None:
            raise self.state.generate_error
        return np.zeros((1, 6))

    def __call__(self, **inputs: Any) -> Any:
        if self.kind == "VitsModel":
            return SimpleNamespace(waveform=[Wave()])
        if self.kind == "AutoModelForCausalLM":
            logits = np.zeros((1, inputs["input_ids"].shape[1], 16))
            logits[0, -1, 2] = 5
            return SimpleNamespace(logits=logits)
        logits = np.zeros((len(inputs["input_ids"]), 2))
        logits[1, 1] = 5
        return SimpleNamespace(logits=logits)


def _auto(kind: str, state: Fakes) -> Any:
    def from_pretrained(path: Path, **options: Any) -> Model:
        state.loads.append((kind, options))
        return Model(kind, state)

    return SimpleNamespace(from_pretrained=from_pretrained)


def modules(
    cuda: bool = False,
    capability: tuple[int, int] = (8, 6),
    archs: tuple[str, ...] = ("sm_75", "sm_80", "sm_86", "sm_90"),
) -> Fakes:
    state = Fakes()
    processor = SimpleNamespace(from_pretrained=lambda path: Processor())
    transformers = SimpleNamespace(
        AutoTokenizer=processor,
        AutoProcessor=processor,
        **{
            name: _auto(name, state)
            for name in (
                "AutoModelForSpeechSeq2Seq",
                "AutoModelForSequenceClassification",
                "AutoModelForCausalLM",
                "VitsModel",
            )
        },
    )
    torch = SimpleNamespace(
        float16="fp16",
        float32="fp32",
        manual_seed=lambda seed: None,
        inference_mode=nullcontext,
        tensor=lambda data, device=None: np.array(data),
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_capability=lambda: capability,
            get_arch_list=lambda: list(archs),
            reset_peak_memory_stats=lambda: None,
            synchronize=lambda: None,
            max_memory_allocated=lambda: 1_000_000,
            empty_cache=lambda: None,
        ),
    )

    class Counter:
        def __init__(self, display: bool) -> None:
            pass

        def __enter__(self) -> Counter:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get_total_flops(self) -> int:
            return 2_000_000_000

    state.modules = {
        "torch": torch,
        "transformers": transformers,
        "accelerate": SimpleNamespace(),
        "torch.utils.flop_counter": SimpleNamespace(FlopCounterMode=Counter),
    }
    return state
