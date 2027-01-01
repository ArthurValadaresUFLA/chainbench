"""Adaptadores (Adapter) entre cada família de modelo e a biblioteca transformers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from chainbench.domain import Intent, ModelSpec, Workload
from chainbench.domain.errors import ChainbenchError

SAMPLE_RATE = 16000
LANGUAGES = {"en": "english", "pt": "portuguese"}
HYPOTHESES = {"en": "The user wants {}.", "pt": "O usuário quer {}."}
PROMPTS = {
    "en": (
        "Classify the command given to an assistive robot.\n{options}\n"
        "Command: {text}\nAnswer only with the option number."
    ),
    "pt": (
        "Classifique o comando dado a um robô assistivo.\n{options}\n"
        "Comando: {text}\nResponda apenas com o número da opção."
    ),
}


@dataclass(frozen=True)
class Context:
    """Bibliotecas e opções compartilhadas pelos runtimes."""

    torch: Any
    transformers: Any
    device: str
    language: str
    offload_dir: Path

    @property
    def dtype(self) -> Any:
        """fp16 em GPU; fp32 em CPU."""
        return self.torch.float16 if self.device == "cuda" else self.torch.float32


class Runtime(ABC):
    """Um modelo carregável e executável."""

    model_class: str
    processor_class = "AutoTokenizer"
    supports_layer_streaming: ClassVar[bool] = False

    def __init__(
        self,
        spec: ModelSpec,
        path: Path,
        context: Context,
        resident_layers: int | None = None,
    ) -> None:
        self.spec = spec
        self.path = path
        self.context = context
        self.resident_layers = resident_layers
        self.model: Any = None
        self.processor: Any = None

    def load_options(self) -> dict[str, Any]:
        """Argumentos extras de ``from_pretrained``."""
        return {}

    def load(self) -> None:
        """Carrega pesos e tokenizador/processador do disco."""
        library = self.context.transformers
        self.processor = getattr(library, self.processor_class).from_pretrained(self.path)
        options = self.load_options()
        model = getattr(library, self.model_class).from_pretrained(
            self.path, torch_dtype=self.context.dtype, **options
        )
        if "device_map" not in options:
            model = model.to(self.context.device)
        self.model = model.eval()

    def unload(self) -> None:
        """Solta as referências para liberar memória."""
        self.model = None
        self.processor = None

    @abstractmethod
    def infer(self, payload: Any) -> tuple[Any, Workload]:
        """Executa a inferência e informa o tamanho da carga processada."""


class WhisperRuntime(Runtime):
    """Fala para texto. ``payload``: amostras float32 a 16 kHz."""

    model_class = "AutoModelForSpeechSeq2Seq"
    processor_class = "AutoProcessor"

    def infer(self, payload: Any) -> tuple[str, Workload]:
        features = self.processor(
            payload, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self.context.device, self.context.dtype)
        options: dict[str, Any] = {"max_new_tokens": 128}
        if self.spec.multilingual:
            options.update(language=LANGUAGES[self.context.language], task="transcribe")
        tokens = self.model.generate(features, **options)
        text = self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        load = Workload(
            audio_seconds=len(payload) / SAMPLE_RATE, output_tokens=int(tokens.shape[-1])
        )
        return text, load


class NliRuntime(Runtime):
    """Classificação zero-shot. ``payload``: (texto, intenções)."""

    model_class = "AutoModelForSequenceClassification"

    def infer(self, payload: tuple[str, Sequence[Intent]]) -> tuple[str, Workload]:
        text, intents = payload
        template = HYPOTHESES[self.context.language]
        hypotheses = [template.format(i.description) for i in intents]
        batch = self.processor(
            [text] * len(intents), hypotheses, return_tensors="pt", padding=True
        ).to(self.context.device)
        labels = {str(k).lower(): v for k, v in self.model.config.label2id.items()}
        if "entailment" not in labels:
            raise ChainbenchError(f"{self.spec.key}: modelo sem rótulo 'entailment'")
        logits = self.model(**batch).logits
        best = int(logits[:, labels["entailment"]].argmax())
        load = Workload(input_tokens=int(batch["input_ids"].shape[-1]), candidates=len(intents))
        return intents[best].name, load


class DecoderLMRuntime(Runtime):
    """LLM que responde o número da intenção em uma única passada (sem geração).

    Compara os logits dos dígitos na última posição: custo de um só forward,
    inclusive com camadas lidas do disco.
    """

    model_class = "AutoModelForCausalLM"
    supports_layer_streaming = True

    def load_options(self) -> dict[str, Any]:
        if self.resident_layers is None:
            return {}
        device: str | int = 0 if self.context.device == "cuda" else "cpu"
        device_map: dict[str, str | int] = {
            name: device
            for name in ("model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head")
        }
        for index in range(self.spec.layers):
            resident = index < self.resident_layers
            device_map[f"model.layers.{index}"] = device if resident else "disk"
        return {
            "device_map": device_map,
            "offload_folder": str(self.context.offload_dir / self.spec.key),
        }

    def _prompt(self, text: str, intents: Sequence[Intent]) -> str:
        options = "\n".join(f"{n}. {i.description}" for n, i in enumerate(intents, start=1))
        content = PROMPTS[self.context.language].format(options=options, text=text)
        return str(
            self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def infer(self, payload: tuple[str, Sequence[Intent]]) -> tuple[str, Workload]:
        text, intents = payload
        if len(intents) > 9:
            raise ChainbenchError("o interpretador LLM aceita no máximo 9 intenções")
        encode = self.processor
        prompt = encode(self._prompt(text, intents), add_special_tokens=False).input_ids
        digits = [
            encode(str(n), add_special_tokens=False).input_ids[-1]
            for n in range(1, len(intents) + 1)
        ]
        ids = self.context.torch.tensor([prompt], device=self.context.device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0, -1]
        scores = [float(logits[token]) for token in digits]
        best = max(range(len(scores)), key=scores.__getitem__)
        return intents[best].name, Workload(input_tokens=len(prompt))


class VitsRuntime(Runtime):
    """Texto para fala. Devolve a forma de onda."""

    model_class = "VitsModel"

    def infer(self, payload: str) -> tuple[Any, Workload]:
        batch = self.processor(payload, return_tensors="pt").to(self.context.device)
        waveform = self.model(**batch).waveform[0]
        rate = self.model.config.sampling_rate
        return waveform, Workload(audio_seconds=len(waveform) / rate)
