"""Constantes compartilhadas de formato, idioma e prompts."""

from __future__ import annotations

from types import MappingProxyType

SAMPLE_RATE = 16000
DTYPE_BYTES: dict[str, int] = {"fp32": 4, "fp16": 2}
LANGUAGES = MappingProxyType({"en": "english", "pt": "portuguese"})
HYPOTHESES = MappingProxyType({"en": "The user wants {}.", "pt": "O usuário quer {}."})
PROMPTS = MappingProxyType(
    {
        "en": (
            "Classify the command given to an assistive robot.\n{options}\n"
            "Command: {text}\nAnswer only with the option number."
        ),
        "pt": (
            "Classifique o comando dado a um robô assistivo.\n{options}\n"
            "Comando: {text}\nResponda apenas com o número da opção."
        ),
    }
)
