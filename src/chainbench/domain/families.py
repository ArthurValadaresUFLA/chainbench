"""Registro único de metadados das famílias de modelo."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from chainbench.domain.errors import ChainbenchError


@dataclass(frozen=True)
class FamilyMeta:
    """Metadados de uma família: etapa esperada e capacidades."""

    name: str
    task: str
    supports_layer_streaming: bool = False


FAMILIES = MappingProxyType(
    {
        "whisper": FamilyMeta("whisper", "stt"),
        "nli": FamilyMeta("nli", "nlu"),
        "decoder_lm": FamilyMeta("decoder_lm", "nlu", supports_layer_streaming=True),
        "vits": FamilyMeta("vits", "tts"),
    }
)


def family_meta(name: str) -> FamilyMeta:
    """Valida e devolve os metadados da família."""
    try:
        return FAMILIES[name]
    except KeyError as error:
        raise ChainbenchError(f"família desconhecida: {name}") from error
