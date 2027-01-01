"""Registro das famílias de modelo para os runtimes Hugging Face."""

from __future__ import annotations

from chainbench.backends.runtimes import (
    DecoderLMRuntime,
    NliRuntime,
    Runtime,
    VitsRuntime,
    WhisperRuntime,
)
from chainbench.domain.errors import ChainbenchError
from chainbench.domain.families import family_meta

RUNTIMES: dict[str, type[Runtime]] = {
    "whisper": WhisperRuntime,
    "nli": NliRuntime,
    "decoder_lm": DecoderLMRuntime,
    "vits": VitsRuntime,
}


def runtime_for(family: str) -> type[Runtime]:
    """Valida a família e devolve o runtime Hugging Face correspondente."""
    name = family_meta(family).name
    try:
        return RUNTIMES[name]
    except KeyError as error:
        raise ChainbenchError(f"família sem runtime: {family}") from error
