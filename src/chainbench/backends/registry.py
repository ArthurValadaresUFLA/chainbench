"""Registro das famílias de modelo para os runtimes Hugging Face."""

from __future__ import annotations

from chainbench.backends.runtimes import (
    DecoderLMRuntime,
    NliRuntime,
    Runtime,
    VitsRuntime,
    WhisperRuntime,
)

RUNTIMES: dict[str, type[Runtime]] = {
    "whisper": WhisperRuntime,
    "nli": NliRuntime,
    "decoder_lm": DecoderLMRuntime,
    "vits": VitsRuntime,
}
