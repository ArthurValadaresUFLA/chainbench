"""Leitura e escrita de WAV PCM 16 bits mono."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from chainbench.domain.errors import ChainbenchError


def write_wav(path: Path, samples: Any, rate: int) -> None:
    """Grava amostras em [-1, 1]."""
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def read_wav(path: Path, expected_rate: int) -> Any:
    """Lê um WAV, exigindo o formato esperado (sem reamostragem implícita)."""
    try:
        with wave.open(str(path), "rb") as handle:
            shape = (handle.getnchannels(), handle.getsampwidth(), handle.getframerate())
            frames = handle.readframes(handle.getnframes())
    except (OSError, wave.Error) as error:
        raise ChainbenchError(f"não foi possível ler {path}: {error}") from error
    if shape != (1, 2, expected_rate):
        raise ChainbenchError(f"{path}: use WAV mono, 16 bits, {expected_rate} Hz")
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
