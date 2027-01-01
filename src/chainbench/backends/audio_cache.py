"""Cache de áudio do cenário, com síntese sob demanda pelo TTS de referência."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from chainbench.backends.runtimes import Runtime
from chainbench.domain import Scenario
from chainbench.domain.constants import SAMPLE_RATE
from chainbench.infrastructure.audio import read_wav, write_wav


class AudioCache:
    """Lê WAVs do dataset ou sintetiza e reutiliza por amostra."""

    def __init__(
        self,
        models_dir: Path,
        runtime_for: Callable[[Scenario, str], Runtime],
        torch: Any,
    ) -> None:
        self._models_dir = models_dir
        self._runtime_for = runtime_for
        self._torch = torch

    def load(self, scenario: Scenario) -> dict[str, Any]:
        cache = self._models_dir / "audio" / f"{scenario.name}-{scenario.reference_tts}"
        synthesizer: Runtime | None = None
        audio: dict[str, Any] = {}
        for sample in scenario.samples:
            path = Path(sample.audio_path) if sample.audio_path else cache / f"{sample.id}.wav"
            # O texto acompanha o cache para invalidá-lo se o dataset mudar.
            stamp = path.with_suffix(".txt")
            stale = not sample.audio_path and (
                not path.exists() or not stamp.exists() or stamp.read_text() != sample.text
            )
            if stale:
                if synthesizer is None:
                    synthesizer = self._runtime_for(scenario, scenario.reference_tts)
                    synthesizer.load()
                with self._torch.inference_mode():
                    waveform, _ = synthesizer.infer(sample.text)
                write_wav(path, waveform.float().cpu().numpy(), SAMPLE_RATE)
                stamp.write_text(sample.text)
            audio[sample.id] = read_wav(path, SAMPLE_RATE)
        return audio
