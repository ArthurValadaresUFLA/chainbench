"""Download automático dos modelos do Hugging Face Hub."""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from chainbench.domain import ModelSpec, Scenario, Task
from chainbench.domain.errors import ChainbenchError
from chainbench.presentation.progress import ProgressObserver

KEPT_SUFFIXES = (".json", ".txt", ".model", ".jinja")


def import_optional(name: str) -> Any:
    """Importa uma dependência do extra ``hf`` com mensagem clara se faltar."""
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ChainbenchError(f"'{name}' ausente. Instale com: uv sync --extra hf") from error


def select_files(files: Sequence[str]) -> list[str]:
    """Arquivos da raiz do repositório; prefere safetensors a pickle."""
    root = [f for f in files if "/" not in f]
    weights = [f for f in root if f.endswith(".safetensors")]
    if not weights:
        weights = [f for f in root if f.startswith("pytorch_model") and f.endswith(".bin")]
    if not weights:
        raise ChainbenchError("repositório sem pesos compatíveis")
    return [f for f in root if f.endswith(KEPT_SUFFIXES)] + weights


def required_models(scenario: Scenario) -> list[ModelSpec]:
    """Modelos usados pelos pipelines (e o TTS que sintetiza o dataset)."""
    keys = [p.model_key(task) for p in scenario.pipelines for task in Task]
    keys.append(scenario.reference_tts)
    return [scenario.models[key] for key in dict.fromkeys(keys)]


def model_dir(root: Path, spec: ModelSpec) -> Path:
    """Diretório local de um modelo."""
    return root / spec.key


class ModelDownloader:
    """Baixa cada modelo uma única vez (marcador ``.complete``)."""

    def __init__(self, root: Path, hub: Any = None) -> None:
        self.root = root
        self._hub = hub

    def is_downloaded(self, spec: ModelSpec) -> bool:
        """Verdadeiro se o download anterior terminou."""
        return (model_dir(self.root, spec) / ".complete").exists()

    def download(self, spec: ModelSpec) -> Path:
        """Garante que o modelo esteja em disco."""
        target = model_dir(self.root, spec)
        if self.is_downloaded(spec):
            return target
        hub = self._hub or import_optional("huggingface_hub")
        try:
            files = select_files(hub.list_repo_files(spec.repo_id))
            hub.snapshot_download(spec.repo_id, local_dir=str(target), allow_patterns=files)
        except ChainbenchError:
            raise
        except Exception as error:  # a biblioteca lança tipos variados de rede/HTTP
            raise ChainbenchError(f"falha ao baixar {spec.repo_id}: {error}") from error
        (target / ".complete").touch()
        return target

    def download_all(self, specs: Iterable[ModelSpec], observer: ProgressObserver) -> None:
        """Baixa vários modelos informando o progresso."""
        for spec in specs:
            self.download(spec)
            observer.advance(f"modelo {spec.key}")
