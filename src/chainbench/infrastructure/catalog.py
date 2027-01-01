"""Leitura do catálogo de modelos, cenários e datasets (Repository)."""

from __future__ import annotations

import csv
import sys
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

from chainbench.domain import (
    Intent,
    ModelSpec,
    PipelineSpec,
    Policy,
    Sample,
    Scenario,
    Task,
)
from chainbench.domain.errors import ChainbenchError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DATA_DIR = Path(str(resources.files("chainbench") / "data"))


def read_toml(path: Path) -> dict[str, Any]:
    """Lê um arquivo TOML convertendo falhas em erros de domínio."""
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ChainbenchError(f"não foi possível ler {path}: {error}") from error


def load_models(path: Path = DATA_DIR / "models.toml") -> dict[str, ModelSpec]:
    """Carrega o catálogo de modelos indexado por chave."""
    models: dict[str, ModelSpec] = {}
    for key, raw in read_toml(path).items():
        try:
            models[key] = ModelSpec(key=key, **{**raw, "task": Task(raw["task"])})
        except (KeyError, TypeError, ValueError) as error:
            raise ChainbenchError(f"modelo inválido '{key}': {error}") from error
    return models


def load_samples(path: Path) -> tuple[Sample, ...]:
    """Lê o dataset CSV (colunas: id, text, intent e audio_path opcional)."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return tuple(
            Sample(
                id=row["id"],
                text=row["text"],
                intent=row["intent"],
                audio_path=_resolve_audio(path.parent, row.get("audio_path")),
            )
            for row in rows
        )
    except (OSError, KeyError) as error:
        raise ChainbenchError(f"dataset inválido {path}: {error}") from error


def _resolve_audio(base: Path, value: str | None) -> str | None:
    return str(base / value) if value else None


def scenario_path(name_or_path: str) -> Path:
    """Aceita o nome de um cenário embutido ou um caminho para um TOML."""
    path = Path(name_or_path)
    if path.suffix == ".toml":
        return path
    return DATA_DIR / f"scenario_{name_or_path}.toml"


def load_scenario(name_or_path: str, models: Mapping[str, ModelSpec] | None = None) -> Scenario:
    """Monta um :class:`Scenario` validado."""
    path = scenario_path(name_or_path)
    raw = read_toml(path)
    catalog = dict(models if models is not None else load_models())
    try:
        scenario = Scenario(
            name=raw["name"],
            language=raw["language"],
            dtype=raw["dtype"],
            repetitions=raw["repetitions"],
            seed=raw["seed"],
            latency_budget_s=raw["latency_budget_s"],
            reference_tts=raw["reference_tts"],
            reference_device=raw["reference_device"],
            models=catalog,
            intents=tuple(Intent(**item) for item in raw["intents"]),
            samples=load_samples(path.parent / raw["dataset"]),
            pipelines=tuple(
                PipelineSpec(**{**item, "policy": Policy(item.get("policy", "resident"))})
                for item in raw["pipelines"]
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ChainbenchError(f"cenário inválido {path}: {error}") from error
    return scenario
