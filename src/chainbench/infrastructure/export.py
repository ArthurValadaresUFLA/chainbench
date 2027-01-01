"""Gravação dos CSVs e dos arquivos de contexto da simulação."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from chainbench.analysis.context import AnalysisContext
from chainbench.analysis.metrics import Interaction, Summary
from chainbench.analysis.projection import Device, Projection
from chainbench.domain import Measurement, ModelSpec, Sample, Scenario, StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.serialization import columns_of, rows_of, to_plain

RESULT_COLUMNS = [
    *columns_of(StageRecord, exclude=("measurement",)),
    *(f"measured_{field.name}" for field in fields(Measurement)),
]


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Grava dicionários homogêneos; linhas vazias exigem colunas explícitas."""
    columns = list(fieldnames) if fieldnames is not None else (list(rows[0]) if rows else [])
    if not columns:
        raise ChainbenchError(f"CSV sem linhas exige colunas explícitas: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _record_row(record: StageRecord) -> dict[str, Any]:
    row = cast(dict[str, Any], to_plain(record))
    measurement = row.pop("measurement") or {}
    for field in fields(Measurement):
        row[f"measured_{field.name}"] = measurement.get(field.name)
    return row


def export_all(
    out: Path,
    scenario: Scenario,
    records: Sequence[StageRecord],
    analysis: AnalysisContext,
    context: Mapping[str, Any],
) -> list[Path]:
    """Gera ``dataset``, ``models``, ``results``, ``interactions``, ``summary``..."""
    out.mkdir(parents=True, exist_ok=True)
    used_models = [m for m in scenario.models.values() if any(r.model == m.key for r in records)]
    tables: dict[str, tuple[list[dict[str, Any]], list[str]]] = {
        "dataset": (rows_of(list(scenario.samples)), columns_of(Sample)),
        "models": (rows_of(used_models), columns_of(ModelSpec)),
        "results": ([_record_row(r) for r in records], RESULT_COLUMNS),
        "interactions": (
            rows_of(list(analysis.interactions)),
            columns_of(Interaction),
        ),
        "summary": (rows_of(list(analysis.summaries)), columns_of(Summary)),
        "projections": (
            rows_of(list(analysis.projections), exclude=("latencies_s",)),
            columns_of(Projection, exclude=("latencies_s",)),
        ),
    }
    paths = [
        write_csv(out / f"{name}.csv", rows, columns) for name, (rows, columns) in tables.items()
    ]
    context_path = out / "context.json"
    context_path.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
    return [*paths, context_path]


def build_context(
    scenario: Scenario,
    backend: str,
    host: Mapping[str, object],
    devices: Sequence[Device],
    failures: Mapping[str, str],
) -> dict[str, Any]:
    """Descrição reprodutível do contexto da simulação."""
    return {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend,
        "cenario": {
            "nome": scenario.name,
            "idioma": scenario.language,
            "dtype_analitico": scenario.dtype,
            "repeticoes": scenario.repetitions,
            "semente": scenario.seed,
            "orcamento_latencia_s": scenario.latency_budget_s,
            "tts_referencia": scenario.reference_tts,
            "dispositivo_referencia": scenario.reference_device,
            "amostras": len(scenario.samples),
        },
        "intencoes": to_plain(scenario.intents),
        "pipelines": to_plain(scenario.pipelines),
        "hospedeiro": dict(host),
        "perfis_de_dispositivo": to_plain(devices),
        "falhas": dict(failures),
    }
