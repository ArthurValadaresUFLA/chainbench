"""Gravação dos CSVs e dos arquivos de contexto da simulação."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chainbench.analysis.metrics import Summary, interactions
from chainbench.analysis.projection import Device, Projection
from chainbench.domain import Measurement, Scenario, StageRecord


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Grava dicionários homogêneos; valores ``None`` ficam vazios."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _record_row(record: StageRecord) -> dict[str, Any]:
    row = asdict(record)
    row["task"] = record.task.value
    measurement = row.pop("measurement") or {}
    for name in Measurement.__dataclass_fields__:
        row[f"measured_{name}"] = measurement.get(name)
    return row


def export_all(
    out: Path,
    scenario: Scenario,
    records: Sequence[StageRecord],
    summaries: Sequence[Summary],
    projections: Sequence[Projection],
    context: Mapping[str, Any],
) -> list[Path]:
    """Gera ``dataset``, ``models``, ``results``, ``interactions``, ``summary``..."""
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict[str, Any]]] = {
        "dataset": [asdict(s) for s in scenario.samples],
        "models": [
            {**asdict(m), "task": m.task.value}
            for m in scenario.models.values()
            if any(r.model == m.key for r in records)
        ],
        "results": [_record_row(r) for r in records],
        "interactions": [asdict(i) for i in interactions(records)],
        "summary": [asdict(s) for s in summaries],
        "projections": [
            {k: v for k, v in asdict(p).items() if k != "latencies_s"} for p in projections
        ],
    }
    paths = [write_csv(out / f"{name}.csv", rows) for name, rows in tables.items()]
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
        "intencoes": [asdict(i) for i in scenario.intents],
        "pipelines": [{**asdict(p), "policy": p.policy.value} for p in scenario.pipelines],
        "hospedeiro": dict(host),
        "perfis_de_dispositivo": [asdict(d) for d in devices],
        "falhas": dict(failures),
    }
