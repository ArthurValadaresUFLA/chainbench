"""Qualidade (WER, acerto de intenção) e agregação estatística."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from chainbench.domain import StageRecord


def normalize(text: str) -> list[str]:
    """Palavras em minúsculas, sem pontuação."""
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Distância de edição entre palavras dividida pelo tamanho da referência."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return float(bool(hyp))
    previous = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, start=1):
        current = [i]
        for j, got in enumerate(hyp, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (expected != got))
            )
        previous = current
    return previous[-1] / len(ref)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Percentil com interpolação linear."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class Interaction:
    """Soma das etapas de uma interação completa (STT -> NLU -> TTS)."""

    pipeline: str
    sample_id: str
    repetition: int
    gflops: float
    mem_traffic_gb: float
    disk_gb: float
    peak_mem_gb: float
    wall_s: float | None
    cpu_s: float | None
    peak_rss_mb: float | None
    disk_read_mb: float | None
    gpu_peak_mb: float | None
    measured_gflops: float | None
    wer: float | None
    intent_ok: bool | None


@dataclass(frozen=True)
class Summary:
    """Resumo por pipeline. ``None`` significa "não medido"."""

    pipeline: str
    interactions: int
    gflops_median: float
    mem_traffic_gb_median: float
    disk_gb_median: float
    peak_mem_gb: float
    wall_s_median: float | None
    wall_s_p95: float | None
    cpu_s_median: float | None
    peak_rss_mb: float | None
    disk_read_mb_median: float | None
    gpu_peak_mb: float | None
    measured_gflops_median: float | None
    wer_mean: float | None
    intent_accuracy: float | None


def _present(values: Iterable[float | None]) -> list[float]:
    return [v for v in values if v is not None]


def _total(values: Iterable[float | None]) -> float | None:
    found = _present(values)
    return sum(found) if found else None


def _maximum(values: Iterable[float | None]) -> float | None:
    found = _present(values)
    return max(found) if found else None


def _median(values: Iterable[float | None]) -> float | None:
    found = _present(values)
    return statistics.median(found) if found else None


def _mean(values: Iterable[float | None]) -> float | None:
    found = _present(values)
    return statistics.fmean(found) if found else None


def interactions(records: Sequence[StageRecord]) -> list[Interaction]:
    """Agrupa registros de etapa por (pipeline, amostra, repetição)."""
    groups: dict[tuple[str, str, int], list[StageRecord]] = defaultdict(list)
    for record in records:
        groups[(record.pipeline, record.sample_id, record.repetition)].append(record)
    result = []
    for (pipeline, sample_id, repetition), stages in groups.items():
        measured = [s.measurement for s in stages if s.measurement is not None]
        wers = _present(s.wer for s in stages)
        hits = [s.intent_ok for s in stages if s.intent_ok is not None]
        result.append(
            Interaction(
                pipeline=pipeline,
                sample_id=sample_id,
                repetition=repetition,
                gflops=sum(s.gflops for s in stages),
                mem_traffic_gb=sum(s.mem_traffic_gb for s in stages),
                disk_gb=sum(s.disk_gb for s in stages),
                peak_mem_gb=max(s.peak_mem_gb for s in stages),
                wall_s=_total(m.wall_s for m in measured),
                cpu_s=_total(m.cpu_s for m in measured),
                peak_rss_mb=_maximum(m.peak_rss_mb for m in measured),
                disk_read_mb=_total(m.disk_read_mb for m in measured),
                gpu_peak_mb=_maximum(m.gpu_peak_mb for m in measured),
                measured_gflops=_total(m.gflops for m in measured),
                wer=wers[0] if wers else None,
                intent_ok=hits[0] if hits else None,
            )
        )
    return result


def summarize(records: Sequence[StageRecord]) -> list[Summary]:
    """Um :class:`Summary` por pipeline, na ordem de execução."""
    return summarize_interactions(interactions(records))


def summarize_interactions(items: Sequence[Interaction]) -> list[Summary]:
    """Resume interações já agrupadas, sem reagrupar os registros."""
    groups: dict[str, list[Interaction]] = defaultdict(list)
    for item in items:
        groups[item.pipeline].append(item)
    summaries = []
    for pipeline, items in groups.items():
        walls = _present(i.wall_s for i in items)
        summaries.append(
            Summary(
                pipeline=pipeline,
                interactions=len(items),
                gflops_median=statistics.median(i.gflops for i in items),
                mem_traffic_gb_median=statistics.median(i.mem_traffic_gb for i in items),
                disk_gb_median=statistics.median(i.disk_gb for i in items),
                peak_mem_gb=max(i.peak_mem_gb for i in items),
                wall_s_median=_median(walls),
                wall_s_p95=percentile(walls, 0.95) if walls else None,
                cpu_s_median=_median(i.cpu_s for i in items),
                peak_rss_mb=_maximum(i.peak_rss_mb for i in items),
                disk_read_mb_median=_median(i.disk_read_mb for i in items),
                gpu_peak_mb=_maximum(i.gpu_peak_mb for i in items),
                measured_gflops_median=_median(i.measured_gflops for i in items),
                wer_mean=_mean(i.wer for i in items),
                intent_accuracy=_mean(
                    None if i.intent_ok is None else float(i.intent_ok) for i in items
                ),
            )
        )
    return summaries
