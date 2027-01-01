"""Projeção "roofline" das métricas sobre perfis de dispositivos Jetson."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from chainbench.domain import StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.catalog import DATA_DIR, read_toml


@dataclass(frozen=True)
class Device:
    """Capacidades de pico de um dispositivo e fatores de aproveitamento."""

    key: str
    name: str
    memory_gb: float
    usable_memory_gb: float
    tflops_fp16: float
    bandwidth_gbs: float
    disk_gbs: float
    compute_efficiency: float
    bandwidth_efficiency: float
    verified: bool

    def __post_init__(self) -> None:
        positive = {
            "memory_gb": self.memory_gb,
            "usable_memory_gb": self.usable_memory_gb,
            "tflops_fp16": self.tflops_fp16,
            "bandwidth_gbs": self.bandwidth_gbs,
            "disk_gbs": self.disk_gbs,
            "compute_efficiency": self.compute_efficiency,
            "bandwidth_efficiency": self.bandwidth_efficiency,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ChainbenchError(f"dispositivo {self.key}: campos não positivos: {invalid}")

    def stage_seconds(self, record: StageRecord) -> float:
        """Tempo mínimo: o maior entre computar e mover dados, mais o disco."""
        compute = record.gflops / (self.tflops_fp16 * 1000 * self.compute_efficiency)
        memory = record.mem_traffic_gb / (self.bandwidth_gbs * self.bandwidth_efficiency)
        return max(compute, memory) + record.disk_gb / self.disk_gbs


@dataclass(frozen=True)
class Projection:
    """Resultado projetado de um pipeline em um dispositivo."""

    device: str
    pipeline: str
    latencies_s: tuple[float, ...]
    median_s: float
    peak_mem_gb: float
    fits: bool
    meets_budget: bool


def load_devices(path: Path = DATA_DIR / "devices.toml") -> list[Device]:
    """Lê os perfis de dispositivo."""
    try:
        return [Device(key=key, **raw) for key, raw in read_toml(path).items()]
    except TypeError as error:
        raise ChainbenchError(f"perfil de dispositivo inválido: {error}") from error


def _group_by_interaction(
    records: Sequence[StageRecord],
) -> dict[str, list[list[StageRecord]]]:
    grouped: dict[str, dict[tuple[str, int], list[StageRecord]]] = {}
    for record in records:
        by_interaction = grouped.setdefault(record.pipeline, {})
        by_interaction.setdefault((record.sample_id, record.repetition), []).append(record)
    return {pipeline: list(stages.values()) for pipeline, stages in grouped.items()}


def project(
    records: Sequence[StageRecord], devices: Sequence[Device], budget_s: float
) -> list[Projection]:
    """Projeta cada pipeline em cada dispositivo."""
    grouped = _group_by_interaction(records)
    peaks = {
        pipeline: max(record.peak_mem_gb for stages in interactions for record in stages)
        for pipeline, interactions in grouped.items()
    }
    projections = []
    for device in devices:
        for pipeline, interactions in grouped.items():
            latencies = tuple(
                sum(device.stage_seconds(record) for record in stages) for stages in interactions
            )
            ordered = sorted(latencies)
            median = (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2
            peak = peaks[pipeline]
            projections.append(
                Projection(
                    device=device.key,
                    pipeline=pipeline,
                    latencies_s=latencies,
                    median_s=median,
                    peak_mem_gb=peak,
                    fits=peak <= device.usable_memory_gb,
                    meets_budget=median <= budget_s,
                )
            )
    return projections
