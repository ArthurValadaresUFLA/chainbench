"""Gráficos SVG (Template Method: cada gráfico só desenha o próprio conteúdo)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import NullFormatter, ScalarFormatter

from chainbench.analysis.metrics import Interaction, Summary, interactions
from chainbench.analysis.projection import Device, Projection
from chainbench.domain import ModelSpec, StageRecord, Task

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE = "#2a78d6"
STAGE_COLORS = {Task.STT: "#2a78d6", Task.NLU: "#1baf7a", Task.TTS: "#eda100"}


@dataclass(frozen=True)
class PlotData:
    """Tudo o que os gráficos consomem."""

    records: Sequence[StageRecord]
    summaries: Sequence[Summary]
    projections: Sequence[Projection]
    devices: Sequence[Device]
    models: dict[str, ModelSpec]
    reference_device: str
    budget_s: float

    @property
    def names(self) -> list[str]:
        """Pipelines na ordem de execução."""
        return [s.pipeline for s in self.summaries]


class Chart(ABC):
    """Gráfico salvo como ``<name>.svg``."""

    name: ClassVar[str]
    title: ClassVar[str]

    def available(self, data: PlotData) -> bool:
        """Se há dados para este gráfico."""
        return True

    @abstractmethod
    def draw(self, axes: Any, data: PlotData) -> None:
        """Desenha o conteúdo."""

    def render(self, data: PlotData, out: Path) -> Path:
        """Esqueleto comum: figura, estilo, desenho e gravação."""
        figure, axes = plt.subplots(figsize=(10, max(4.0, 0.48 * len(data.names) + 1.6)))
        figure.patch.set_facecolor(SURFACE)
        axes.set_facecolor(SURFACE)
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color(GRID)
        axes.tick_params(colors=MUTED, length=0)
        self.draw(axes, data)
        axes.set_title(self.title, loc="left", color=INK, fontsize=12, pad=14)
        path = out / f"{self.name}.svg"
        figure.savefig(path, format="svg", bbox_inches="tight")
        plt.close(figure)
        return path


class BoxChart(Chart):
    """Distribuição por pipeline de um valor de cada interação."""

    xlabel: ClassVar[str]

    @abstractmethod
    def values(self, data: PlotData, pipeline: str) -> list[float]:
        """Amostra da distribuição."""

    def draw(self, axes: Any, data: PlotData) -> None:
        series = [self.values(data, name) for name in data.names]
        axes.boxplot(
            series,
            orientation="horizontal",
            patch_artist=True,
            boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE},
            medianprops={"color": INK, "linewidth": 2},
            whiskerprops={"color": BLUE},
            capprops={"color": BLUE},
            flierprops={"markeredgecolor": BLUE},
        )
        axes.set_yticks(range(1, len(data.names) + 1), data.names)
        axes.invert_yaxis()
        axes.set_xlabel(self.xlabel, color=MUTED)
        axes.grid(axis="x", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)


def _per_interaction(data: PlotData, pipeline: str, field: str) -> list[float]:
    found: list[Interaction] = [i for i in interactions(data.records) if i.pipeline == pipeline]
    return [v for v in (getattr(i, field) for i in found) if v is not None]


class GflopsBox(BoxChart):
    name = "boxplot_gflops"
    title = "Bilhões de operações por interação"
    xlabel = "GFLOPs (analítico)"

    def values(self, data: PlotData, pipeline: str) -> list[float]:
        return _per_interaction(data, pipeline, "gflops")


class LatencyBox(BoxChart):
    name = "boxplot_latencia_projetada"
    title = "Latência projetada no dispositivo de referência"
    xlabel = "segundos (modelo roofline)"

    def values(self, data: PlotData, pipeline: str) -> list[float]:
        for item in data.projections:
            if item.pipeline == pipeline and item.device == data.reference_device:
                return list(item.latencies_s)
        return []

    def draw(self, axes: Any, data: PlotData) -> None:
        super().draw(axes, data)
        axes.axvline(data.budget_s, color=MUTED, linestyle="--", linewidth=1)
        axes.annotate(
            f"orçamento {data.budget_s:g} s",
            (data.budget_s, 0.02),
            xycoords=("data", "axes fraction"),
            color=MUTED,
            fontsize=8,
        )


class MeasuredBox(BoxChart):
    """Boxplot de grandezas medidas; omitido quando não há medição."""

    field: ClassVar[str]

    def available(self, data: PlotData) -> bool:
        return all(self.values(data, name) for name in data.names)

    def values(self, data: PlotData, pipeline: str) -> list[float]:
        return _per_interaction(data, pipeline, self.field)


class WallBox(MeasuredBox):
    name = "boxplot_tempo_medido"
    title = "Tempo de parede medido no hospedeiro"
    xlabel = "segundos"
    field = "wall_s"


class CpuBox(MeasuredBox):
    name = "boxplot_cpu_medido"
    title = "Tempo de CPU medido no hospedeiro"
    xlabel = "segundos de CPU"
    field = "cpu_s"


class RssBox(MeasuredBox):
    name = "boxplot_rss_medido"
    title = "Pico de memória residente (RSS) medido"
    xlabel = "MB"
    field = "peak_rss_mb"


class DiskReadBox(MeasuredBox):
    name = "boxplot_disco_medido"
    title = "Leitura de disco medida por interação"
    xlabel = "MB"
    field = "disk_read_mb"


class StackedStageChart(Chart):
    """Barras empilhadas por etapa de um campo do registro (mediana por pipeline)."""

    field: ClassVar[str]
    xlabel: ClassVar[str]

    def draw(self, axes: Any, data: PlotData) -> None:
        left = [0.0] * len(data.names)
        for task, color in STAGE_COLORS.items():
            widths = []
            for name in data.names:
                values = sorted(
                    getattr(r, self.field)
                    for r in data.records
                    if r.pipeline == name and r.task is task
                )
                widths.append(values[len(values) // 2])
            axes.barh(
                data.names,
                widths,
                left=left,
                color=color,
                height=0.6,
                edgecolor=SURFACE,
                linewidth=1.5,
                label=task.value.upper(),
            )
            left = [a + b for a, b in zip(left, widths, strict=True)]
        for row, total in enumerate(left):
            axes.annotate(f" {total:.3g}", (total, row), va="center", color=MUTED, fontsize=8)
        axes.invert_yaxis()
        axes.set_xlabel(self.xlabel, color=MUTED)
        axes.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))


class GflopsStages(StackedStageChart):
    name = "gflops_por_etapa"
    title = "Operações por etapa"
    field = "gflops"
    xlabel = "GFLOPs"


class MemoryTraffic(StackedStageChart):
    name = "banda_memoria"
    title = "Dados movidos da memória por interação"
    field = "mem_traffic_gb"
    xlabel = "GB"


class DiskTraffic(StackedStageChart):
    name = "banda_disco"
    title = "Dados lidos do disco por interação (regime permanente)"
    field = "disk_gb"
    xlabel = "GB"


class PeakMemory(Chart):
    name = "pico_memoria"
    title = "Pico de memória estimado e capacidade útil dos dispositivos"

    def draw(self, axes: Any, data: PlotData) -> None:
        peaks = [s.peak_mem_gb for s in data.summaries]
        axes.barh(data.names, peaks, color=BLUE, height=0.6)
        for row, peak in enumerate(peaks):
            axes.annotate(f" {peak:.2f}", (peak, row), va="center", color=MUTED, fontsize=8)
        capacities: dict[float, list[str]] = {}
        for device in data.devices:
            capacities.setdefault(device.usable_memory_gb, []).append(device.key)
        limit = max(peaks) * 1.6
        for capacity, keys in capacities.items():
            if capacity <= limit:
                axes.axvline(capacity, color=MUTED, linestyle="--", linewidth=1)
                axes.annotate(
                    ", ".join(keys),
                    (capacity, 1.0),
                    xycoords=("data", "axes fraction"),
                    rotation=90,
                    va="top",
                    ha="right",
                    color=MUTED,
                    fontsize=7,
                )
        axes.invert_yaxis()
        axes.set_xlabel("GB", color=MUTED)


class LatencyHeatmap(Chart):
    name = "mapa_dispositivos"
    title = "Latência mediana projetada (s); × = não cabe na memória"

    def draw(self, axes: Any, data: PlotData) -> None:
        devices = [d.key for d in data.devices]
        table = {(p.pipeline, p.device): p for p in data.projections}
        matrix = [[table[name, d].median_s for d in devices] for name in data.names]
        low = min(min(row) for row in matrix)
        high = max(max(row) for row in matrix)
        cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#2a78d6", "#0d366b"])
        norm = LogNorm(vmin=low, vmax=max(high, low * 1.01))
        axes.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        axes.set_xticks(range(len(devices)), devices, rotation=20, ha="right")
        axes.set_yticks(range(len(data.names)), data.names)
        for row, name in enumerate(data.names):
            for column, device in enumerate(devices):
                item = table[name, device]
                label = f"{item.median_s:.2f}" + ("" if item.fits else " ×")
                color = "white" if norm(item.median_s) > 0.4 else INK
                axes.text(column, row, label, ha="center", va="center", color=color, fontsize=8)


class TradeOff(Chart):
    name = "custo_vs_memoria"
    title = "Operações × memória (quanto mais perto da origem, melhor)"

    def draw(self, axes: Any, data: PlotData) -> None:
        for index, summary in enumerate(data.summaries, start=1):
            point = (summary.peak_mem_gb, summary.gflops_median)
            axes.scatter(*point, s=170, color=BLUE, edgecolors=SURFACE, linewidths=2)
            axes.annotate(str(index), point, ha="center", va="center", color="white", fontsize=8)
        key = "\n".join(f"{i}  {n}" for i, n in enumerate(data.names, start=1))
        axes.text(1.02, 1.0, key, transform=axes.transAxes, va="top", color=MUTED, fontsize=9)
        axes.set_xscale("log")
        axes.set_yscale("log")
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
        axes.set_xticks([0.25, 0.5, 1, 2, 4])
        axes.set_yticks([100, 200, 300, 500])
        axes.set_xlabel("pico de memória (GB)", color=MUTED)
        axes.set_ylabel("GFLOPs por interação", color=MUTED)
        axes.grid(color=GRID, linewidth=0.8)


class ModelSizes(Chart):
    name = "tamanho_modelos"
    title = "Tamanho dos modelos (azul escuro = destilado)"

    def draw(self, axes: Any, data: PlotData) -> None:
        used = sorted(
            (data.models[k] for k in {r.model for r in data.records}),
            key=lambda m: (m.task.value, m.params_m),
        )
        labels = [f"{m.task.value.upper()} · {m.key}" for m in used]
        colors = ["#0d366b" if m.distilled else "#86b6ef" for m in used]
        axes.barh(labels, [m.params_m for m in used], color=colors, height=0.6)
        for row, model in enumerate(used):
            tag = " destilado" if model.distilled else ""
            axes.annotate(
                f" {model.params_m:g} M{tag}",
                (model.params_m, row),
                va="center",
                color=MUTED,
                fontsize=8,
            )
        axes.set_xscale("log")
        axes.invert_yaxis()
        axes.set_xlabel("milhões de parâmetros (escala log)", color=MUTED)


class QualityChart(Chart):
    """Barras de uma métrica de qualidade; omitidas sem execução real."""

    field: ClassVar[str]
    xlabel: ClassVar[str]

    def available(self, data: PlotData) -> bool:
        return all(getattr(s, self.field) is not None for s in data.summaries)

    def draw(self, axes: Any, data: PlotData) -> None:
        values = [100 * getattr(s, self.field) for s in data.summaries]
        axes.barh(data.names, values, color=BLUE, height=0.6)
        for row, value in enumerate(values):
            axes.annotate(f" {value:.1f}%", (value, row), va="center", color=MUTED, fontsize=8)
        axes.invert_yaxis()
        axes.set_xlabel(self.xlabel, color=MUTED)


class AccuracyChart(QualityChart):
    name = "acerto_intencao"
    title = "Acerto de intenção de ponta a ponta"
    field = "intent_accuracy"
    xlabel = "% (maior é melhor)"


class WerChart(QualityChart):
    name = "erro_transcricao"
    title = "Taxa de erro por palavra (WER)"
    field = "wer_mean"
    xlabel = "% (menor é melhor)"


CHARTS: tuple[type[Chart], ...] = (
    GflopsBox,
    LatencyBox,
    WallBox,
    CpuBox,
    RssBox,
    DiskReadBox,
    GflopsStages,
    MemoryTraffic,
    DiskTraffic,
    PeakMemory,
    LatencyHeatmap,
    TradeOff,
    ModelSizes,
    AccuracyChart,
    WerChart,
)


def render_all(data: PlotData, out: Path) -> list[tuple[str, Path]]:
    """Gera os gráficos aplicáveis e devolve (título, caminho)."""
    out.mkdir(parents=True, exist_ok=True)
    rendered = []
    for chart_class in CHARTS:
        chart = chart_class()
        if chart.available(data):
            rendered.append((chart.title, chart.render(data, out)))
    return rendered
