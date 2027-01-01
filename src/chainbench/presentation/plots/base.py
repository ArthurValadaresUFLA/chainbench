"""Base dos gráficos SVG (Template Method: cada gráfico só desenha o próprio conteúdo)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from chainbench.analysis.metrics import Interaction, Summary
from chainbench.analysis.projection import Device, Projection
from chainbench.domain import ModelSpec, StageRecord
from chainbench.presentation.plots.theme import BLUE, GRID, INK, MUTED, SURFACE


def pyplot() -> Any:
    """Importa matplotlib sob demanda, configurando o backend sem display."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot


@dataclass(frozen=True)
class PlotData:
    """Tudo o que os gráficos consomem."""

    records: Sequence[StageRecord]
    interactions: Sequence[Interaction]
    summaries: Sequence[Summary]
    projections: Sequence[Projection]
    devices: Sequence[Device]
    models: Mapping[str, ModelSpec]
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
        return bool(data.names)

    @abstractmethod
    def draw(self, axes: Any, data: PlotData) -> None:
        """Desenha o conteúdo."""

    def render(self, data: PlotData, out: Path) -> Path:
        """Esqueleto comum: figura, estilo, desenho e gravação."""
        plt = pyplot()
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

    def available(self, data: PlotData) -> bool:
        return super().available(data) and all(self.values(data, name) for name in data.names)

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
