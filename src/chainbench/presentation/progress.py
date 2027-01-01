"""Observadores de progresso (Observer)."""

from __future__ import annotations

from types import TracebackType
from typing import Protocol

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


class ProgressObserver(Protocol):
    """Recebe avisos de avanço da execução."""

    def advance(self, label: str) -> None:
        """Uma unidade de trabalho terminou."""


class NullProgress:
    """Observador que apenas conta (útil em testes)."""

    def __init__(self) -> None:
        self.labels: list[str] = []

    def advance(self, label: str) -> None:
        self.labels.append(label)


class RichProgress:
    """Barra de progresso no terminal."""

    def __init__(self, total: int, console: Console | None = None) -> None:
        self._progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self._task = self._progress.add_task("preparando", total=total)

    def __enter__(self) -> RichProgress:
        self._progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._progress.stop()

    def advance(self, label: str) -> None:
        self._progress.update(self._task, advance=1, description=label)
