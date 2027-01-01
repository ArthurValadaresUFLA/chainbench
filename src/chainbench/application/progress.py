"""Contrato de progresso e observador no-op (sem dependência de terminal)."""

from __future__ import annotations

from typing import Protocol


class ProgressObserver(Protocol):
    """Recebe avisos de avanço da execução."""

    def advance(self, label: str) -> None:
        """Uma unidade de trabalho terminou."""


class NullProgress:
    """Observador que apenas registra os rótulos (útil em testes)."""

    def __init__(self) -> None:
        self.labels: list[str] = []

    def advance(self, label: str) -> None:
        self.labels.append(label)
