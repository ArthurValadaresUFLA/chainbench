"""Serialização centralizada de dataclasses, Enums e coleções para exportação."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any


def to_plain(value: Any) -> Any:
    """Converte dataclasses (inclusive aninhadas) e Enums em estruturas simples."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    return value


def rows_of(values: Sequence[Any], *, exclude: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Converte itens em linhas de tabela, removendo colunas indesejadas."""
    ignored = set(exclude)
    return [
        {key: item for key, item in to_plain(value).items() if key not in ignored}
        for value in values
    ]


def columns_of(dataclass_type: type[Any], *, exclude: Sequence[str] = ()) -> list[str]:
    """Nomes das colunas de um dataclass, na ordem de declaração."""
    ignored = set(exclude)
    return [field.name for field in fields(dataclass_type) if field.name not in ignored]
