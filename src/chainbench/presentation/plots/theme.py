"""Paleta e cores compartilhadas pelos gráficos."""

from __future__ import annotations

from chainbench.domain import Task

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE = "#2a78d6"
STAGE_COLORS = {Task.STT: "#2a78d6", Task.NLU: "#1baf7a", Task.TTS: "#eda100"}
