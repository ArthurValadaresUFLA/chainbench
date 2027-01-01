"""Saídas douradas: protegem o contrato observável antes das refatorações."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import struct
import zlib
from pathlib import Path

import pytest

from chainbench.application.output import write_outputs
from chainbench.domain import Scenario, StageRecord
from chainbench.infrastructure import sysinfo

GOLDEN_DIR = Path(__file__).parent / "golden"
HOST = {
    "sistema": "Linux-golden",
    "arquitetura": "x86_64",
    "placa": "não informado",
    "processador": "CPU de teste",
    "nucleos_fisicos": 4,
    "nucleos_logicos": 8,
    "ram_gb": 16.0,
    "swap_gb": 0.0,
    "disco_livre_gb": 100.0,
    "gpus": ["nenhuma GPU detectada por nvidia-smi"],
    "python": "3.10.0",
    "pacotes": {"chainbench": "teste"},
}
DATE_RE = re.compile(r"<dc:date>.*?</dc:date>", re.DOTALL)
SVG_ID_RE = re.compile(r"\b(p|m|image)([0-9a-f]{10})\b")
PNG_DATA_RE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)")


def _png_digest(encoded: str) -> str:
    """Compara os pixels descomprimidos, ignorando a versão do zlib."""
    data = base64.b64decode(encoded)
    offset, header, idat = 8, b"", []
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            header = payload
        elif kind == b"IDAT":
            idat.append(payload)
    pixels = zlib.decompress(b"".join(idat))
    return f"sha256:{hashlib.sha256(header + pixels).hexdigest()}"


def _normalize_svg(text: str) -> str:
    text = DATE_RE.sub("<dc:date>normalizado</dc:date>", text)
    text = PNG_DATA_RE.sub(lambda m: _png_digest(m.group(1)), text)
    ids: dict[str, str] = {}

    def replace_id(match: re.Match[str]) -> str:
        token, prefix = match.group(0), match.group(1)
        if token not in ids:
            ids[token] = f"{prefix}ID{len(ids) + 1}"
        return ids[token]

    return SVG_ID_RE.sub(replace_id, text)


def _normalize_file(path: Path, out: Path) -> str:
    relative = path.relative_to(out)
    if path.suffix == ".svg":
        return _normalize_svg(path.read_text(encoding="utf-8"))
    if path.name == "context.json":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["gerado_em"] = "<normalizado>"
        return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    text = path.read_text(encoding="utf-8")
    # Caminhos temporários não devem vazar para o contrato dourado.
    text = text.replace(str(out), "<OUT>")
    return text.replace(str(relative), relative.as_posix())


def _snapshot(out: Path) -> dict[str, str]:
    return {
        path.relative_to(out).as_posix(): _normalize_file(path, out)
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }


def _assert_golden(out: Path, name: str) -> None:
    actual = _snapshot(out)
    golden = GOLDEN_DIR / name
    if os.environ.get("UPDATE_GOLDEN") == "1":
        shutil.rmtree(golden, ignore_errors=True)
        for relative, content in actual.items():
            path = golden / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    expected = {
        path.relative_to(golden).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(golden.rglob("*"))
        if path.is_file()
    }
    assert set(actual) == set(expected)
    for relative in sorted(expected):
        assert actual[relative] == expected[relative], f"saída dourada divergente: {relative}"


@pytest.fixture
def fixed_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "collect", lambda: dict(HOST))


def test_analytic_outputs_match_golden(
    scenario: Scenario, records: list[StageRecord], out: Path, fixed_host: None
) -> None:
    write_outputs(out, scenario, "analytic", records, {}, None)
    _assert_golden(out, "analytic")


def test_measured_outputs_match_golden(
    scenario: Scenario, measured: list[StageRecord], out: Path, fixed_host: None
) -> None:
    write_outputs(out, scenario, "hf", measured, {}, None)
    _assert_golden(out, "measured")
