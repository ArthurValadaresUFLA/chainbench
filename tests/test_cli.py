from __future__ import annotations

import runpy
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from chainbench.analysis.metrics import summarize
from chainbench.domain import Scenario, StageRecord
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.download import ModelDownloader
from chainbench.presentation import cli


def invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(cli.main, list(args))
    return result.exit_code, result.output


def test_run_analytic(out: Path) -> None:
    code, output = invoke("run", "-p", "chain-distilled", "-r", "1", "-o", str(out))
    assert code == 0, output
    assert (out / "report.md").exists()


def test_run_rejects_unknown_pipeline(out: Path) -> None:
    code, output = invoke("run", "-p", "nope", "-o", str(out))
    assert code == 1 and "desconhecidos" in output


def test_partial_failure_exits_2(monkeypatch: pytest.MonkeyPatch, out: Path) -> None:
    from chainbench.backends.analytic import AnalyticBackend

    original = AnalyticBackend.prepare

    def prepare(self: AnalyticBackend, pipeline: object, scenario: object) -> None:
        if pipeline.name == "chain-original":  # type: ignore[attr-defined]
            raise MemoryError("sem memória")
        original(self, pipeline, scenario)  # type: ignore[arg-type]

    monkeypatch.setattr(AnalyticBackend, "prepare", prepare)
    code, output = invoke(
        "run", "-p", "chain-distilled", "-p", "chain-original", "-r", "1", "-o", str(out)
    )
    assert code == 2 and "sem memória" in output


def test_download_and_hf_run_use_downloader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(ModelDownloader, "download", lambda self, spec: seen.append(spec.key))
    code, _ = invoke("download", "--models-dir", str(tmp_path))
    assert code == 0 and "qwen-1_5b" in seen
    # Sem os pesos, o backend real falha com mensagem clara.
    code, output = invoke(
        "run",
        "-b",
        "hf",
        "--no-isolate",
        "-p",
        "chain-distilled",
        "--models-dir",
        str(tmp_path),
        "-o",
        str(tmp_path / "o"),
    )
    assert code == 1 and "nenhum pipeline" in output


def test_list_and_sysinfo() -> None:
    code, output = invoke("list")
    assert code == 0 and "large" in output
    code, output = invoke("sysinfo")
    assert code == 0 and "ram_gb" in output


@pytest.mark.parametrize("command", ["list", "download"])
def test_bad_scenario(command: str) -> None:
    code, output = invoke(command, "-s", "xx")
    assert code == 1 and "não foi possível ler" in output


def test_list_and_sysinfo_do_not_load_matplotlib() -> None:
    code = (
        "import sys; from click.testing import CliRunner; "
        "from chainbench.presentation.cli import main; "
        "runner = CliRunner(); "
        "assert runner.invoke(main, ['list']).exit_code == 0; "
        "assert runner.invoke(main, ['sysinfo']).exit_code == 0; "
        "print('matplotlib' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == "False"


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["chainbench", "--help"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("chainbench", run_name="__main__")
    assert stop.value.code == 0


def test_select_pipelines_and_summary_table_direct(
    scenario: Scenario, records: list[StageRecord]
) -> None:
    assert cli.select_pipelines(scenario, []) is scenario
    narrowed = cli.select_pipelines(scenario, ["chain-distilled"])
    assert [p.name for p in narrowed.pipelines] == ["chain-distilled"]
    with pytest.raises(ChainbenchError, match="desconhecidos"):
        cli.select_pipelines(scenario, ["nope"])
    summaries = summarize(records)
    table = cli.summary_table(summaries)
    assert table.row_count == len(summaries)
    buffer = StringIO()
    Console(file=buffer, width=200).print(table)
    assert summaries[0].pipeline in buffer.getvalue()
    assert "—" in buffer.getvalue()
