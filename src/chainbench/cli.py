"""Interface de linha de comando."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from chainbench import export, plots, report, sysinfo
from chainbench.backends import BACKENDS, BackendConfig
from chainbench.catalog import load_scenario
from chainbench.domain import Scenario, StageRecord
from chainbench.download import ModelDownloader, required_models
from chainbench.errors import ChainbenchError
from chainbench.metrics import Summary, summarize
from chainbench.progress import RichProgress
from chainbench.projection import load_devices, project
from chainbench.runner import BenchmarkRunner

scenario_option = click.option(
    "--scenario", "-s", default="en", show_default=True, help="'en', 'pt' ou caminho .toml."
)
models_option = click.option(
    "--models-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("models"),
    show_default=True,
)


def select_pipelines(scenario: Scenario, names: Sequence[str]) -> Scenario:
    """Restringe o cenário aos pipelines pedidos."""
    if not names:
        return scenario
    unknown = sorted(set(names) - {p.name for p in scenario.pipelines})
    if unknown:
        raise ChainbenchError(f"pipelines desconhecidos: {unknown}")
    return replace(scenario, pipelines=tuple(p for p in scenario.pipelines if p.name in names))


def write_outputs(
    out: Path,
    scenario: Scenario,
    backend: str,
    records: Sequence[StageRecord],
    failures: dict[str, str],
    devices_file: Path | None,
) -> list[Summary]:
    """Gera CSVs, contexto, gráficos e relatório."""
    devices = load_devices(devices_file) if devices_file else load_devices()
    if scenario.reference_device not in {d.key for d in devices}:
        raise ChainbenchError(f"dispositivo de referência ausente: {scenario.reference_device}")
    summaries = summarize(records)
    projections = project(records, devices, scenario.latency_budget_s)
    host = sysinfo.collect()
    context = export.build_context(scenario, backend, host, devices, failures)
    export.export_all(out, scenario, records, summaries, projections, context)
    data = plots.PlotData(
        records,
        summaries,
        projections,
        devices,
        scenario.models,
        scenario.reference_device,
        scenario.latency_budget_s,
    )
    charts = plots.render_all(data, out / "charts")
    report.write_report(
        out, scenario, backend, host, summaries, projections, devices, charts, failures
    )
    return summaries


def summary_table(summaries: Sequence[Summary]) -> Table:
    """Tabela resumida para o terminal."""
    table = Table(title="Resumo por interação")
    table.add_column("pipeline")
    for column in ("GFLOPs", "pico GB", "mem GB", "disco GB", "tempo s", "acerto"):
        table.add_column(column, justify="right")
    for s in summaries:
        table.add_row(
            s.pipeline,
            f"{s.gflops_median:.1f}",
            f"{s.peak_mem_gb:.2f}",
            f"{s.mem_traffic_gb_median:.1f}",
            f"{s.disk_gb_median:.2f}",
            "—" if s.wall_s_median is None else f"{s.wall_s_median:.2f}",
            "—" if s.intent_accuracy is None else f"{s.intent_accuracy:.0%}",
        )
    return table


@click.group()
@click.version_option(package_name="chainbench", prog_name="chainbench")
def main() -> None:
    """Compara cadeias de modelos pequenos com um modelo maior em carga dinâmica."""


@main.command()
@scenario_option
@models_option
@click.option("--backend", "-b", type=click.Choice(BACKENDS), default="analytic", show_default=True)
@click.option(
    "--out", "-o", type=click.Path(path_type=Path, file_okay=False), default=Path("results")
)
@click.option("--pipeline", "-p", "names", multiple=True, help="Repita para escolher vários.")
@click.option("--repetitions", "-r", type=click.IntRange(min=1))
@click.option("--device", type=click.Choice(["auto", "cpu", "cuda"]), default="auto")
@click.option("--isolate/--no-isolate", default=None, help="Um processo por pipeline (padrão: hf).")
@click.option("--count-flops/--no-count-flops", default=True)
@click.option("--devices-file", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def run(
    scenario: str,
    models_dir: Path,
    backend: str,
    out: Path,
    names: tuple[str, ...],
    repetitions: int | None,
    device: str,
    isolate: bool | None,
    count_flops: bool,
    devices_file: Path | None,
) -> None:
    """Executa o comparativo e gera o relatório."""
    console = Console()
    try:
        loaded = select_pipelines(load_scenario(scenario), names)
        if repetitions:
            loaded = replace(loaded, repetitions=repetitions)
        if backend == "hf":
            specs = required_models(loaded)
            with RichProgress(len(specs), console) as progress:
                ModelDownloader(models_dir).download_all(specs, progress)
        total = len(loaded.pipelines) * len(loaded.samples) * loaded.repetitions
        config = BackendConfig(backend, models_dir, device, count_flops)
        with RichProgress(total, console) as progress:
            runner = BenchmarkRunner(
                config, backend == "hf" if isolate is None else isolate, progress
            )
            records = runner.run(loaded)
        summaries = write_outputs(out, loaded, backend, records, runner.failures, devices_file)
    except ChainbenchError as error:
        raise click.ClickException(str(error)) from error
    console.print(summary_table(summaries))
    for name, message in runner.failures.items():
        console.print(f"falhou: {name}: {message}", markup=False)
    console.print(f"Relatório: {out / 'report.md'}", markup=False)
    if runner.failures:
        raise SystemExit(2)


@main.command()
@scenario_option
@models_option
def download(scenario: str, models_dir: Path) -> None:
    """Baixa os modelos do cenário."""
    try:
        specs = required_models(load_scenario(scenario))
        with RichProgress(len(specs), Console()) as progress:
            ModelDownloader(models_dir).download_all(specs, progress)
    except ChainbenchError as error:
        raise click.ClickException(str(error)) from error


@main.command("list")
@scenario_option
def list_pipelines(scenario: str) -> None:
    """Lista os pipelines de um cenário."""
    try:
        loaded = load_scenario(scenario)
    except ChainbenchError as error:
        raise click.ClickException(str(error)) from error
    table = Table(title=loaded.name)
    for column in ("pipeline", "STT", "NLU", "TTS", "política"):
        table.add_column(column)
    for p in loaded.pipelines:
        table.add_row(p.name, p.stt, p.nlu, p.tts, p.policy.value)
    Console().print(table)


@main.command("sysinfo")
def show_sysinfo() -> None:
    """Mostra as especificações deste dispositivo."""
    for key, value in sysinfo.collect().items():
        click.echo(f"{key}: {value}")
