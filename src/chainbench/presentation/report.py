"""Relatório em Markdown."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from chainbench.analysis.metrics import Summary
from chainbench.analysis.projection import Device, Projection
from chainbench.domain import Scenario

LIMITATIONS = """\
- GFLOPs, tráfego de memória, pico de memória e leitura de disco são **estimativas
  analíticas** de primeira ordem (arquitetura + tamanho da entrada). O custo do TTS é o
  mais grosseiro (igual em todos os pipelines, mas pesa no total).
- A latência por dispositivo é uma **projeção roofline**, não uma medição: ignora
  latência de kernel, aquecimento, limitação térmica e disputa de memória. Os fatores
  de eficiência estão em `devices.toml`; calibre-os com uma execução real na placa.
- Tempos e RSS medidos dependem do hospedeiro. A leitura de disco medida depende do
  cache de páginas. A banda de memória não é medida, apenas estimada.
- O áudio do dataset é sintetizado (salvo se `audio_path` for informado), o que
  tende a favorecer o STT. Valide com gravações reais, no ambiente do robô.
- No LLM, a intenção é lida em uma única passada (número da opção), sem geração.
- A carga inicial dos modelos residentes não entra nos tempos por interação.
- Os braços "large" mantêm STT e TTS pequenos e trocam apenas o modelo de
  interpretação por um maior.
"""


def _fmt(value: float | None, spec: str = ".3g") -> str:
    return "—" if value is None else format(value, spec)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _describe(value: object) -> str:
    if isinstance(value, dict):
        text = ", ".join(f"{k} {v}" for k, v in value.items())
    elif isinstance(value, list):
        text = "; ".join(map(str, value))
    else:
        text = str(value)
    return text.replace("|", "/")


def required_bandwidth(summary: Summary, budget_s: float) -> tuple[float, float]:
    """GB/s de memória e de disco necessários para cumprir o orçamento."""
    return summary.mem_traffic_gb_median / budget_s, summary.disk_gb_median / budget_s


def recommend(
    device: Device, summaries: Sequence[Summary], projections: Sequence[Projection]
) -> str:
    """Entre os que cabem e cumprem o orçamento: maior acerto, depois menor latência."""
    quality = {s.pipeline: s.intent_accuracy for s in summaries}
    viable = [p for p in projections if p.device == device.key and p.fits and p.meets_budget]
    if not viable:
        return "nenhum pipeline cabe na memória e cumpre o orçamento"
    measured = all(quality.get(p.pipeline) is not None for p in viable)
    best = min(
        viable,
        key=lambda p: (-(quality[p.pipeline] or 0.0) if measured else 0.0, p.median_s),
    )
    basis = "maior acerto" if measured else "menor latência; qualidade não medida"
    return f"**{best.pipeline}** ({best.median_s:.2f} s; critério: {basis})"


class ReportBuilder:
    """Monta o relatório em seções independentes, preservando a ordem do documento."""

    def __init__(
        self,
        out: Path,
        scenario: Scenario,
        backend: str,
        host: Mapping[str, object],
        summaries: Sequence[Summary],
        projections: Sequence[Projection],
        devices: Sequence[Device],
        charts: Sequence[tuple[str, Path]],
        failures: Mapping[str, str],
    ) -> None:
        self.out = out
        self.scenario = scenario
        self.backend = backend
        self.host = host
        self.summaries = summaries
        self.projections = projections
        self.devices = devices
        self.charts = charts
        self.failures = failures

    def header(self) -> list[str]:
        parts = [
            f"# Comparativo de pipelines — {self.scenario.name}",
            f"Backend: `{self.backend}` · {len(self.scenario.samples)} amostras × "
            f"{self.scenario.repetitions} repetições · "
            f"orçamento {self.scenario.latency_budget_s:g} s",
        ]
        if self.backend == "analytic":
            parts.append(
                "> **Execução analítica:** nenhum modelo foi executado. Não há tempo, CPU nem "
                "qualidade medidos. Use `--backend hf` para medir."
            )
        return parts

    def host_section(self) -> list[str]:
        rows = [[k, _describe(v)] for k, v in self.host.items()]
        return ["## Dispositivo que executou", _table(["Item", "Valor"], rows)]

    def hardware_section(self) -> list[str]:
        rows = [
            [
                s.pipeline,
                _fmt(s.gflops_median),
                _fmt(s.peak_mem_gb),
                _fmt(s.mem_traffic_gb_median),
                _fmt(s.disk_gb_median),
                *(_fmt(v) for v in required_bandwidth(s, self.scenario.latency_budget_s)),
            ]
            for s in self.summaries
        ]
        return [
            "## Métricas independentes de hardware (por interação, mediana)",
            _table(
                [
                    "Pipeline",
                    "GFLOPs",
                    "Pico mem. GB",
                    "Memória GB",
                    "Disco GB",
                    "Banda mem. GB/s*",
                    "Banda disco GB/s*",
                ],
                rows,
            ),
            "\\* banda mínima sustentada para cumprir o orçamento de latência.",
        ]

    def measured_section(self) -> list[str]:
        if self.backend == "analytic":
            return []
        rows = [
            [
                s.pipeline,
                _fmt(s.wall_s_median),
                _fmt(s.wall_s_p95),
                _fmt(s.cpu_s_median),
                _fmt(s.peak_rss_mb, ".0f"),
                _fmt(s.gpu_peak_mb, ".0f"),
                _fmt(s.disk_read_mb_median),
                _fmt(s.measured_gflops_median),
                _fmt(s.wer_mean, ".1%"),
                _fmt(s.intent_accuracy, ".1%"),
            ]
            for s in self.summaries
        ]
        return [
            "## Medições no hospedeiro e qualidade",
            _table(
                [
                    "Pipeline",
                    "Tempo s",
                    "p95 s",
                    "CPU s",
                    "RSS MB",
                    "GPU MB",
                    "Disco MB",
                    "GFLOPs contados†",
                    "WER",
                    "Acerto",
                ],
                rows,
            ),
            "† contados pelo PyTorch só na primeira amostra de cada modelo; servem para "
            "conferir a estimativa analítica em `results.csv`.",
        ]

    def decision_section(self) -> list[str]:
        rows = [
            [
                d.name,
                "sim" if d.verified else "não (confirme)",
                recommend(d, self.summaries, self.projections),
            ]
            for d in self.devices
        ]
        return [
            "## Decisão por placa Jetson",
            _table(["Dispositivo", "Especificação conferida?", "Recomendação"], rows),
        ]

    def failures_section(self) -> list[str]:
        if not self.failures:
            return []
        lines = "\n".join(
            f"- `{k}`: {(v.strip().splitlines() or ['sem mensagem'])[-1]}"
            for k, v in self.failures.items()
        )
        return ["## Pipelines que falharam", lines]

    def charts_section(self) -> list[str]:
        images = [
            f"![{title}]({path.relative_to(self.out).as_posix()})" for title, path in self.charts
        ]
        return ["## Gráficos", *images]

    def limitations_section(self) -> list[str]:
        return ["## Limitações", LIMITATIONS]

    def sections(self) -> list[list[str]]:
        """Todas as seções na ordem de montagem do documento."""
        return [
            self.header(),
            self.host_section(),
            self.hardware_section(),
            self.measured_section(),
            self.decision_section(),
            self.failures_section(),
            self.charts_section(),
            self.limitations_section(),
        ]

    def build(self) -> str:
        """Concatena os blocos das seções com linhas em branco."""
        return "\n\n".join(block for section in self.sections() for block in section) + "\n"


def write_report(
    out: Path,
    scenario: Scenario,
    backend: str,
    host: Mapping[str, object],
    summaries: Sequence[Summary],
    projections: Sequence[Projection],
    devices: Sequence[Device],
    charts: Sequence[tuple[str, Path]],
    failures: Mapping[str, str],
) -> Path:
    """Grava ``report.md`` e devolve o caminho."""
    builder = ReportBuilder(
        out, scenario, backend, host, summaries, projections, devices, charts, failures
    )
    path = out / "report.md"
    path.write_text(builder.build(), encoding="utf-8")
    return path
