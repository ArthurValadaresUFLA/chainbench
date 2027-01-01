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


def _measured_section(summaries: Sequence[Summary]) -> list[str]:
    parts: list[str] = []
    parts.append("## Medições no hospedeiro e qualidade")
    parts.append(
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
            [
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
                for s in summaries
            ],
        )
    )
    parts.append(
        "† contados pelo PyTorch só na primeira amostra de cada modelo; servem para "
        "conferir a estimativa analítica em `results.csv`."
    )
    return parts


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
    parts = [f"# Comparativo de pipelines — {scenario.name}"]
    parts.append(
        f"Backend: `{backend}` · {len(scenario.samples)} amostras × "
        f"{scenario.repetitions} repetições · orçamento {scenario.latency_budget_s:g} s"
    )
    if backend == "analytic":
        parts.append(
            "> **Execução analítica:** nenhum modelo foi executado. Não há tempo, CPU nem "
            "qualidade medidos. Use `--backend hf` para medir."
        )
    parts.append("## Dispositivo que executou")
    parts.append(_table(["Item", "Valor"], [[k, _describe(v)] for k, v in host.items()]))
    parts.append("## Métricas independentes de hardware (por interação, mediana)")
    parts.append(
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
            [
                [
                    s.pipeline,
                    _fmt(s.gflops_median),
                    _fmt(s.peak_mem_gb),
                    _fmt(s.mem_traffic_gb_median),
                    _fmt(s.disk_gb_median),
                    *(_fmt(v) for v in required_bandwidth(s, scenario.latency_budget_s)),
                ]
                for s in summaries
            ],
        )
    )
    parts.append("\\* banda mínima sustentada para cumprir o orçamento de latência.")
    if backend != "analytic":
        parts += _measured_section(summaries)
    parts.append("## Decisão por placa Jetson")
    parts.append(
        _table(
            ["Dispositivo", "Especificação conferida?", "Recomendação"],
            [
                [
                    d.name,
                    "sim" if d.verified else "não (confirme)",
                    recommend(d, summaries, projections),
                ]
                for d in devices
            ],
        )
    )
    if failures:
        parts.append("## Pipelines que falharam")
        parts.append(
            "\n".join(
                f"- `{k}`: {(v.strip().splitlines() or ['sem mensagem'])[-1]}"
                for k, v in failures.items()
            )
        )
    parts.append("## Gráficos")
    parts += [f"![{title}]({path.relative_to(out).as_posix()})" for title, path in charts]
    parts.append("## Limitações")
    parts.append(LIMITATIONS)
    path = out / "report.md"
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path
