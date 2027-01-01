# chainbench

Compara, para um robô assistivo em NVIDIA Jetson, duas formas de montar
**STT → interpretação → TTS**:

- **chain**: encadeamento de modelos pequenos (destilados ou não, vários tamanhos);
- **large**: um LLM maior para interpretação, residente ou com **carregamento dinâmico por
  camadas** (STT e TTS continuam pequenos).

## Instalação

```bash
uv sync                 # núcleo + ferramentas de desenvolvimento
uv sync --extra hf      # + torch, transformers, accelerate, huggingface_hub
uv run pre-commit install
```

Na Jetson, o `torch` com CUDA precisa ser o pacote da NVIDIA para a sua versão do
JetPack; o do PyPI pode vir sem suporte à GPU. Requer Python 3.10+ (JetPack 6). A Jetson
Nano original não roda este código na própria placa, mas pode ser avaliada por projeção.

## Uso

```bash
uv run chainbench run                          # analítico: sem baixar nada
uv run chainbench run -b hf                    # baixa os modelos e mede de verdade
uv run chainbench run -b hf -s pt              # cenário em português
uv run chainbench run -b hf -p chain-distilled -p large-stream-0 -r 5
uv run chainbench download -s en
uv run chainbench list
uv run chainbench sysinfo
```

Código de saída: `0` sucesso, `1` erro, `2` algum pipeline falhou (os demais são
relatados). Com `-b hf`, cada pipeline roda em um processo próprio.

## Saídas (`results/`)

| Arquivo | Conteúdo |
| --- | --- |
| `report.md` | dispositivo, métricas, recomendação por Jetson, gráficos |
| `dataset.csv`, `models.csv` | dados de entrada usados |
| `results.csv` | uma linha por etapa/amostra/repetição |
| `interactions.csv`, `summary.csv` | agregados |
| `projections.csv` | latência projetada e se cabe em cada placa |
| `context.json` | cenário, pipelines, perfis e hospedeiro |
| `charts/*.svg` | boxplots, barras empilhadas, mapa de calor, dispersão |

## Métricas

| Métrica | Origem | Depende do hardware? |
| --- | --- | --- |
| GFLOPs | analítica (conferida por `FlopCounterMode` no modo `hf`) | não |
| Tráfego de memória (GB) e banda necessária | analítica | não |
| Pico de memória | analítica, por política de carga | não |
| Disco por interação e banda necessária | analítica, sem cache de páginas | não |
| Tempo, CPU, RSS, memória de GPU, leitura de disco | medidos (`hf`) | sim |
| WER e acerto de intenção | medidos (`hf`) | não* |
| Latência por Jetson | projeção roofline | por perfil |

\* podem variar levemente com o tipo numérico (fp16/fp32).

## Personalização

- **Cenários**: copie `src/chainbench/data/scenario_en.toml` (com o CSV) e passe o
  caminho em `-s`. O CSV aceita `audio_path` (WAV mono, 16 bits, 16 kHz) para usar
  gravações reais.
- **Modelos**: `data/models.toml`. Os números de parâmetros são aproximados.
- **Placas**: `data/devices.toml` ou `--devices-file`. A Orin NX está marcada como não
  conferida; memória utilizável, disco e eficiências são suposições.

## Arquitetura

Pacotes em camadas: `domain` (entidades e erros), `analysis` (custos, métricas,
políticas e projeção), `application` (serviços e orquestração), `backends`
(adaptadores de execução), `infrastructure` (I/O, catálogo e sistema) e
`presentation` (CLI, gráficos, relatório e progresso). Os gráficos em
`presentation/plots` separam base, tema e gráficos, e carregam matplotlib somente
quando há um gráfico para renderizar. Em `backends`, a resolução de dispositivo,
o cache de áudio e o registro de runtimes ficam em módulos próprios. O domínio
valida suas invariantes na construção (incluindo unicidade de IDs/nomes, referência
de TTS e perfis de dispositivo positivos) e mantém o catálogo de modelos imutável.
Backends funcionam como context managers (fechando recursos mesmo em falhas), o
`ResourceMonitor` sempre encerra sua thread e execuções isoladas usam mensagens
tipadas e encerram o processo filho (`join`/`terminate`/`kill`/`close`). A execução
retorna um `RunResult` com registros e falhas, e o progresso no-op fica separado da
apresentação Rich. As políticas de carga (`resident`, `sequential`, `layer_streaming`)
são implementadas como estratégias com hooks de preparação e inferência, e o backend
analítico escolhe a estimativa de workload pela família do NLU. Metadados das
famílias (`domain/families.py`) e constantes compartilhadas (`domain/constants.py`)
têm fonte única, validada na construção do cenário e usada por custos, runtimes e
estratégias. A análise compartilhada (`analysis/context.py`) agrupa interações uma
vez e entrega o mesmo contexto a exportação, gráficos e relatório; a projeção agrupa
os registros por pipeline uma única vez e `build_records` percorre os resultados em
passada única. A conversão de dataclasses/Enums para exportação fica centralizada em
`infrastructure/serialization.py`, `write_csv` exige colunas explícitas para tabelas
vazias e o relatório é montado seção a seção por `ReportBuilder`.

| Padrão | Onde |
| --- | --- |
| Strategy | `analysis.costs.CostModel`, `analysis.policies.LoadingPolicy`, `backends.base.Backend` |
| Factory | `BackendConfig.create`, `policy_for`, `backends.registry.runtime_for` |
| Adapter | `backends/runtimes.py` |
| Template Method | `presentation.plots.Chart`, `presentation.plots.BoxChart` |
| Observer | `presentation.progress.ProgressObserver` |
| Facade | `application.runner.BenchmarkRunner` |
| Service | `application.output.write_outputs` |
| Repository | `infrastructure.catalog` |

## Empacotamento e versão

A versão do projeto tem fonte única em `pyproject.toml`; `chainbench.__version__` lê
os metadados instalados (`importlib.metadata`) e o CLI expõe `chainbench --version`.
O build inclui os arquivos de `src/chainbench/data/` no wheel:

```bash
uv build
uv run pytest tests/test_packaging.py
uvx --from dist/chainbench-*.whl chainbench list   # smoke test do wheel
```

## Qualidade e CI

```bash
uv run pytest --cov --cov-report=term-missing   # exige 95%
uv run mypy
uv run ruff check . && uv run ruff format --check .
```

O CI no GitHub executa lint (ruff), tipagem (mypy), testes unitários com cobertura e
um job agregado `CI verde`; o workflow de governança valida política de branches,
Conventional Commits e preenchimento do template de PR. Todo PR só é mergeável com
todos os checks verdes.

Os testes do backend `hf` usam dublês de torch/transformers com estado local por
teste: verificam o fluxo, **não** a integração real. A integração real opcional fica em
`tests/test_hf_integration.py`, marcada com `integration` e desativada por padrão; rode
com `CHAINBENCH_HF_INTEGRATION=1 uv run --frozen pytest -m integration` (requer o extra
`hf` e baixa os modelos do menor pipeline). Antes de decidir, rode `-b hf` na placa.

`tests/test_golden_outputs.py` compara todas as saídas (CSVs, `context.json`,
`report.md` e SVGs normalizados) das execuções analítica e com medições contra
`tests/golden/`. Mudanças intencionais no contrato observável devem ser revisadas e
atualizadas com `UPDATE_GOLDEN=1 uv run pytest tests/test_golden_outputs.py`.

## Contribuição e governança

O fluxo segue GitFlow adaptado: `master` recebe somente PR vindo de `develop`;
`develop` integra branches `feature/*`, `fix/*`, `docs/*`, `release/*`,
`hotfix/*`, `dependabot/*` e `release-please--*`. Issues e PRs usam templates em
`.github/`; toda tarefa/erro vira issue adicionada automaticamente ao Project
Kanban **chainbench — Execução**.

- Dependabot atualiza dependências `uv` e GitHub Actions semanalmente na `develop`.
- Release Please gera changelog, versão e tags a partir de commits convencionais e
  mantém `pyproject.toml`, `.release-please-manifest.json` e `uv.lock` sincronizados.
- `gh` é instalado via `mise` (`.mise.toml`); scripts idempotentes:
  ```bash
  mise exec -- ./scripts/setup-github.sh   # proteção de branches e labels
  mise exec -- ./scripts/setup-project.sh  # Project Kanban e issues
  ```
- Detalhes em [`CONTRIBUTING.md`](CONTRIBUTING.md) e em `docs/decisoes/`.

Depois do primeiro `uv sync`, versione o `uv.lock` (o gancho `uv-lock` o verifica) e
atualize os ganchos com `uv run pre-commit autoupdate`.

## Limitações

- O dataset embutido é pequeno (24 comandos): diferenças de poucos pontos de acerto não
  são significativas.
- Sem `audio_path`, o áudio é sintetizado pelo TTS de referência.
- Não há par destilado/original para TTS; o cenário em português não tem STT destilado.
- Licenças variam por modelo (os MMS-TTS são CC-BY-NC, uso não comercial); confira antes
  de usar em produto.
