# Decisões de versões — ferramentas, dependências e CI

Consulta realizada em **2026-12-31** nas fontes oficiais (PyPI JSON API, GitHub
Releases e documentação do GitHub Actions). O projeto mantém
`requires-python = ">=3.10"`; quando a versão mais recente de uma biblioteca
exige Python mais novo, registramos a última versão estável compatível com 3.10.

## Dependências e ferramentas Python

| Pacote / ferramenta | Última estável | Compatível com Python 3.10 | Decisão |
| --- | --- | --- | --- |
| `click` | 8.5.1 | sim | `>=8.5.1` |
| `rich` | 15.0.0 | sim | `>=15.0.0` |
| `numpy` | 2.6.0 | não (>=3.12) | `>=2.2.6` (última 3.10) |
| `matplotlib` | 3.11.2 | não (>=3.11) | `>=3.10.9` (última 3.10) |
| `psutil` | 7.2.2 | sim | `>=7.2.2` |
| `ruff` | 0.17.8 | sim | `>=0.17.8` |
| `mypy` | 2.5.0 | sim | `>=2.5.0` |
| `pytest` | 9.2.0 | sim | `>=9.2.0` |
| `pytest-cov` | 7.1.0 | sim | `>=7.1.0` |
| `pre-commit` | 4.7.0 | não (>=3.11) | `>=4.6.2` (última 3.10) |
| `gh` (via mise) | 2.106.0 | — | `2.106.0` em `.mise.toml` |

O extra `hf` continua com faixas compatíveis com o ambiente Jetson/PyTorch
instalado (`torch>=2.2`, `transformers>=4.46,<5`, `accelerate>=0.34`,
`huggingface_hub>=0.25`); versões efetivas ficam travadas em `uv.lock` e são
atualizadas periodicamente pelo Dependabot.

## GitHub Actions e automações

| Action / ferramenta | Última estável | Decisão |
| --- | --- | --- |
| `actions/checkout` | v7.0.1 | `@v7` |
| `astral-sh/setup-uv` | v10.4.2 | `@v10.4.2` (sem tag móvel v10) |
| `actions/github-script` | v9.0.0 | `@v9` |
| `googleapis/release-please-action` | v5.0.4 | `@v5` |
| `pre-commit-hooks` | v6.0.0 | `rev: v6.0.0` |
| `ruff-pre-commit` | v0.17.8 | `rev: v0.17.8` |

## Política de atualização

- Antes de fixar uma versão nova, consultar novamente as fontes oficiais,
  verificar changelog/breaking changes e registrar a decisão neste arquivo.
- Dependabot (`uv` e `github-actions`, com `target-branch: develop`) propõe
  atualizações semanais; cada PR precisa passar por lint, mypy, testes e
  governança antes do merge.
- Actions são referenciadas por major tag; atualizações de major exigem
  revisão manual do workflow e registro aqui.
