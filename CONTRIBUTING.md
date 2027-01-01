# Contribuindo com o chainbench

## Fluxo GitFlow

- `master`: produção; recebe **somente** PR com head `develop`.
- `develop`: integração; recebe PRs de `feature/*`, `fix/*`, `docs/*`,
  `release/*`, `hotfix/*`, `dependabot/*` e `release-please--*`.
- Branches de trabalho nascem de `develop` e são mergeadas via PR com merge
  commit (`--no-ff`), nunca push direto.
- `fix/<numero>-<slug>` para correções em desenvolvimento;
  `hotfix/<numero>-<slug>` para incidentes de produção (mergeada primeiro em
  `develop` e depois promovida via PR `develop → master`).
- `release/<versao>` pode ser usada para estabilização; o Release Please abre
  o PR de versão/changelog na `develop` e a promoção para `master` é feita por
  PR `develop → master`.

## Issues, commits e PRs

1. Todo erro, regressão, tarefa ou ideia vira uma **issue** pelos templates em
   `.github/ISSUE_TEMPLATE/` (não corrija erros silenciosamente).
2. A issue entra automaticamente no GitHub Projects (Kanban) em `Backlog` e é
   movida conforme evolui:
   `Backlog` → `Ready` → `Em andamento` → `Em review` → `Bloqueado`/`Concluído`.
3. A branch referencia o número da issue. Commits seguem Conventional Commits:
   - parcial: `refs #123` no rodapé;
   - resolução: `fix(escopo): ...` com `Fixes #123`/`Closes #123`.
4. O PR preenche o template, referencia as issues (`Refs #N`, `Closes #N`) e só
   é mergeável com **todos** os checks verdes: `Lint (ruff)`, `Tipagem (mypy)`,
   `Testes unitários`, `CI verde` e `Governança`.
5. GitHub fecha issues com `Closes/Fixes` quando o commit chega à branch padrão
   (`master`). Use `Refs #N` nos PRs para `develop` e inclua `Closes #N` no PR
   de promoção `develop → master`; se necessário, feche com
   `gh issue close N --comment "Resolvido em <PR/commit>"` após validar.

## Pull requests e templates

- Título em Conventional Commits (`feat(domain): ...`, `fix(cli): ...`).
- Preencha `## Resumo`, `## Mudanças`, `## Issues relacionadas`,
  `## Como foi testado`, `## Impacto e breaking changes` e o checklist.
- Remova placeholders que não se aplicam; não deixe segredos no diff.
- Atualize documentação no código (docstrings/comentários), `README.md` e este
  guia na mesma PR quando o comportamento/estrutura mudar.

## Qualidade e CI

Comandos locais (via `uv`):

```bash
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov --cov-report=term-missing
uv run pre-commit run --all-files
```

## Versão e empacotamento

- A versão tem fonte única em `pyproject.toml`; `chainbench.__version__` é resolvido
  pelos metadados instalados, sem cópia literal em `__init__.py`. O Release Please
  atualiza o `pyproject.toml`, o manifesto, o changelog e a entrada de `chainbench`
  no `uv.lock` (via `extra-files` TOML) na `develop`.
- O wheel deve embutir `src/chainbench/data/`; `tests/test_packaging.py` verifica a
  fonte única, os recursos instalados e roda `uv build` para inspecionar dados,
  metadados e entry point.
- Antes de abrir PR que altere empacotamento, rode:

```bash
uv build
uvx --from dist/chainbench-*.whl chainbench list
```

O CI roda os mesmos checks em `push` para `develop` e em PRs para `develop` e
`master`. Cobertura mínima: 95%. PRs do Dependabot e Release Please usam o
mesmo CI.

## Ferramentas e GitHub CLI

`gh` é instalado pelo `mise` conforme `.mise.toml`:

```bash
mise trust && mise install
mise exec -- gh auth status
mise exec -- gh auth refresh -h github.com -s project,read:project
```

Scripts administrativos idempotentes:

```bash
# proteção de branches, labels e configurações do repositório
mise exec -- ./scripts/setup-github.sh

# projeto Kanban, issues iniciais e organização do board
mise exec -- ./scripts/setup-project.sh
```

O `release-please` roda na `develop` (com `target-branch: develop`). O script
`scripts/setup-github.sh` habilita a permissão do repositório para workflows
criarem PRs (`can_approve_pull_request_reviews`), e o PR de release dispara
CI + Governança normalmente mesmo com o `GITHUB_TOKEN` padrão (verificado no
PR #22). Recomenda-se ainda configurar um token dedicado `RELEASE_PLEASE_TOKEN`
(GitHub App ou PAT com permissões de conteúdo/PRs) para não depender do token
efêmero do Actions:

```bash
mise exec -- gh secret set RELEASE_PLEASE_TOKEN
```

## Projeto (Kanban)

O board fica em GitHub Projects → “chainbench — Execução”, com a visão
**Kanban** agrupada pelo campo **Status** nas colunas `Backlog`, `Ready`,
`Em andamento`, `Em review`, `Bloqueado` e `Concluído`. O workflow nativo
**Auto-add to project** está habilitado para `ArthurValadaresUFLA/chainbench`:
novas issues entram automaticamente no board em `Backlog`. Os demais workflows
nativos (fechamento de issue → `Concluído`, PR mergeado → `Concluído` etc.)
também estão ativos. Issues abertas ausentes podem ser sincronizadas com
`scripts/setup-project.sh` ou adicionadas/movidas manualmente:

```bash
mise exec -- gh project item-add 3 --owner <owner> --url <issue-url>
mise exec -- gh project item-edit 3 --owner <owner> --url <issue-url> \
  --field Status --value "Em andamento"
```

Mantenha o status do card atualizado no início da branch (`Em andamento`),
abertura do PR (`Em review`), bloqueios (`Bloqueado`) e conclusão (`Concluído`).
O script `scripts/setup-project.sh` é idempotente e garante colunas, visão
Kanban e sincronização das issues abertas; a configuração do **Auto-add to
project** é feita na UI do GitHub Projects.

## Decisões registradas

- [`docs/decisoes/versoes-ferramentas.md`](docs/decisoes/versoes-ferramentas.md)
- [`docs/decisoes/templates.md`](docs/decisoes/templates.md)
