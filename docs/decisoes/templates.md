# Decisões sobre templates de issue e pull request

Consulta realizada em **2026-12-31** na documentação oficial do GitHub
([issue forms](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository),
[PR templates](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository))
e em recomendações de projetos open source (formulários YAML estruturados,
campos obrigatórios mínimos, linguagem objetiva e links de apoio no
`config.yml`).

## Escolhas adotadas

- **Issue forms em YAML** em vez de Markdown livre: garantem estrutura,
  validação e dados consistentes para triagem e para o Kanban.
- Três formulários: `bug_report.yml`, `feature_request.yml` e
  `tech_debt.yml`, com títulos prefixados (`[Bug]:`, `[Feature]:`,
  `[Task]:`) e labels automáticas (`bug`, `enhancement`, `tech-debt`).
- Campos obrigatórios apenas no essencial para reprodução/entendimento;
  logs, alternativas e riscos são opcionais.
- `config.yml` desabilita issues em branco e aponta para o guia de
  contribuição e para o canal privado de segurança.
- **PR template único** e curto, com seções de resumo, mudanças, issues
  relacionadas (`Closes`/`Refs`), testes, impacto e checklist.
- O workflow de governança valida título em Conventional Commits, política
  de branches e preenchimento das seções `## Resumo` e
  `## Issues relacionadas` (com referência `#N`) em PRs humanos.
- PRs de automação (`dependabot/*` e `release-please--*`) são isentos das
  seções de template/issue, mas continuam sujeitos a CI e política de branch.

## Referências

- GitHub Docs — Configuring issue templates for your repository.
- GitHub Docs — Creating a pull request template for your repository.
- Conventional Commits 1.0.0 — https://www.conventionalcommits.org/
