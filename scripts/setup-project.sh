#!/usr/bin/env bash
# Cria/localiza o Project v2 Kanban, vincula ao repositório e adiciona issues.
# Uso: mise exec -- ./scripts/setup-project.sh
set -euo pipefail

if ! command -v gh >/dev/null 2>&1; then
  exec mise exec -- "$0" "$@"
fi

REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
OWNER="${REPO%/*}"
NAME="${REPO#*/}"
TITLE="chainbench — Execução"

echo "Repositório: $REPO · owner: $OWNER"

PROJECT_JSON="$(gh project list --owner "$OWNER" --limit 100 --format json --jq \
  --arg title "$TITLE" '.projects[] | select(.title == $title)' || true)"

if [ -z "$PROJECT_JSON" ] || [ "$PROJECT_JSON" = "null" ]; then
  echo "Criando projeto '$TITLE'..."
  PROJECT_JSON="$(gh project create --owner "$OWNER" --title "$TITLE" --format json)"
else
  echo "Projeto '$TITLE' já existe."
fi

NUMBER="$(printf '%s' "$PROJECT_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["number"])')"
PROJECT_ID="$(printf '%s' "$PROJECT_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')"
echo "Projeto número $NUMBER ($PROJECT_ID)"

if ! gh project view "$NUMBER" --owner "$OWNER" --format json --jq '.repositories[].name' 2>/dev/null | grep -qx "$NAME"; then
  gh project link "$NUMBER" --owner "$OWNER" --repo "$REPO" >/dev/null || true
fi

# Campo Kanban com as colunas do plano (se ainda não existir).
FIELDS="$(gh project field-list "$NUMBER" --owner "$OWNER" --format json)"
if ! printf '%s' "$FIELDS" | python -c 'import json,sys; data=json.load(sys.stdin); names={f["name"] for f in data["fields"]}; sys.exit(0 if "Kanban" in names else 1)'; then
  echo "Criando campo Kanban..."
  gh project field-create "$NUMBER" --owner "$OWNER" \
    --name "Kanban" --data-type "SINGLE_SELECT" \
    --single-select-options "Backlog,Ready,Em andamento,Em review,Bloqueado,Concluído" >/dev/null
fi

# Adiciona as issues abertas do repositório ao projeto (idempotente).
echo "Sincronizando issues abertas com o projeto..."
gh issue list --repo "$REPO" --state open --limit 200 --json url --jq '.[].url' | while read -r url; do
  gh project item-add "$NUMBER" --owner "$OWNER" --url "$url" >/dev/null
done

echo "Projeto configurado: https://github.com/users/$OWNER/projects/$NUMBER"
echo "Habilite/verifique em Settings → Workflows do projeto: auto-add issues/PRs e fechamento → Concluído."
