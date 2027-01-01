#!/usr/bin/env bash
# Cria/localiza o Project v2 Kanban, ajusta colunas/visão, vincula ao
# repositório e adiciona/sincroniza as issues abertas.
# Uso: mise exec -- ./scripts/setup-project.sh
set -euo pipefail

if ! command -v gh >/dev/null 2>&1; then
  exec mise exec -- "$0" "$@"
fi

REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
OWNER="${REPO%/*}"
NAME="${REPO#*/}"
TITLE="chainbench — Execução"
COLUMNS="Backlog|Ready|Em andamento|Em review|Bloqueado|Concluído"

echo "Repositório: $REPO · owner: $OWNER"

PROJECT_JSON="$(gh project list --owner "$OWNER" --limit 100 --format json | \
  TITLE="$TITLE" python -c '
import json, os, sys
title = os.environ["TITLE"]
projects = json.load(sys.stdin).get("projects", [])
match = next((p for p in projects if p["title"] == title), None)
if match:
    print(json.dumps(match))
')"

if [ -z "$PROJECT_JSON" ] || [ "$PROJECT_JSON" = "null" ]; then
  echo "Criando projeto '$TITLE'..."
  PROJECT_JSON="$(gh project create --owner "$OWNER" --title "$TITLE" --format json)"
else
  echo "Projeto '$TITLE' já existe."
fi

NUMBER="$(printf '%s' "$PROJECT_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["number"])')"
PROJECT_ID="$(printf '%s' "$PROJECT_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')"
echo "Projeto número $NUMBER ($PROJECT_ID)"

# Vincula ao repositório (idempotente; ignora se já vinculado).
gh project link "$NUMBER" --owner "$OWNER" --repo "$REPO" >/dev/null 2>&1 || true

# Ajusta o campo Status para as colunas do Kanban, preservando os IDs das
# opções existentes (assim os workflows nativos continuam funcionando).
FIELDS="$(gh project field-list "$NUMBER" --owner "$OWNER" --format json)"
printf '%s' "$FIELDS" | COLUMNS="$COLUMNS" python -c '
import json, os, sys

columns = os.environ["COLUMNS"].split("|")
aliases = {
    "Backlog": ["Backlog", "Todo"],
    "Ready": ["Ready"],
    "Em andamento": ["Em andamento", "In Progress"],
    "Em review": ["Em review"],
    "Bloqueado": ["Bloqueado"],
    "Concluído": ["Concluído", "Done"],
}
colors = {
    "Backlog": "GRAY",
    "Ready": "BLUE",
    "Em andamento": "YELLOW",
    "Em review": "PURPLE",
    "Bloqueado": "RED",
    "Concluído": "GREEN",
}
descriptions = {
    "Backlog": "Aguardando priorização",
    "Ready": "Priorizada e pronta para iniciar",
    "Em andamento": "Branch em desenvolvimento",
    "Em review": "PR aberto aguardando checks/revisão",
    "Bloqueado": "Impedimento externo ou dependência",
    "Concluído": "Issue resolvida e integrada",
}
fields = json.load(sys.stdin)["fields"]
status = next(
    (f for f in fields if f["name"] == "Status" and f.get("type") == "ProjectV2SingleSelectField"),
    None,
)
if status is None:
    raise SystemExit("Campo Status não encontrado no projeto.")

existing = {option["name"]: option["id"] for option in status.get("options", [])}
options = []
for name in columns:
    option = {
        "name": name,
        "color": colors[name],
        "description": descriptions[name],
    }
    for alias in aliases[name]:
        if alias in existing:
            option["id"] = existing[alias]
            break
    options.append(option)

query = """
mutation($fieldId: ID!, $options: [ProjectV2SingleSelectFieldOptionInput!]!) {
  updateProjectV2Field(input: {fieldId: $fieldId, singleSelectOptions: $options}) {
    projectV2Field { ... on ProjectV2SingleSelectField { id name } }
  }
}
"""
print(json.dumps({"query": query, "variables": {"fieldId": status["id"], "options": options}}))
' | gh api graphql --input - >/dev/null
echo "Colunas do Status garantidas: $COLUMNS"

# Garante uma visão de board chamada Kanban.
VIEW_JSON="$(gh api graphql -F owner="$OWNER" -F number="$NUMBER" -f query='
query($owner: String!, $number: Int!) {
  user(login: $owner) {
    projectV2(number: $number) {
      views(first: 20) { nodes { id name layout } }
    }
  }
}')"
printf '%s' "$VIEW_JSON" | python -c '
import json, sys

views = json.load(sys.stdin)["data"]["user"]["projectV2"]["views"]["nodes"]
board = next((v for v in views if v["name"] == "Kanban"), None)
if board and board["layout"] == "BOARD_LAYOUT":
    sys.exit(0)
view = board or (views[0] if views else None)
if view:
    query = """
mutation($viewId: ID!) {
  updateProjectV2View(input: {viewId: $viewId, name: "Kanban", layout: BOARD_LAYOUT}) {
    projectV2View { id }
  }
}
"""
    print(json.dumps({"query": query, "variables": {"viewId": view["id"]}}))
else:
    query = """
mutation($projectId: ID!) {
  createProjectV2View(input: {projectId: $projectId, name: "Kanban", layout: BOARD_LAYOUT}) {
    projectV2View { id }
  }
}
"""
    print(json.dumps({"query": query, "variables": {"projectId": sys.argv[1]}}))
' "$PROJECT_ID" | {
  payload="$(cat)"
  if [ -n "$payload" ]; then
    printf '%s' "$payload" | gh api graphql --input - >/dev/null
  fi
}
echo "Visão de board Kanban garantida."

# Adiciona issues abertas ausentes do projeto e define Backlog quando vazio.
echo "Sincronizando issues abertas com o projeto..."
ITEMS="$(gh project item-list "$NUMBER" --owner "$OWNER" --limit 200 --format json)"
gh issue list --repo "$REPO" --state open --limit 200 --json url --jq '.[].url' | while read -r url; do
  action="$(printf '%s' "$ITEMS" | URL="$url" python -c '
import json, os, sys
url = os.environ["URL"]
items = json.load(sys.stdin).get("items", [])
item = next((i for i in items if i.get("content", {}).get("url") == url), None)
if item is None:
    print("add")
elif not item.get("status"):
    print("status")
')"
  if [ "$action" = "add" ]; then
    gh project item-add "$NUMBER" --owner "$OWNER" --url "$url" >/dev/null
    gh project item-edit "$NUMBER" --owner "$OWNER" --url "$url" \
      --field "Status" --value "Backlog" >/dev/null || true
  elif [ "$action" = "status" ]; then
    gh project item-edit "$NUMBER" --owner "$OWNER" --url "$url" \
      --field "Status" --value "Backlog" >/dev/null || true
  fi
done

echo "Projeto configurado: https://github.com/users/$OWNER/projects/$NUMBER"
echo "Este script sincroniza as issues abertas; 'Auto-add to project' é configurado"
echo "na UI do GitHub Projects para novas issues/PRs entrarem automaticamente."
