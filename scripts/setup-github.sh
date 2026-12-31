#!/usr/bin/env bash
# Configura proteção de branches, labels e opções de merge do repositório.
# Uso: mise exec -- ./scripts/setup-github.sh
set -euo pipefail

if ! command -v gh >/dev/null 2>&1; then
  exec mise exec -- "$0" "$@"
fi

REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
echo "Repositório: $REPO"

create_label() {
  local name="$1" color="$2" description="$3"
  gh label create "$name" --repo "$REPO" --color "$color" --description "$description" --force >/dev/null
}

create_label "bug" "d73a4a" "Relato de bug ou regressão"
create_label "enhancement" "a2eeef" "Nova funcionalidade ou melhoria"
create_label "tech-debt" "fbca04" "Tarefa, refatoração ou dívida técnica"
create_label "dependencies" "0366d6" "Atualização de dependências"
create_label "documentation" "0075ca" "Documentação"
create_label "triage" "ededed" "Aguardando triagem"

echo "Ajustando opções de merge do repositório..."
gh api --method PATCH "repos/$REPO" \
  -F allow_merge_commit=true \
  -F allow_squash_merge=false \
  -F allow_rebase_merge=false \
  -F delete_branch_on_merge=true \
  -F allow_auto_merge=true >/dev/null

echo "Permitindo que workflows criem/atualizem pull requests..."
gh api --method PUT "repos/$REPO/actions/permissions/workflow" --input - >/dev/null <<'JSON'
{
  "default_workflow_permissions": "read",
  "can_approve_pull_request_reviews": true
}
JSON

protect_branch() {
  local branch="$1"
  echo "Aplicando proteção em $branch..."
  gh api --method PUT "repos/$REPO/branches/$branch/protection" --input - >/dev/null <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": [
      "Lint (ruff)",
      "Tipagem (mypy)",
      "Testes unitários",
      "CI verde",
      "Governança"
    ]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 0,
    "require_last_push_approval": false
  },
  "restrictions": null,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true,
  "lock_branch": false,
  "allow_fork_syncing": false
}
JSON
  echo "OK: $branch"
}

protect_branch "master"
protect_branch "develop"

echo "Verificação da proteção (master):"
gh api "repos/$REPO/branches/master/protection" --jq '{required_status_checks: .required_status_checks.contexts, enforce_admins: .enforce_admins.enabled, pr_reviews: .required_pull_request_reviews.required_approving_review_count}'
