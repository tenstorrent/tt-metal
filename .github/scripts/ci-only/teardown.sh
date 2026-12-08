#!/usr/bin/env bash
# Takes a PR out of the CI-testing environment (DSCI-150, R6 to R8): deletes
# its ci-only/pr-<N> branch, its state record and the ci-only label, and says
# why on the PR. The PR and its own branch are never touched. Safe to run twice.
#
# Usage: teardown.sh <pr-number> <reason>
# Needs GH_TOKEN (the bot token, the only actor the ruleset lets delete
# ci-only/ branches) and GITHUB_REPOSITORY.
set -euo pipefail

pr="${1:?pr number}"
reason="${2:?reason}"
if ! [[ "$pr" =~ ^[0-9]+$ ]]; then
  echo "::error::Not a PR number: ${pr}"
  exit 2
fi

here="$(cd "$(dirname "$0")" && pwd)"
branch="ci-only/pr-${pr}"
err="$(mktemp)"
status=0
deleted=false

if gh api --method DELETE "repos/${GITHUB_REPOSITORY}/git/refs/heads/${branch}" --silent 2>"$err"; then
  deleted=true
  echo "Deleted ${branch}"
elif grep -qE "HTTP 422|HTTP 404" "$err"; then
  echo "${branch} does not exist"
else
  cat "$err" >&2
  echo "::error::Could not delete ${branch}"
  status=1
fi

if ! python3 "${here}/state.py" delete --pr "$pr"; then
  echo "::error::Could not delete the state record for PR #${pr}"
  status=1
fi

gh api --method DELETE "repos/${GITHUB_REPOSITORY}/issues/${pr}/labels/ci-only" --silent 2>/dev/null || true

if [ "$deleted" = true ]; then
  gh api --method POST "repos/${GITHUB_REPOSITORY}/issues/${pr}/comments" --silent \
    -f body="Removed \`${branch}\` from the CI-testing environment: ${reason}." || true
fi

exit "$status"
