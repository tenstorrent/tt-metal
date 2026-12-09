#!/usr/bin/env bash
# Usage: teardown.sh <ci-only/branch> <pr-number or ""> <reason>
# Deletes a ci-only/ branch and, if it deleted one and a PR is given, comments the reason there. Idempotent.
# Needs APP_TOKEN (the branch delete), GH_TOKEN (the workflow token, for the comment) and GITHUB_REPOSITORY.
set -euo pipefail

branch="${1:?branch}"
pr="${2-}"
reason="${3:?reason}"
if ! [[ "$branch" =~ ^ci-only/[A-Za-z0-9._/-]+$ ]]; then
  echo "::error::Not a ci-only/ branch: ${branch}"
  exit 2
fi
if [ -n "$pr" ] && ! [[ "$pr" =~ ^[0-9]+$ ]]; then
  echo "::error::Not a PR number: ${pr}"
  exit 2
fi

err="$(mktemp)"
status=0
deleted=false

# A missing ref is 422 "Reference does not exist"; any other 422 (e.g. a ruleset refusal) is a failure.
if GH_TOKEN="$APP_TOKEN" gh api --method DELETE "repos/${GITHUB_REPOSITORY}/git/refs/heads/${branch}" --silent 2>"$err"; then
  deleted=true
  echo "Deleted ${branch}"
elif grep -qE "HTTP 404|Reference does not exist" "$err"; then
  echo "${branch} does not exist"
else
  cat "$err" >&2
  echo "::error::Could not delete ${branch}"
  status=1
fi

if [ "$deleted" = true ] && [ -n "$pr" ]; then
  gh api --method POST "repos/${GITHUB_REPOSITORY}/issues/${pr}/comments" --silent \
    -f body="Removed \`${branch}\` from the CI-testing environment: ${reason}." || true
fi

exit "$status"
