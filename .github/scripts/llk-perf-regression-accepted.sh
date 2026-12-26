#!/usr/bin/env bash
# Usage: llk-perf-regression-accepted.sh <pr-number>
# Writes accepted=true to $GITHUB_OUTPUT when the PR has the llk-perf-accept-regression label, the
# last person who added it is in tenstorrent/regression-approve or listed in .github/llk-perf-approvers
# on main, that person is not the PR author, and the label was added after the head commit was pushed.
# Anything else, a failed API call included, writes accepted=false.
# GH_TOKEN reads the PR; TEAM_TOKEN needs org read to see the team.
set -uo pipefail

LABEL=llk-perf-accept-regression
TEAM=regression-approve
PR=${1:-}
REPO=${GITHUB_REPOSITORY:-tenstorrent/tt-metal}
OUT=${GITHUB_OUTPUT:-/dev/stdout}

result() {
  [ -n "${2:-}" ] && echo "::notice::#${PR}: $2"
  echo "accepted=$1" >> "$OUT"
  exit 0
}

[ -n "$PR" ] || result false
LABELS=$(gh api "repos/${REPO}/issues/${PR}/labels" --paginate --jq '.[].name') \
  || result false "could not read the labels, so no LLK perf regression is accepted."
grep -qxF "$LABEL" <<< "$LABELS" || result false

LABELED=$(gh api "repos/${REPO}/issues/${PR}/events" --paginate \
  --jq ".[] | select(.event == \"labeled\" and .label.name == \"${LABEL}\") | \"\(.created_at) \(.actor.login)\"" | tail -n 1)
ACTOR=${LABELED##* }
PULL=$(gh api "repos/${REPO}/pulls/${PR}" --jq '"\(.head.sha) \(.user.login)"')
HEAD=${PULL%% *}
AUTHOR=${PULL##* }
[ -n "$ACTOR" ] && [ -n "$AUTHOR" ] \
  || result false "could not find who added the ${LABEL} label, so the regression is not accepted."
[ "$ACTOR" != "$AUTHOR" ] \
  || result false "@${ACTOR} added the ${LABEL} label to their own PR. The author cannot accept their own regression."

# The label accepts the code it was given for, so it has to be newer than the code. The first
# check suite on the head commit is when GitHub got the push that made it the head.
PUSHED=$(gh api "repos/${REPO}/commits/${HEAD}/check-suites" --paginate \
  --jq '.check_suites[].created_at' | sort | head -n 1)
[ -n "$PUSHED" ] \
  || result false "could not find when ${HEAD:0:11} was pushed, so the regression is not accepted."
[[ "${LABELED%% *}" > "$PUSHED" ]] \
  || result false "@${ACTOR} added the ${LABEL} label before ${HEAD:0:11} was pushed. The label accepts only the code it was given for; add it again to accept the regression of this code."

# Read from main, not from this checkout, so a PR cannot add its own approver.
gh api -H "Accept: application/vnd.github.raw" "repos/${REPO}/contents/.github/llk-perf-approvers?ref=main" 2>/dev/null \
  | grep -v '^#' | grep -qixF "$ACTOR" \
  && result true "@${ACTOR} (.github/llk-perf-approvers) accepted the LLK perf regression with the ${LABEL} label."

CODE=$(curl -s -g -o /dev/null -w '%{http_code}' \
  -H "Authorization: Bearer ${TEAM_TOKEN}" -H "Accept: application/vnd.github+json" \
  "https://api.github.com/orgs/tenstorrent/teams/${TEAM}/members/${ACTOR}")
[ "$CODE" = 404 ] \
  && result false "@${ACTOR} added the ${LABEL} label but is not in tenstorrent/${TEAM}, so the regression is not accepted."
[ "$CODE" = 204 ] \
  || result false "could not check whether @${ACTOR} is in tenstorrent/${TEAM} (HTTP ${CODE}; TEAM_TOKEN needs org read), so the regression is not accepted."

result true "@${ACTOR} (tenstorrent/${TEAM}) accepted the LLK perf regression with the ${LABEL} label."
