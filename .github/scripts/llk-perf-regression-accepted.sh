#!/usr/bin/env bash
# Usage: llk-perf-regression-accepted.sh <pr-number>
# Writes accepted=true to $GITHUB_OUTPUT when the PR has the llk-perf-accept-regression label, the
# last person who added it is listed in .github/llk-perf-approvers on main, that person is not the PR
# author, and the label was added after the head commit was pushed.
# Anything else, a failed API call included, writes accepted=false.
# When only the list can still refuse the label, also writes labeler-id=<numeric user id>. In the merge
# queue, merge-gate.yaml then checks that person in tenstorrent/regression-approve; a member accepts too.
# GH_TOKEN reads the PR; github.token is enough.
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
  --jq ".[] | select(.event == \"labeled\" and .label.name == \"${LABEL}\") | \"\(.created_at) \(.actor.id) \(.actor.login)\"" | tail -n 1)
ACTOR=${LABELED##* }
ACTOR_ID=$(cut -d' ' -f2 <<< "$LABELED")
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

[[ "$ACTOR_ID" =~ ^[0-9]+$ ]] && echo "labeler-id=${ACTOR_ID}" >> "$OUT"

# Read from main, not from this checkout, so a PR cannot add its own approver.
APPROVERS=$(gh api -H "Accept: application/vnd.github.raw" "repos/${REPO}/contents/.github/llk-perf-approvers?ref=main" 2>/dev/null \
  | grep -v '^#') \
  && grep -qixF "$ACTOR" <<< "$APPROVERS" \
  && result true "@${ACTOR} (.github/llk-perf-approvers) accepted the LLK perf regression with the ${LABEL} label."

result false "@${ACTOR} added the ${LABEL} label but was not found in .github/llk-perf-approvers, so the list does not accept the regression. The tenstorrent/${TEAM} team check runs in the merge queue."
