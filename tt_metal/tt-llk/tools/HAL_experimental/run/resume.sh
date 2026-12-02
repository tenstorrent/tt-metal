#!/usr/bin/env bash
# resume.sh <arm> <session-id>: resume an arm's agent in its own session after an infrastructure interruption.
# MSG overrides the resume message; BUDGET the remaining cap (cost and cap carry over across --resume).
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP TOKEN_FILE
arm=$1; sid=$2; A=$EXP/$arm
export CLAUDE_CODE_OAUTH_TOKEN="$(cat "$TOKEN_FILE")"
read -r MODEL EFF < $A/model; extra=(); [[ "$EFF" != default ]] && extra=(--effort "$EFF")
echo "$(date -Is) resume $sid" >> $A/resumes
MSG="${MSG:-Your session was interrupted by an infrastructure authentication error (not caused by you). Background jobs you started may have been killed; check what finished. Continue the task.}"
exec $HALX_DIR/sandbox/sandbox.sh $arm claude -p "$MSG" --resume "$sid" --model "$MODEL" "${extra[@]}" \
  --max-budget-usd ${BUDGET:-200} --permission-mode bypassPermissions --strict-mcp-config --output-format stream-json --verbose \
  >> $A/transcript.jsonl 2>> $A/claude.err
