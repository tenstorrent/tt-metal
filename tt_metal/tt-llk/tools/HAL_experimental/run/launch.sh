#!/usr/bin/env bash
# launch.sh <arm>: start the arm's agent inside its sandbox; stream-json transcript to the arm dir.
# EXP (from .env or the environment), MODEL (default fable), EFFORT (optional, e.g. xhigh).
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP TOKEN_FILE
arm=$1; A=$EXP/$arm; MODEL=${MODEL:-fable}
extra=(); [[ -n "${EFFORT:-}" ]] && extra=(--effort "$EFFORT")
export CLAUDE_CODE_OAUTH_TOKEN="$(cat "$TOKEN_FILE")"   # long-lived token; read outside the sandbox, passed via env
date -Is > $A/started_at; echo "$MODEL ${EFFORT:-default}" > $A/model
exec $HALX_DIR/sandbox/sandbox.sh $arm claude -p "$(cat $A/brief.md)" --model "$MODEL" "${extra[@]}" \
  --max-budget-usd 200 --permission-mode bypassPermissions --strict-mcp-config --output-format stream-json --verbose \
  > $A/transcript.jsonl 2> $A/claude.err
