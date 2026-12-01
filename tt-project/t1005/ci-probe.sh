#!/usr/bin/env bash
# Wait probe for the Tier 1 minimax-h3 dispatch on draft PR 66680's head (model-free; one GitHub read per call).
# Exit 0 once the dispatched run has ended, 1 while it is missing or runs, 75 while the read is queued, 2 when refused.
# The dispatch itself (`gh workflow run`) was queued once: never call it again, an answer is handed out once.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SHA=a428516beb6914bfc6aa9f8e17bc8457fcc45194
ask() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs?head_sha=$SHA&event=workflow_dispatch&per_page=50" \
    --jq '.workflow_runs[] | select(.path|endswith("models-t1-unit-tests.yaml")) | [.id, .status, (.conclusion // "")] | @tsv' </dev/null 2>&1
}
out=$(ask); rc=$?
if [ "$rc" -eq 75 ]; then echo "t1005-ci: the read is queued for the workstation"; exit 75; fi
if [ "$rc" -ne 0 ]; then
  echo "t1005-ci: the read failed (rc $rc): $out"
  case "$out" in *refused*) exit 2 ;; esac
  exit 1
fi
echo "t1005-ci: runs on $SHA: ${out:-none yet}"
printf '%s\n' "$out" | awk -F'\t' 'NF' | grep -q . || { ask >/dev/null; exit 1; }
printf '%s\n' "$out" | awk -F'\t' 'NF && $2 != "completed" { bad=1 } END { exit bad }' && exit 0
ask >/dev/null; exit 1
