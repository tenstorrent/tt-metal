#!/usr/bin/env bash
# Wait probe for the one dispatched '(Tier 1) Models Unit Tests' run on draft PR 66703's head
# (model-free; one GitHub read per call). Exit 0 once that run has ended, 1 while it runs or is not
# listed yet, 75 while the read is queued for the workstation, 2 when the gh route refuses the read.
#   ci-probe.sh [<head sha>]
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SHA=${1:-aee545deaf5a49a3092b3e8e9d4e265b8170ce70}

ask() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs?head_sha=$SHA&event=workflow_dispatch&per_page=50" \
    --jq '.workflow_runs[] | select(.path | endswith("models-t1-unit-tests.yaml")) | [.id, .status, (.conclusion // "")] | @tsv' 2>&1
}

out=$(ask); rc=$?
if [ "$rc" -eq 75 ]; then
  echo "t934-ci: the read of the Tier 1 run is queued for the workstation"
  exit 75
fi
if [ "$rc" -ne 0 ]; then
  echo "t934-ci: the read failed (rc $rc): $out"
  case "$out" in *refused*) exit 2 ;; esac
  exit 1
fi

# Newest first: the first row is the last run dispatched on this head.
t1=$(printf '%s\n' "$out" | awk -F'\t' '$1 ~ /^[0-9]+$/ { print $1 " " $2 "/" $3; exit }')
echo "t934-ci: Tier 1 minimax-h3 run on ${SHA:0:12}: ${t1:-not listed yet}"
case "$t1" in *" completed/"*) exit 0 ;; esac
ask >/dev/null   # a read is answered once: ask again for the next call
exit 1
