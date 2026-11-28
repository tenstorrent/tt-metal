#!/usr/bin/env bash
# Wait probe for the two CI runs on draft PR 66703's head (model-free; one GitHub read per call).
# Exit 0 once both runs have ended, 1 while one still runs, 75 while the read is queued for the
# workstation, 2 when the gh route refuses the read.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SHA=1b93111a04179abbcfbd504e91281f224373f7f9
GATE=46093259820
T1=46093269520

ask() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs?head_sha=$SHA&per_page=50" \
    --jq '.workflow_runs[] | [.id, .status, (.conclusion // "")] | @tsv' 2>&1
}

out=$(ask); rc=$?
if [ "$rc" -eq 75 ]; then
  echo "t842-ci: the read of both runs is queued for the workstation"
  exit 75
fi
if [ "$rc" -ne 0 ]; then
  echo "t842-ci: the read failed (rc $rc): $out"
  case "$out" in *refused*) exit 2 ;; esac
  exit 1
fi

state() { printf '%s\n' "$out" | awk -F'\t' -v id="$1" '$1 == id { print $2 "/" $3 }'; }
gate=$(state "$GATE"); t1=$(state "$T1")
echo "t842-ci: PR Gate ${gate:-missing}, Tier 1 minimax-h3 ${t1:-missing}"
case "$gate" in completed/*) ;; *) ask >/dev/null; exit 1 ;; esac   # a read is answered once: ask again for the next call
case "$t1" in completed/*) ;; *) ask >/dev/null; exit 1 ;; esac
exit 0
