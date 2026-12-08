#!/bin/bash
# t1482: on_pass_cmd of the wait on the push that push.sh started (retry_when: push-probe.sh). Note-only context.
# Landed: posts the landed note and the reply to sulphur's note e60ec25e985b0916 (each once), files the receipt of
# obligation o569 (once, not fatal), writes the done hand-off to $TTP_RESULT, exit 0.
# Exit 3: the push ended without landing, or the head is not on ltx-rt. 4: a note was refused. 6: no $TTP_RESULT.
# Any non-zero exit wakes the task to judge. Safe to run twice (landed.noted, sulphur.noted, receipt.filed).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/worktrees/t1482/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
WT=$P/tt-project/worktrees/t1482-land; TTP=$P/tt-project/harness/bin/ttp
TESTED=3d4f3384d7bf4431e6dc62d26c05b6cd48e325a1
[ -n "$TTP_RESULT" ] || { echo "no \$TTP_RESULT: this runs as the wait's on_pass_cmd"; exit 6; }
case "$TTP_RESULT" in $P/tt-project/state/runs/*/*) ;; *) echo "\$TTP_RESULT is outside the project's run folder"; exit 6;; esac
[ -s $S/push.marker ] || { echo "no push was started (no $S/push.marker)"; exit 3; }
$TTP push --result "$(cat $S/push.marker)" --pushed; rc=$?
[ $rc = 0 ] || { echo "the push did not land (ttp push --result --pushed rc $rc): read its log and judge"; exit 3; }
# The landed commit: the push record's `sha` (it differs from the tested head when ttp push rebased); without a
# readable record, the land worktree's head, if origin/ltx-rt holds it.
m=$(cat $S/push.marker); mf=$m; [ -f "$mf" ] || mf=$P/$m; [ -f "$mf" ] || mf=$P/tt-project/state/pushes/$m.json
sha=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['sha'] if d.get('status') == 'pushed' and d.get('target') == 'origin/ltx-rt' else '')" "$mf" 2>/dev/null)
if ! echo "$sha" | grep -qE '^[0-9a-f]{40}$'; then
  sha=$(git -C $WT rev-parse HEAD) || exit 3
  tip=$(git -C $WT rev-parse origin/ltx-rt) || exit 3
  git -C $WT merge-base --is-ancestor $sha $tip || { echo "the land worktree's head $sha is not on origin/ltx-rt ($tip)"; exit 3; }
fi
if [ ! -s $S/landed.noted ]; then
  $TTP note "landed: $sha ErosMax fast stream cell: colour mode const on by default (key MINIMAX_H3_REFINE_COLOR, off = as served byte for byte): https://github.com/tenstorrent/tt-metal/commit/$sha" \
    || { echo "the landed note was refused"; exit 4; }
  echo $sha > $S/landed.noted
fi
if [ ! -s $S/sulphur.noted ]; then
  text=$(sed "s/<SHA>/$sha/g" $D/sulphur-reply.txt)
  [ ${#text} -le 4000 ] || { echo "the reply to sulphur is over 4,000 characters"; exit 4; }
  $TTP note --reply e60ec25e985b0916 "$text" > $S/sulphur.out 2>&1 || { echo "the reply to sulphur was refused:"; tail -5 $S/sulphur.out; exit 4; }
  echo $sha > $S/sulphur.noted
fi
if [ ! -s $S/receipt.filed ]; then
  $TTP obligation receipt o569 "landed $sha on ltx-rt (https://github.com/tenstorrent/tt-metal/commit/$sha): colour mode const on by default for the ErosMax fast stream cell, off = as served byte for byte (blx04 jobs 012 and 015 on fa1194d1e2ca, job 111 on the same commit rebased onto task 1487's 15bb9b9ec960, job 148 on it rebased onto ltx-rt 74111facfc6f as 3d4f3384d7bf; where the landed commit differs from 3d4f3384d7bf, ttp push moved it with no conflict and only the CPU checks ran on it); the landed note and the reply to sulphur's note e60ec25e985b0916 are sent; all ten cells have rows in the hand-off" --task 1482 > $S/receipt.out 2>&1 \
    && echo $sha > $S/receipt.filed || { echo "the receipt of o569 was not filed (not fatal):"; tail -3 $S/receipt.out; }
fi
SHA=$sha TESTED=$TESTED python3 $D/done_handoff.py || exit 6
