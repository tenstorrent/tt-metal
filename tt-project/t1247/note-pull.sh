#!/bin/bash
# note-pull.sh <chain name>: one `ttp note` line each time a queued job of the chain is cancelled for order 2848
# (coordinator update of 10:32 PST 2026-12-03: such a cancel, with the job id listed in
# /home/smarton/fasth3/private/urgent-2848-pulled.txt, is no failure, no result and no try; the chain resubmits the
# same job unchanged by itself). Reads the chain's .results file only; ends when the chain's .done file exists or
# after 8 h. Launch: ttp detach --idle-ok "watches chain1247's results file" note-pull -- bash note-pull.sh chain1247
D=$(cd "$(dirname "$0")" && pwd); N=${1:?chain name}; PULLED=/home/smarton/fasth3/private/urgent-2848-pulled.txt
end=$(( $(date +%s) + 28800 ))
while [ "$(date +%s)" -lt $end ]; do
  for id in $(sed -n 's/.* job=\([0-9][0-9]*\) cancelled in the queue.*/\1/p' "$D/$N.results" 2>/dev/null); do
    grep -qx "$id" "$D/$N.pull-noted" 2>/dev/null && continue
    listed="not listed in $PULLED"; grep -qw "$id" "$PULLED" 2>/dev/null && listed="listed in $PULLED"
    ttp note "task #1247 $N: blx04 job $id was cancelled in the queue at $(grep " job=$id cancelled" "$D/$N.results" | tail -1 | grep -oE '[0-9]{2}:[0-9]{2} PST$') ($listed; order 2848's jobs go first). No failure and no try of ours: the chain resubmits the same job unchanged." && echo "$id" >> "$D/$N.pull-noted"
  done
  [ ! -e "$D/$N.done" ] || exit 0
  sleep 60
done
