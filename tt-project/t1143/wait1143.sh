#!/bin/bash
# wait1143.sh <chain> [<chain>...]: a hand-off's retry_when for task #1143 (model-free, read-only, seconds).
# Exit 0 once every named chain of seq1143.sh ended (its <chain>.done exists: the job was read and its clips
# exported), or once the sequencer (its .rc path: seq.rcpath here) ended or is gone; 1 while a chain still waits on its blx04 job.
# The waiting line names the job and where the broker's rows show it now.
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname "$D"); RC=$(cat "$D/seq.rcpath" 2> /dev/null || echo $P/state/runs/4166/t1143-seq2.rc)
"$P/harness/bin/ttp" detach --check "$RC" > /dev/null 2>&1; s=$?
case $s in 0|4) echo "t1143: sequencer $(basename "$RC" .rc) ended or is gone (check $s)"; exit 0 ;; esac
for N in "$@"; do
  [ ! -e "$D/$N.done" ] || continue
  id=$(awk '$2 == "job" { i = $3 } END { print i }' "$D/$N.state" 2> /dev/null)
  row=$(timeout 30 tt-device-mcp status 2> /dev/null | awk -v id="$id" '/^RUNNING/ { s = "running" } /^QUEUED/ { s = "waiting, place " }
    /^RECENT/ { exit } id != "" && s == "running" && $1 == id { print s; exit } id != "" && s != "running" && $2 == id { print s $1; exit }')
  echo "t1143: chain $N waits on blx04 job ${id:-(not submitted yet)} (${row:-in no waiting or running row of the broker})"; exit 1
done
echo "t1143: chains ended: $(for N in "$@"; do printf '%s=%s ' "$N" "$(cat "$D/$N.done")"; done)"; exit 0
