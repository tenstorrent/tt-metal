#!/bin/bash
# task 1443: waits for chain j1 (blx04 job of label P) to end, then runs the CPU-only looks and rows (rows1443.sh)
# through fasth3-cpu. usage: ttp detach r1443a --idle-ok "waits on chain j1 (blx04 broker)" -- bash tt-project/t1443/after-j1.sh
P=/home/smarton/fasth3/tt-metal
D=$P/tt-project/t1443
RC=${1:-$P/tt-project/state/runs/5247/c1443a.rc}
end=$(( $(date +%s) + 12 * 3600 ))
while [ ! -e $D/j1.done ] && [ ! -e "$RC" ]; do
  [ "$(date +%s)" -lt $end ] || { echo "after-j1: chain j1 did not end in 12 h"; exit 9; }
  sleep 30
done
sleep 5
echo "after-j1: chain j1 ended $(TZ=America/Los_Angeles date '+%H:%M PST'): $(cat $D/j1.done 2>/dev/null | head -c 300)"
tail -c 800 $D/j1.results 2>/dev/null
cd $P && tt-project/harness/bin/fasth3-cpu bash $D/rows1443.sh
rc=$?
echo "after-j1: rows1443.sh rc $rc $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit 0
