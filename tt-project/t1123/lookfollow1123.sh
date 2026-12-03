#!/bin/bash
# lookfollow1123.sh <rc file of the running sequence> <row>...   (run detached: ttp detach ... --idle-ok)
# Model-free: for each row named (v1nlx, v1nhf), waits until the sequence's chain of the row ended (chains/<row>.done),
# then runs the RULE.txt look of the row's stack (look1123a.py <row without lx or hf>, about 8 min, through fasth3-cpu) and writes
# chains/look-<row>.rc (the look's exit code, or `skipped: <why>`) and chains/look-<row>.log. The task's wait
# (waitlook1123.sh) wakes on that file, so a wake finds the crop sheets, pairs and difference videos made.
# A row whose chain did not end 0, or a sequence that ended without the row, gets `skipped` and no look.
set -u
SEQ=${1:?the running sequence rc file}; shift
D=$(cd "$(dirname "$0")" && pwd); C=$D/chains
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
for row in "$@"; do
  M=$C/look-$row.rc
  [ ! -e $M ] || continue
  until [ -e $C/$row.done ]; do
    [ ! -e "$SEQ" ] || { sleep 5; [ -e $C/$row.done ] || { echo "skipped: the sequence ended without row $row ($(now))" > $M; continue 2; }; }
    sleep 60
  done
  rc=$(cat $C/$row.done)
  if [ "$rc" != 0 ] || [ ! -e $C/$row.exported ]; then echo "skipped: row $row ended with chain code ${rc:-none}, exported file $([ -e $C/$row.exported ] && echo there || echo missing) ($(now))" > $M; continue; fi
  S=$(mktemp -d)
  (cd $S && $D/../harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/look1123a.py ${row%??}) > $C/look-$row.log 2>&1; rc=$?
  rmdir $S 2> /dev/null
  echo $rc > $M.tmp && mv $M.tmp $M
done
