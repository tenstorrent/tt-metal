#!/bin/bash
# chain1511tt.sh <commit> <label>:<plan> [<label>:<plan> ...]: task 1511's timing arms one after the other, each through
# chain1511t.sh (its own state files); stops at the first arm that does not end clean. Last line of $R/RESULT-tt.txt: `CHAIN1511TT DONE`.
#   ttp detach chain1511tt --idle-ok "waits on the blx04 broker" -- bash <this folder>/chain1511tt.sh <commit> <label>:<plan> ...
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1511; C=$1; shift; rc=0
for a in "$@"; do
  bash $D/chain1511t.sh $C "${a%%:*}" "${a#*:}"; r=$?
  echo "arm ${a%%:*} rc=$r $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $R/RESULT-tt.txt
  [ $r = 0 ] || { rc=$r; break; }
done
echo "CHAIN1511TT DONE rc=$rc" >> $R/RESULT-tt.txt; exit $rc
