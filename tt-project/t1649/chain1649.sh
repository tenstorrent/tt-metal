#!/bin/bash
# t1649: one lane's restage as a detached job that waits on the lane's lock (ttp detach --lock). A gate: only after that
# lane's dry cases (dry1649.sh, /home/smarton/fasth3/data/t1649/dry-all.log) read "all ok" does it run restage1649.sh.
# Exit: restage1649.sh's code, or 6 when the dry cases missed or gave no verdict.
#   ttp detach --lock <lane> --step deploy --idle-ok "waits on the <lane> lock" restage-<lane> -- bash tt-project/t1649/chain1649.sh <lane>
set -uo pipefail
LANE=${1:?lane}
case $LANE in yyz2-d30u08) n=1588 ;; yyz2-c21u08) n=1593 ;; yyz2-d26u08) n=1594 ;; *) echo "lane?"; exit 2 ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; L=/home/smarton/fasth3/data/t1649/dry-all.log
grep -q "^DRY: $n all ok" $L 2> /dev/null || { echo "chain1649 $LANE: the dry cases of $n missed or gave no verdict: no restage"; exit 6; }
echo "chain1649 $LANE: dry cases of $n all ok"
exec bash $P/t1649/restage1649.sh $LANE
