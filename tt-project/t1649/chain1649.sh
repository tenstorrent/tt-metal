#!/bin/bash
# t1649: one lane's restage as a detached job. It waits, outside any lock, for that lane's dry-case verdict in
# /home/smarton/fasth3/data/t1649/dry-all.log (dry1649.sh), and only after "all ok" takes the lane's lock itself and
# runs restage1649.sh under it. Exit: restage1649.sh's code, or 6 when the dry cases missed or gave no verdict.
#   ttp detach --step none --idle-ok "waits on the <lane> lock" --retry 3 --retry-rc 75 --retry-delay 300 restage-<lane> -- bash tt-project/t1649/chain1649.sh <lane>
set -uo pipefail
LANE=${1:?lane}
case $LANE in yyz2-d30u08) n=1588 ;; yyz2-c21u08) n=1593 ;; yyz2-d26u08) n=1594 ;; *) echo "lane?"; exit 2 ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; L=/home/smarton/fasth3/data/t1649/dry-all.log; i=0
until grep -qE "^DRY: $n (all ok|MISS)" $L 2> /dev/null; do
  sleep 15; i=$((i + 1)); [ $i -lt 120 ] || { echo "chain1649 $LANE: no dry verdict for $n in 30 min: no restage"; exit 6; }
done
grep -q "^DRY: $n all ok" $L || { echo "chain1649 $LANE: the dry cases of $n missed: no restage"; exit 6; }
echo "chain1649 $LANE: dry cases of $n all ok; taking the lane's lock"
exec ttp lock --timeout 0 $LANE -- bash $P/t1649/restage1649.sh $LANE
