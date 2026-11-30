#!/bin/bash
# t1046: the steps of after1046.sh that follow scoring, for a cell whose scoring ran outside it: background
# summary, gate, table, the copies in the sheet folder and the pairs README. Host CPU only, each step through
# fasth3-cpu under nice -n 19.
#   bash post1046.sh <plan name> [<rc file of a scoring list call>...]
# With rc files it first waits for all 40 score lines, and gives up once every listed call has ended without them.
set -o pipefail
N=${1:?plan name}; shift
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/harness/bin
R=/home/smarton/fasth3/data/t927; S=/home/smarton/fasth3/private/t927-stepcache/6s-keyframe; O=$R/out_${N}_f158
C="nice -n 19 $H/fasth3-cpu"
scored() { grep -l '^VB ' $O/vb/*.log 2> /dev/null | wc -l; }
end=$(($(date +%s) + 7200))
while [ "$(scored)" -lt 40 ] && [ $# -gt 0 ]; do
  left=0; for rc in "$@"; do [ -e "$rc" ] || left=1; done
  if [ $left = 0 ] && [ "$(scored)" -lt 40 ]; then echo "[post1046] every scoring call ended with $(scored) of 40 clips scored"; exit 3; fi
  [ "$(date +%s)" -lt $end ] || { echo "[post1046] $(scored) of 40 clips scored after 2 h"; exit 4; }
  sleep 20
done
[ "$(scored)" -ge 40 ] || { echo "[post1046] $(scored) of 40 clips scored: no table"; exit 1; }
echo "[post1046] 40 clips scored at $(date -u +%FT%TZ)"
$C python3 -I $P/t932/cam932.py $O > $O/cam.txt 2>&1; echo "[post1046] cam rc=$?"
$C python3 -I $P/t932/gate932.py $O/vb off on > $O/gate.txt 2>&1; echo "gate rc=$?" >> $O/gate.txt; tail -1 $O/gate.txt
$C python3 -I $D/table1046.py $O > $O/table.txt 2>&1; t=$?; echo "[post1046] table rc=$t"
cp $O/table.txt $O/gate.txt $O/cam.txt $O/pick.json $S/ || t=1
bash $D/pairs1046.sh $O $S > $O/pairs.log 2>&1; p=$?; echo "[post1046] pairs rc=$p"
grep -h '^CHECK\|^NUMBERS\|^MISSING' $O/pairs.log $O/table.txt
[ $t = 0 ] && [ $p = 0 ]
