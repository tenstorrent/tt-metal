#!/bin/bash
# finish1203.sh: waits for the h3-10eros chain's driver to end (t1203/eros1203.done) and for the LightX2V readings, then
# reads the h3-10eros joins and writes the comparison table (read1203.sh er, cmp). Model-free; touches finish1203.done at
# its end whatever the outcome. Gives up at the epoch in $1.
B=/home/smarton/fasth3/tt-metal/tt-project; D=$B/t1203; X=/home/smarton/fasth3/private/lightx2v-served/chain4
until [ -e $D/eros1203.done ] && [ -e $D/after1203.done ]; do
  [ "$(date +%s)" -lt "$1" ] || { echo "finish1203: gave up waiting at $(TZ=America/Los_Angeles date '+%H:%M PST')"; touch $D/finish1203.done; exit 1; }
  sleep 30
done
rc=0
if [ "$(ls /home/smarton/fasth3/data/t1203/out/erd/erd-ex4s-n243-f4-e-s44-k*.json 2>/dev/null | grep -c .)" -ge 4 ]; then
  $B/harness/bin/fasth3-cpu bash $D/read1203.sh er || rc=1
  [ ! -e $X/read/lx.done ] || [ ! -e $X/read/er.done ] || $B/harness/bin/fasth3-cpu bash $D/read1203.sh cmp || rc=1
else echo "finish1203: fewer than 4 h3-10eros clips, nothing read"; rc=1; fi
touch $D/finish1203.done; exit $rc
