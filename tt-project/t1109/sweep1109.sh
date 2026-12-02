#!/bin/bash
# sweep1109.sh <ltx-rt commit> <label>...: the labels' chains one after another, in the order given (blx04's submit
# script lets one job of a task wait or run at a time, so a later label's job is submitted the minute the one
# before it ended). A label's exports and strips go on while the next label's job is submitted.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" sweep1109 -- bash sweep1109.sh <commit> s010 s015 s005 s025
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
SHA=${1:?commit}; shift
for L in "$@"; do
  N=chain1109-$L
  rm -f $D/$N.jobs
  bash $D/chain1109.sh "$SHA" $L >> $D/sweep1109.log 2>&1 &
  pid=$!
  while [ ! -e $D/$N.jobs ] && kill -0 $pid 2> /dev/null; do sleep 15; done
  echo "$L: jobs over $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/sweep1109.log
  [ ! -e $D/$N.safety_stop ] || { echo "$L: safety stop, the sweep ends" >> $D/sweep1109.log; break; }
done
wait
echo "sweep over $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/sweep1109.log
