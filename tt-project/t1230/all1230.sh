#!/bin/bash
# all1230.sh: the blx04 legs of task #1230 (the user's order, message id 2779) in order, one job at a time, each a
# chain1230.sh chain; after each leg post1230.sh makes the served exports, the rows, the pairs and the stills on the
# CPU and sends the rows (a note and the 'LCM rows:' notify). When the last leg has ended it touches the marker the
# other FastH3 tasks hold their blx04 jobs for.
#   leg a  v1t      start picture 8, 4, 6 forwards, Euler then LCM; then first+last frames at 4 forwards, Euler then LCM
#   leg r  v1tref   one plain reference picture, 4 forwards, Euler then LCM (the coordinator's update of 06:10 PST:
#                   the first+last and reference clips go right after the first start-picture job)
#   leg m  v1tm025  the Mystic fuse, start picture, 8 forwards, Euler then LCM
# Launch: ttp detach all1230 --idle-ok "waits on the blx04 broker" -- bash all1230.sh
# A relaunch skips a leg that ended clean and takes up a job a stop left in the broker (chain_job's state file).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1230; P=/home/smarton/fasth3/tt-metal/tt-project
MARK=/home/smarton/fasth3/private/urgent-2779-rows-out
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S=ex4s-10; stop=0
leg() {  # <name> <label> <plan> <optional plan>
  local n=$1 l=$2 rc
  [ $stop = 0 ] || { echo "$n: skipped after a device fault $(now)" >> $D/all1230.log; return; }
  if [ "$(cat $D/$n.done 2>/dev/null)" = 0 ] && [ -e $R/out/$l/done ]; then
    echo "$n: kept already $(now)" >> $D/all1230.log
  else
    bash $D/chain1230.sh "$n" "$l" "$3" "$4" 2 >> $D/all1230.log 2>&1
    rc=$(cat $D/$n.done 2>/dev/null); echo "$n: chain ended ${rc:-none} $(now)" >> $D/all1230.log
    [ "$rc" != 99 ] || stop=1
  fi
  if grep -q '^# READY1230POST' $D/post1230.sh 2>/dev/null; then
    $P/harness/bin/fasth3-cpu bash $D/post1230.sh $l > $D/post-$l.log 2>&1; echo "$n: post ended $? $(now)" >> $D/all1230.log
  else
    echo "$n: post1230.sh not ready, rows not sent $(now)" >> $D/all1230.log
  fi
}
leg c1230a v1t $S-f8-eu-s44,$S-f8-lcm-s44,$S-f4-eu-s44,$S-f4-lcm-s44,$S-f6-eu-s44,$S-f6-lcm-s44,ex4fl-10-f4-eu-s44,ex4fl-10-f4-lcm-s44 -
leg c1230r v1tref ex4r-10-f4-eu-s44,ex4r-10-f4-lcm-s44 -
leg c1230m v1tm025 $S-f8-eu-s44,$S-f8-lcm-s44 -
touch $MARK
echo "all legs ended $(now); marker $MARK touched" >> $D/all1230.log
ttp note "task #1230: the last blx04 job of the message id 2779 order has ended $(now); $MARK exists, so the held FastH3 jobs may go" >> $D/all1230.log 2>&1 || true
