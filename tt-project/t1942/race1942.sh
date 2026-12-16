#!/bin/bash
# Task 1942: bash race1942.sh <name> <blx04 chain step> <epoch from which yyz2-c21u08 may take the job>
# One timing job, on the box that reads usable first (addendum 23:30 PST 12-15, order o953): blx04 at a free read of the
# users-first check (ttp occupancy, never bypassed; chain1942.sh and blx04-submit.sh check again), or from the given time
# yyz2-c21u08 through tt-buddy's broker (send1942c.sh, only once <data>/c21.ready says the kit is staged and checked
# there). The first box that reads usable gets the job and the other is not asked again: never the same job on both.
# <data>/<name>.box names the box that took it.
set -uo pipefail
NAME=${1:?name}; STEP=${2:?blx04 chain step}; FROM=${3:?epoch}
Q=/home/smarton/fasth3/data/t1942; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') race $NAME: $*" | tee -a $Q/chain-steps.log; }
rm -f $Q/$NAME.box
say "waiting: blx04 at a free read of the users-first check, yyz2-c21u08 from $(TZ=America/Los_Angeles date -d @$FROM '+%H:%M PST')"
while :; do
  if $TTP occupancy blx04 --step test > /dev/null 2>&1; then
    say "blx04 reads free: the job goes to its broker"; echo blx04 > $Q/$NAME.box
    exec bash $D/chain1942.sh $NAME "$STEP"
  fi
  if [ "$(date +%s)" -ge "$FROM" ] && [ -e $Q/c21.ready ] && bash $D/send1942c.sh usable; then
    say "blx04 still holds a user's stream: the job goes to yyz2-c21u08"; echo yyz2-c21u08 > $Q/$NAME.box
    exec bash $D/send1942c.sh send $NAME
  fi
  sleep 30
done
