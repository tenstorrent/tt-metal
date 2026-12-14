#!/bin/bash
# t1852: the repeat of task 1833's measure job (label nr3) goes out when yyz2-d30u08's 1-minute host load reads under
# 20, and its 5-minute load under 30, so that a one-minute dip between two CPU renders sends nothing. The job checks
# the load again at its start: one that waited in the broker's queue and finds 20 or more opens nothing (its exit 75
# ends 0 for the broker, send1833.sh) and the next gap sends another, at most $MAXJOBS jobs. One load read a minute.
# Ends 0 with the plan's rows read, 75 at the deadline or after $MAXJOBS jobs with the plan not done, else the
# sender's own code. Usage: wait1852.sh  (T1852_WAIT_S: seconds to wait, default 10 h)
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$P/t1833
O=/home/smarton/fasth3/data/split-voice-newrefs/out1833/nr3
BOX=yyz2-d30u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
END=$(($(date +%s) + ${T1852_WAIT_S:-36000})); MAXJOBS=4; LAST=
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
nap() { sleep "$1" & wait $!; }
jobs_sent() { [ -s $O/sent.all ] && grep -c . $O/sent.all || echo 0; }
mkdir -p $O || exit 3
START=$(jobs_sent)
while [ "$(date +%s)" -lt $END ]; do
  [ -e $O/done ] && break
  [ $(($(jobs_sent) - START)) -lt $MAXJOBS ] || { say "$MAXJOBS jobs sent and the plan is not done: stopping here"; exit 75; }
  L=$($SSH $BOX "cut -d' ' -f1,2 /proc/loadavg" 2> /dev/null) || L=
  if [ -n "$L" ] && echo "$L" | awk '{exit !($1 < 20 && $2 < 30)}'; then
    say "host load $L (1 min, 5 min): sending"
    bash $HERE/send1833.sh nr3; c=$?
    [ -e $O/done ] && break
    case $c in
      0) say "the job opened nothing or stopped early (no done file): waiting for the next gap" ;;
      75) say "the sender sent nothing or its job is not over (exit 75): waiting for the next gap" ;;
      *) say "the sender failed (exit $c)"; exit $c ;;
    esac
    LAST=
  else
    # one line per change of the tens, not one a minute
    K=${L%%.*}; K=$((${K:-999} / 10))
    [ "$K" = "$LAST" ] || say "host load ${L:-not read}: waiting for under 20 (1 min) and under 30 (5 min)"
    LAST=$K
  fi
  nap 60
done
[ -e $O/done ] || { say "deadline: the load was never under 20 long enough; nothing more sent"; exit 75; }
say "plan done: $(grep -E '^ROWS' $O/read.txt | cut -c1-300)"
exit 0
