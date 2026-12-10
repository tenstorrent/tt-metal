#!/bin/bash
# t1675, project host side: the chain of this task's three device jobs on lane yyz2-d30u08 (job body: job1675.sh,
# rule: RULE-1675.md). Made from t1672/chain1672.sh. Each job is sent once (a tag that started an arm is never sent
# again: at most 3 device jobs), each in its own hold of the lane's lock, 570 s at most, never more:
#   t1675-j1  p    our tip under the streaming profiler, cold profiled-kernel cache
#   t1675-j3  opd  our tip unprofiled as served, then profiled warm (same job: the overhead bucket), then
#                  MINIMAX_H3_DYNAMIC_LENGTH=1 unprofiled if 120 s are left
#   t1675-j2  q    the author's branch under the profiler (this task's own copies of task 1672's tree and build)
# j1 ending with anything but done or stopped-on-time ends the chain: the wake reads why before another job is spent.
# Launch: ttp detach chain1675 --idle-ok "waits on the yyz2-d30u08 lock" --resumable -- bash tt-project/t1675/chain1675.sh
# Files: $D/job-<tag>.try<n>.log (the job's own output), $D/results.txt, $D/done-<tag>; the box's out/ss1675* and
# jobs/t1675-* are copied to $L after each job (no clips, no frames).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1675
A=yyz2-d30u08; LK=yyz2-d30u08; F=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1675/chain; L=/home/smarton/fasth3/data/t1675/lane-yyz2-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TTP=$(command -v ttp || echo $P/harness/bin/ttp)
say() { echo "[chain1675] $(TZ=America/Toronto date '+%H:%M:%S %Z') $*"; }
STOP=0
trap 'STOP=1' TERM INT HUP
nap() { sleep $1 & wait $!; }

if [ "${1:-}" = _job ]; then   # under the lane's lock: one ssh that runs the job body; a stop goes to the body by its pid
  shift; tag=$1; bud=$2
  # the body may wait 300 s for Quad's soak and 90 s for the load before its budget starts
  timeout -s TERM -k 5 $((bud + 420)) $SSH -o ServerAliveInterval=30 $A $F/bin/job1675.sh "$@" < /dev/null &
  sp=$!; told=0
  while kill -0 $sp 2> /dev/null; do
    if [ $STOP = 1 ] && [ $told = 0 ]; then
      told=1; say "stop asked: the job body is told on the box"
      timeout 25 $SSH $A $F/bin/job1675.sh --stop $tag < /dev/null
    fi
    nap 1
  done
  wait $sp; r=$?
  case $r in 255|124|137|143)
    say "the ssh ended with $r: waiting for the job body to end on the box (its lock file); the lane's lock stays held"
    n=0
    until timeout 25 $SSH $A "flock -n $F/job.lock true" < /dev/null; do n=$((n + 1)); [ $n -lt 80 ] || break; nap 10; done
    rr=$(timeout 25 $SSH $A "sed -n 's/^rc=\([0-9]*\).*/\1/p' $F/jobs/$tag/result 2> /dev/null" < /dev/null)
    [ -z "$rr" ] || { say "the job's own result file says rc $rr"; r=$rr; } ;;
  esac
  exit $r
fi

mkdir -p $D $L || exit 3
# The route to the lane is a forward on the user's Mac: a lost route is no fault of the box. reach waits for it with
# no lock held, a read-only test once a minute; it returns 7 when a stop is asked.
reach() {
  local told=0
  while ! timeout 30 $SSH $A true < /dev/null > /dev/null 2>&1; do
    [ $STOP = 0 ] || return 7
    [ $told = 1 ] || { told=1; say "the route to $A is down: waiting for it, no lock held"; }
    echo "$(date +%s)" > $D/ROUTE-DOWN
    nap 60
  done
  [ $told = 0 ] || say "the route to $A is back"
  rm -f $D/ROUTE-DOWN
  return 0
}
back() {
  local i
  for i in 1 2 3; do
    nice -n 19 rsync -azR --timeout=120 --max-size=500m -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' \
      --exclude '*.npy' --exclude '*.mp4' --exclude '*.yuv' --exclude '*.pt' --exclude '*.wav' \
      "$A:$F/./out/ss1675*" ":$F/./jobs/t1675-*" $L/ > $D/rsync.log 2>&1 && return 0
    nap 20
  done
  say "results not all copied back: $(tail -n 1 $D/rsync.log | cut -c1-160)"
  return 1
}
run() {  # run <tag> <budget s> <arms> <n>
  local tag=$1 try=0 r lp told
  if [ -s $D/done-$tag ]; then
    say "$tag was sent already: $(cat $D/done-$tag)"
    return "$(sed -n 's/^rc=\([0-9]*\).*/\1/p' $D/done-$tag)"
  fi
  while :; do
    try=$((try + 1))
    [ $STOP = 0 ] || return 7
    reach || return 7
    if ! $TTP occupancy $A --step test > $D/occupancy.txt 2>&1; then
      say "$A is occupied ($(head -c 160 $D/occupancy.txt | tr '\n' ' ')): next look in 5 min"
      [ $try -lt 30 ] || return 75
      nap 300; continue
    fi
    say "$tag try $try: waiting for the lock $LK"
    $TTP lock --step test $LK -- $H/chain1675.sh _job "$@" > $D/job-$tag.try$try.log 2>&1 &
    lp=$!; told=0
    while kill -0 $lp 2> /dev/null; do
      if [ $STOP = 1 ] && [ $told = 0 ]; then told=1; kill -TERM $lp 2> /dev/null; fi
      nap 2
    done
    wait $lp; r=$?
    reach && back
    say "$tag try $try: rc $r; $(grep -aE 'job1675 .*(DONE|STOPPED|FAILED|SOAK|not started|another FastH3)' $D/job-$tag.try$try.log | tail -n 4 | cut -c1-200 | tr '\n' ';')"
    echo "$tag try=$try rc=$r at=$(date +%s)" >> $D/results.txt
    case $r in
    75|76)  # busy, or Quad's soak did not hand over: nothing was opened, so it is the same job sent again
      if [ ! -s $L/jobs/$tag/arms.txt ] && [ $try -lt 30 ] && [ $STOP = 0 ]; then nap 120; continue; fi ;;
    esac
    echo "rc=$r try=$try at=$(date +%s)" > $D/done-$tag
    return $r
  done
}
say "start: three device jobs on $A under the lock $LK, each 570 s at most"
run t1675-j1 570 p 1; r1=$?
case $r1 in 0|7) ;; *) say "end: j1 (ours, cold profile) ended with $r1; j3 and j2 are not sent"; exit 0 ;; esac
[ $STOP = 0 ] || { say "end: stop asked after j1"; exit 7; }
run t1675-j3 570 opd 3; r3=$?
case $r3 in 0|7) ;; *) say "end: j1 $r1, j3 (ours, warm) ended with $r3; j2 is not sent"; exit 0 ;; esac
[ $STOP = 0 ] || { say "end: stop asked after j3"; exit 7; }
run t1675-j2 570 q 2; r2=$?
say "end: j1 $r1, j3 $r3, j2 $r2"
exit 0
