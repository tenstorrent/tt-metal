#!/bin/bash
# chain1672.sh (project host, detached): task 1672's device jobs on yyz2-d30u08.
#   chain1672.sh <staging rc file>             wait for the staging, prepare, then the jobs
#   chain1672.sh _job <tag> <budget> <arms> <n>  (inside `ttp lock`) one job by ssh
# Jobs, one lock hold each (both arms of a repetition are inside one job, so inside one hold):
#   t1672-j1 h   his tree alone: it compiles its kernels on the lane; its timed clips are spare rows
#   t1672-j2 oh  repetition 1, ours first
#   t1672-j3 ho  repetition 2, his first
# No lock is held across a copy or a CPU step. A job on record (job-<n>.result) is never run again.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
H=$P/t1672
A=yyz2-d30u08
LK=yyz2-d30u08
F=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1672/chain
L=/home/smarton/fasth3/data/t1672/lane-yyz2-d30u08
OUR=f45ee407c95dc6400ca714e15b36277108b3f2db
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TTP=$(command -v ttp || echo $P/harness/bin/ttp)
say() { echo "[chain1672] $(TZ=America/Toronto date '+%H:%M:%S %Z') $*"; }
STOP=0
trap 'STOP=1' TERM INT HUP

if [ "${1:-}" = _job ]; then
  shift
  tag=$1; bud=$2
  t0=$(date +%s)
  say "job $tag starts (budget $bud s, arms $3, host load $(cut -d' ' -f1 /proc/loadavg))"
  timeout -s TERM -k 5 $((bud + 15)) $SSH -o ServerAliveInterval=30 $A $F/bin/abjob1672.sh "$@" < /dev/null &
  sp=$!
  sent=0
  stopjob() {
    sent=1
    say "stop asked: writing the job's stop file"
    $SSH $A "mkdir -p $F/jobs/$tag && echo 'the chain was asked to stop' > $F/jobs/$tag/stop-request" < /dev/null
  }
  while [ -d /proc/$sp ]; do
    [ $STOP = 1 ] && [ $sent = 0 ] && stopjob
    sleep 2
  done
  wait $sp
  rc=$?
  [ $STOP = 1 ] && [ $sent = 0 ] && stopjob
  case $rc in
    255 | 124 | 137 | 143)
      say "ssh ended $rc: the job may still run; waiting for its lock on the lane"
      while [ "$(date +%s)" -lt $((t0 + bud + 30)) ]; do
        $SSH $A "flock -n $F/job.lock true" < /dev/null && break
        sleep 10
      done
      ;;
  esac
  say "job $tag ended rc $rc after $(($(date +%s) - t0)) s"
  exit $rc
fi

RC=${1:?usage: chain1672.sh <staging rc file>}
mkdir -p $D $L || exit 3
exec 9> $D/chain.lock
flock -n 9 || { say "another chain1672 runs"; exit 75; }

# 0. the staging (stage1672.sh, detached by the worker); more tries here when it did not finish
say "waiting for the staging ($RC)"
while [ ! -s "$RC" ]; do
  [ $STOP = 0 ] || { say "stop asked"; exit 7; }
  sleep 20
done
try=0
while :; do
  [ $STOP = 0 ] || { say "stop asked"; exit 7; }
  $SSH $A "test -e $F/t1672/DONE-stage1672" < /dev/null
  r=$?
  [ $r = 0 ] && break
  try=$((try + 1))
  [ $try -le 8 ] || { say "the staging is not done after 8 more tries: no device job"; exit 3; }
  if [ $r = 1 ]; then
    say "staging try $try"
    $H/stage1672.sh $OUR >> $D/stage.log 2>&1
    say "staging try $try ended rc $?"
  else
    say "ssh rc $r"
  fi
  sleep 60
done
say "the trees are on the lane"

# 1. prepare: job body, drivers and their sums to the lane; CPU-only collect check of each driver
(cd $H && sha256sum drive_ours1672.py drive_his1672.py) > $D/SHA256SUMS || exit 3
ok=0
for t in 1 2 3; do
  tar -C $H -cz abjob1672.sh collect1672.sh drive_ours1672.py drive_his1672.py -C $D SHA256SUMS |
    timeout 290 $SSH $A "mkdir -p $F/t1672/in && tar -xz -C $F/t1672/in && cd $F/t1672/in && sha256sum -c --quiet SHA256SUMS && chmod +x abjob1672.sh collect1672.sh && cp -f abjob1672.sh $F/bin/abjob1672.sh.new1672 && mv -f $F/bin/abjob1672.sh.new1672 $F/bin/abjob1672.sh && ./collect1672.sh" > $D/prepare.log 2>&1
  r=$?
  say "prepare try $t rc $r: $(tail -n 1 $D/prepare.log | cut -c1-200)"
  [ $r = 0 ] && { ok=1; break; }
  case $r in 255 | 124) sleep 30 ;; *) break ;; esac
done
if [ $ok != 1 ]; then
  say "prepare failed: no device job. Its log:"
  tail -n 30 $D/prepare.log | cut -c1-300
  exit 6
fi
touch $D/TREES-READY

back() { # copy the rows and job logs back; no lock held
  local t
  for t in 1 2 3; do
    nice -n 19 rsync -azR --timeout=120 --max-size=20m -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' \
      --exclude '*.npy' --exclude '*.mp4' --exclude '*.yuv' --exclude '*.pt' --exclude '*.wav' \
      "$A:$F/./out/ss1672*" ":$F/./jobs/t1672-*" $L/ >> $D/back.log 2>&1 && return 0
    sleep 30
  done
  say "copy back failed three times (see back.log)"
  return 1
}

job() { # <n> <tag> <budget> <arms>
  local n=$1 tag=$2 w0 r s o lp waits=0 told=0
  [ -e $D/job-$n.result ] && { say "job $n is on record: not run again"; return "$(sed -n 's/.* rc=\([0-9]*\) .*/\1/p' $D/job-$n.result)"; }
  w0=$(date +%s)
  while :; do
    [ $STOP = 0 ] || return 7
    [ $(($(date +%s) - w0)) -lt 10800 ] || { say "job $n: no lock on $LK in 3 h"; return 75; }
    $TTP occupancy $A --step test > /dev/null 2>&1
    o=$?
    if [ $o != 0 ]; then
      say "job $n: occupancy says $o: waiting 5 min"
      sleep 300
      continue
    fi
    s=$(date +%s)
    $TTP lock --step test $LK -- $H/chain1672.sh _job $tag $3 $4 $n > $D/jobs-$tag.log 2>&1 &
    lp=$!
    told=0
    while [ -d /proc/$lp ]; do
      if [ $STOP = 1 ] && [ $told = 0 ]; then
        told=1
        kill -TERM "$lp" 2> /dev/null
      fi
      sleep 5
    done
    wait $lp
    r=$?
    if [ $r = 75 ] && ! grep -q "start arm " $D/jobs-$tag.log 2> /dev/null; then
      waits=$((waits + 1))
      say "job $n: busy (75, nothing opened; try $waits): $(tail -n 1 $D/jobs-$tag.log | cut -c1-160)"
      sleep 60
      continue
    fi
    break
  done
  if ! grep -q "job $tag starts" $D/jobs-$tag.log 2> /dev/null; then
    # the lock was never taken (a stop or a host reboot during the wait): nothing ran, so no record
    say "job $n: ended rc $r before the lock was taken: not on record"
    return 9
  fi
  echo "tag=$tag arms=$4 rc=$r start=$s end=$(date +%s) last=$(tail -n 1 $D/jobs-$tag.log | cut -c1-200)" > $D/job-$n.result.tmp
  mv -f $D/job-$n.result.tmp $D/job-$n.result
  say "job $n ($tag, $4) rc $r"
  $TTP progress report result --key "d30u08-$tag" "task 1672 job $n ($4) on yyz2-d30u08 ended rc $r" > /dev/null 2>&1
  back
  return $r
}

end() {
  back
  say "$1"
  echo "$1" > $D/DONE
  exit $2
}
job 1 t1672-j1 570 h
r=$?
[ $STOP = 0 ] || { say "stop asked: the chain ends here (a job not on record runs at the next launch)"; exit 7; }
case $r in 0 | 7) ;; *) end "job 1 ended $r: no further job" 6 ;; esac
job 2 t1672-j2 570 oh
r=$?
[ $STOP = 0 ] || { say "stop asked: the chain ends here (a job not on record runs at the next launch)"; exit 7; }
case $r in 0 | 7) ;; *) end "job 2 ended $r: no further job" 6 ;; esac
job 3 t1672-j3 570 ho
r=$?
[ $STOP = 0 ] || { say "stop asked: the chain ends here (a job not on record runs at the next launch)"; exit 7; }
case $r in 0 | 7) end "DONE three jobs" 0 ;; *) end "job 3 ended $r" 6 ;; esac
