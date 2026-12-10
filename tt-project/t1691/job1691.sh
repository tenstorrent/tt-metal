#!/bin/bash
# job1691.sh [tag]: FastH3 task 1691, box side (yyz2-d30u08). After t1663/job1663.sh, with the soak gate of
# t1667/job1667.sh. ONE device job; the caller holds the lane lock:
#   ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes yyz2-d30u08 'bash /mnt/raid/smarton/fasth3-d30u08/in/t1691/job1691.sh <tag>'
# Forward 1 of arm lxr-fl, each arm in its own pytest process of drive1691.py (device opened and closed per arm):
#   arm-S   as served (task 1663's switches)                          -> $ROOT/arm-S (x00.pt v00.pt arm.json twin.json blocks/)
#   arm-F   T1691_PATCH=out,ff: to_out, ff2, modulation at HiFi4      -> $ROOT/arm-F
#   arm-P   T1691_PATCH=sdpa,out,ff: arm-F + fp32 accumulation in the attention product, the tree's chunks -> $ROOT/arm-P
#   arm-Pc  arm-P at chunks 128,256: only when arm-P failed and its refusal.json says "retry_chunks": true -> $ROOT/arm-Pc
# No compare here (no CPU step on this host): the chain takes the dumps to yyz2-c31u02. The last line is
#   RESULT1691 S=<ok|fail|stopped|skipped> F=<..> P=<..> Pc=<..|none> twinS=<equal|differs|none> [(note)]
# kept with the exit code in $ROOT/RESULT1691. An arm whose arm.json and v00.pt are there is kept, not run again.
# Time from the gate's end: 600 s at most. Arm ends: S 150 s, F 300 s, P 440 s, Pc 560 s; an arm with under 100 s
# left is skipped.
# Exit: 0 arm-S has its v00, 7 stopped, 6 failed, 75 busy, 76 the soak did not hand the box over in 300 s, 3 a file
# is missing, 2 wrong host or call. 75, 76, 3 and 2 open nothing and add no line to $ROOT/DEVICE-JOBS.
# Stop: a signal to this body or a file $J/stop-job goes to the driver as its stop file, SIGTERM follows 4 s later,
# a stack dump (SIGUSR1) at 8 s, never SIGKILL: the body waits for the driver's own device close. Only the driver
# this body started is signalled, by pid. Task 1663's folders are only read.
set -uo pipefail
JOB=${1:-$(date +%m%d-%H%M%S)}
case $JOB in *[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
T=/mnt/raid/smarton/fasth3-d30u08; W=$T/tree-c1c2bd5c8ad3; O=$T/out; ROOT=$O/t1691; IN=$T/in/t1691
EX=$T/in/t1663; TWIN=$O/t1663/lxr-fl   # task 1663's inputs and its run: read only
AD=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
J=$T/jobs/t1691-$JOB; LOG=/dev/null
S_END=150; F_END=300; P_END=440; PC_END=560; A_MIN=100; BODY=598   # seconds from the gate's end
trap ':' PIPE   # with the caller's ssh gone this body still waits for the driver and cleans up
say() { local m; m="job1691 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; echo "$m" >> $LOG; echo "$m"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now? An uncaught one would end it without a close.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1691: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
holders() {  # read only, as job1663.sh: a process with a chip open (by open file), or a chip tool by its name
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}
for f in $T/DONE-stage1663 $IN/drive1691.py $EX/first.jpg $EX/last.jpg $EX/prompt.txt \
  $T/models/minimax-h3/model_index.json $AD $T/venv/bin/python $W/pytest.ini; do
  [ -e $f ] || { say "missing: ${f#$T/}; nothing opened"; exit 3; }
done
[ -s $W/COMMIT ] && [ -s $W/BUILD ] || { say "no staged tree $W (COMMIT and BUILD); nothing opened"; exit 3; }
[ -d $T/models/minimax-h3/transformer_ref ] || { say "missing: models/minimax-h3/transformer_ref; nothing opened"; exit 3; }
for f in drive1691.py; do
  [ "$(tail -n 1 $IN/$f)" = '# END1691' ] || { say "the copy of $f is not whole; nothing opened"; exit 3; }
done
K=$(head -c 40 $W/BUILD | tr -d '\n'); case $K in ''|*[!0-9a-f]*) say "bad BUILD file in $W"; exit 3 ;; esac
B=$T/build-$K
[ -e $T/DONE-build-$K ] && [ -d $B ] || { say "missing: DONE-build-$K or build-$K (the build of $W); nothing opened"; exit 3; }
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
LOG=$J/job.log
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
STOPF=$J/stop; rm -f $STOPF $J/stop-job; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT
kept() { [ -s $ROOT/$1/arm.json ] && [ -s $ROOT/$1/v00.pt ]; }
NEED=; kept arm-S || NEED=1; kept arm-F || NEED=1; kept arm-P || kept arm-Pc || NEED=1
START=$(date +%s)
if [ -n "$NEED" ]; then
  NJ=$(grep -c . $ROOT/DEVICE-JOBS 2> /dev/null); NJ=${NJ:-0}
  [ "$NJ" -lt 2 ] || { say "DEVICE-JOBS has $NJ lines: the task's two device jobs are used; nothing opened"; exit 3; }
  # Soak gate (job1667.sh's): another team's tray-test soak may run on this box. A live one must have handed the box
  # over before the device opens here: its YIELDED file for this task, or one kept for 150 s of this hold. Waited
  # for under the lock, 300 s at most, with nothing opened; then 76. Their files are only read.
  soak() {  # the log folder of each live soak run
    local d p
    for d in ${T%/*}/traytest-land-*/relwork/log; do
      [ -s $d/reliability.pid ] || continue
      p=$(head -n 1 $d/reliability.pid | cut -d' ' -f1 | tr -dc 0-9); [ -n "$p" ] && [ -d /proc/$p ] || continue
      case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in *reliability.sh*) echo $d ;; esac
    done
  }
  G0=$(date +%s); SEEN=0; SOAKD=
  while :; do
    SOAKD=$(soak | head -n 1); [ -n "$SOAKD" ] || break
    now=$(date +%s)
    if [ -e $SOAKD/YIELDED ]; then
      [ $SEEN != 0 ] || SEEN=$now
      case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *1691*) break ;; esac
      [ $((now - SEEN)) -lt 150 ] || break
    else SEEN=0; fi
    [ ! -e $J/stop-job ] || TERMED=1
    [ -z "$TERMED" ] || { say "STOPPED on time, send it again: a stop while waiting for the soak; nothing opened"; exit 7; }
    if [ $((now - G0)) -ge 300 ]; then
      say "SOAK not handed over after $((now - G0)) s: $SOAKD has no YIELDED for this hold ($(tail -n 1 $SOAKD/reliability.log 2> /dev/null | cut -d'|' -f4,5 | cut -c1-140)); nothing opened"
      exit 76
    fi
    sleep 5
  done
  [ -z "$SOAKD" ] || say "soak gate: $SOAKD handed the box over ($(tr '\n' ' ' < $SOAKD/YIELDED 2> /dev/null | cut -c1-120)) after $(($(date +%s) - G0)) s of this hold"
  START=$(date +%s)   # the body's time runs from the gate's end
  H=$(holders)
  if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
  [ -z "$TERMED" ] || { say "STOPPED on time, send it again: a stop before the driver started; nothing opened"; exit 7; }
fi
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive1691.py
cp $IN/drive1691.py $DRV || exit 3
cd $O || exit 3
OPENED=; RES=; RC=0; WHY=
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $1 | head -n 3 | cut -c1-300; }

run_arm() {  # run_arm <arm> <end, s from the gate's end> [NAME=value ...]: one pytest process, one device open and close
  local arm=$1 end=$((START + $2)) log=$J/run-$1.log dl left now d i=0 sent=0 termsent= dumped=
  shift 2
  dl=$((end - 30)); left=$((dl - $(date +%s))); WHY=
  rm -f $STOPF
  if [ -z "$OPENED" ]; then echo "$(date -u +%FT%TZ) job=$JOB pid=$$ gate_end=$START first_arm=$arm" >> $ROOT/DEVICE-JOBS; OPENED=1; fi
  say "start $arm: $left s to the driver's deadline, tree $(cut -c1-12 $W/COMMIT), build $K, load $(cut -d' ' -f1 /proc/loadavg)${1:+, extra: $*}"
  # env execs nice, nice execs python: $! is the driver itself. The switches are job1663.sh's; "$@" adds the arm's own.
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    T1691_ROOT=$ROOT T1691_ARM=$arm T1691_SHA=$(cat $W/COMMIT) T1691_DEADLINE=$dl T1691_STOP_FILE=$STOPF \
    T1691_EX=$EX T1691_TWIN=$TWIN T1691_ADAPTERS=$T/models/lightx2v-h3-turbo/ T1691_SWAP=0 T1691_BROKER_JOB=$JOB \
    "$@" \
    nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
    "$DRV" -k test_t1691 > $log 2>&1 &
  PID=$!
  # Stop path, as job1663.sh: stop file first, SIGTERM 4 s later, a stack dump at 8 s, never SIGKILL.
  while kill -0 $PID 2> /dev/null; do
    nap 0.25; i=$((i + 1)); now=$(date +%s)
    [ ! -e $J/stop-job ] || TERMED=1
    if [ -z "$WHY" ]; then
      if [ -n "$TERMED" ]; then WHY="TERMED a stop of this job body"
      elif [ $now -ge $((end - 5)) ]; then WHY="STOPPED the arm's time, $((end - START)) s from the gate's end"
      fi
      if [ -n "$WHY" ]; then sent=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
      [ $((i % 240)) != 0 ] || say "running $arm, $((now - START)) s from the gate's end"
    elif [ -z "$termsent" ] && [ $(($(ms) - sent)) -ge 4000 ] && caught $PID 0x4000; then
      say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; termsent=1
    elif [ -z "$dumped" ] && [ $(($(ms) - sent)) -ge 8000 ] && caught $PID 0x200; then
      say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; dumped=1
    fi
  done
  wait $PID; RC=$?
  if [ -n "$WHY" ]; then d=$(($(ms) - sent)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $RC: it closed the device itself"; fi
  cat $log >> $ROOT/run.log
  grep -a 'T1691 ' $log | tail -n 8 | cut -c1-240
  if [ $ROOT/$arm/v00.pt -nt $J/pid ]; then RES=ok   # this job's v00
  elif [ -n "$WHY" ] || grep -aqF 'T1691 stopped before the device open' $log; then RES=stopped
  else RES=fail; fi
  say "end $arm: $RES, pytest rc $RC, $(grep -acE '^=+ 1 passed' $log) passed, $(($(date +%s) - START)) s from the gate's end, load $(cut -d' ' -f1 /proc/loadavg)"
  if [ $RES = fail ]; then say "first error lines of $arm, then its last 20 lines"; errs $log; tail -n 20 $log | cut -c1-300; fi
}

NOTE=
next_arm() {  # next_arm <var> <arm> <end> [NAME=value ...]: kept, stopped, skipped (time, chips held) or run
  local var=$1 arm=$2 end=$3 left H=
  shift 3
  if kept $arm; then RES=ok; NOTE="${NOTE:+$NOTE; }$arm kept from an earlier job"
  elif [ -n "$TERMED" ]; then RES=stopped
  else
    left=$((START + end - $(date +%s)))
    [ -z "$OPENED" ] || H=$(holders)
    if [ $left -lt $A_MIN ]; then RES=skipped; NOTE="${NOTE:+$NOTE; }$arm skipped: $left s left, $A_MIN needed"
    elif [ -n "$H" ]; then RES=skipped; NOTE="${NOTE:+$NOTE; }$arm skipped: the chips are held"; echo "$H" | head -n 4
    else run_arm $arm $end "$@"; fi
  fi
  printf -v "$var" %s "$RES"
}
next_arm S arm-S $S_END; RCS=$RC
next_arm F arm-F $F_END T1691_PATCH=out,ff
next_arm P arm-P $P_END T1691_PATCH=sdpa,out,ff
PC=none
if kept arm-Pc; then PC=ok
elif [ "$P" = fail ] && grep -q '"retry_chunks": true' $ROOT/arm-P/refusal.json 2> /dev/null; then
  say "arm-P was refused ($(grep -o '"error": "[^"]\{0,200\}' $ROOT/arm-P/refusal.json | head -n 1)): one try at chunks 128,256 in a new process"
  next_arm PC arm-Pc $PC_END T1691_PATCH=sdpa,out,ff T1691_CHUNKS=128,256
fi
rm -f $DRV

TW=none
if [ -s $ROOT/arm-S/twin.json ]; then
  case "$(tr -d ' \n' < $ROOT/arm-S/twin.json | grep -o '"v00_equal":[a-z]*' | head -n 1)" in *:true) TW=equal ;; *:false) TW=differs ;; esac
fi
for a in arm-S arm-F arm-P arm-Pc; do   # what each op was given, from the driver's own log line
  [ -s $J/run-$a.log ] && grep -a 'T1691 patches\|T1691 refused' $J/run-$a.log | tail -n 2 | cut -c1-600
done

case $S in ok) rc=0 ;; stopped) rc=7 ;; *) rc=6 ;; esac
LINE="RESULT1691 S=$S F=$F P=$P Pc=$PC twinS=$TW${NOTE:+ ($NOTE)}"
printf '%s\nrc=%s job=%s cmp=%s opened=%s pytest_rc_S=%s end=%s\n' "$LINE" $rc $JOB none "${OPENED:-0}" "${RCS:-none}" "$(date -u +%FT%TZ)" > $ROOT/.RESULT1691.tmp \
  && mv $ROOT/.RESULT1691.tmp $ROOT/RESULT1691
echo "$LINE" >> $LOG
echo "$LINE"
exit $rc
# END1691
