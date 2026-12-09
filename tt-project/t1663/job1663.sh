#!/bin/bash
# t1663, box side (yyz2-d30u08): one FastH3 device job as a direct run (after t1588/job1588.sh). It renders arm
# lxr-fl (base MiniMax H3, ref2va, LightX2V adapter, 4 forwards, seed 44, 243 frames, 1344x768) with drive1663.py,
# which saves the tensors of each forward. There is no broker on this box: the caller holds the shared lock, on blx04:
#   ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/bin/job1663.sh \
#     run <tag> <budget s, 150..570>
#   ... job1663.sh holders     (read only: who has a chip open)
#   ... job1663.sh stop <tag>  (stops that running job: SIGTERM to its job body only, which stops its driver)
# Exit: 0 done ($ROOT/job-j2/done is there), 7 stopped on time (send it again: a job that converted the transformer
# leaf renders nothing, the leaf's tensors and the caches stay), 75 busy, 2 wrong host or call, 3 a file is missing,
# 6 failed. No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline.
# Stop path (t1649; proven by task 1639 with job1598.sh): a stop (a signal to this body, `stop <tag>`, the budget)
# goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL: this
# body waits for the driver's own device close. Only this job's own driver, and by `stop` its own job body, is ever
# signalled, by pid.
set -uo pipefail
MODE=${1:?run, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}
# 4th argument: the driver's job (its JOBS key). j2 = arm lxr-fl; j2s = the stage check (lxr-fl-b, -refenc, -ref4)
JK=${4:-j2}; case $JK in j2) ARM1=lxr-fl ;; j2s) ARM1=lxr-fl-b ;; *) echo "driver job: j2 or j2s"; exit 2 ;; esac
T=/mnt/raid/smarton/fasth3-d30u08; W=$T/tree-c1c2bd5c8ad3; O=$T/out; ROOT=$O/t1663
AD=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
START=$(date +%s)
say() { echo "job1663 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1663: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
holders() {  # read only: a process with a chip open (same account: by open file), or a chip tool by its name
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
if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), DONE $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  exit 0
fi
if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(cat $T/jobs/1663-$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} run $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = run ] || { echo "run, stop or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
for f in $T/DONE-stage1663 $T/in/t1663/drive1663.py $T/in/t1663/first.jpg $T/in/t1663/last.jpg $T/in/t1663/prompt.txt \
  $T/models/minimax-h3/model_index.json $AD; do
  [ -e $f ] || { say "missing: ${f#$T/}; nothing opened"; exit 3; }
done
[ -s $W/COMMIT ] && [ -s $W/BUILD ] || { say "no staged tree $W (COMMIT and BUILD); nothing opened"; exit 3; }
[ -d $T/models/minimax-h3/transformer_ref ] || { say "missing: models/minimax-h3/transformer_ref; nothing opened"; exit 3; }
[ $JK != j2s ] || [ -s $T/in/t1663/ref-embeds.pt ] || { say "missing or empty: $T/in/t1663/ref-embeds.pt"; exit 3; }
grep -q '# READY1663' $T/in/t1663/drive1663.py || { say "the driver copy is not whole"; exit 3; }
# the staged tree names its build in its BUILD file
K=$(head -c 40 $W/BUILD | tr -d '\n'); case $K in ''|*[!0-9a-f]*) say "bad BUILD file in $W"; exit 3 ;; esac
B=$T/build-$K
[ -e $T/DONE-build-$K ] && [ -d $B ] || { say "missing: DONE-build-$K or build-$K (the build of $W); nothing opened"; exit 3; }
J=$T/jobs/1663-$JOB
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive1663.py
cp $T/in/t1663/drive1663.py $DRV || exit 3
cd $O || exit 3
# the driver removes and writes job-$JK/done and job-$JK/stopped itself; only a done file without the arm's record is
# stale here (a job stopped before the device open never reaches the driver's own removal)
[ -e $ROOT/$ARM1/arm.json ] || rm -f $ROOT/job-$JK/done
left=$((DL - $(date +%s)))
say "start $JOB: driver job $JK, first arm $ARM1, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $K, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
# TT_METAL_KERNEL_PATH: the build copy has no models/, the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1663_ROOT=$ROOT T1663_JOB=$JK T1663_SHA=$(cat $W/COMMIT) T1663_DEADLINE=$DL T1663_STOP_FILE=$STOPF \
  T1663_EX=$T/in/t1663 T1663_ADAPTERS=$T/models/lightx2v-h3-turbo/ T1663_SWAP=0 T1663_BUILD=1 T1663_BROKER_JOB=$JOB \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1663 > $J/run.log 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
cat $J/run.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/run.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1663 stopped before the device open' $J/run.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/run.log); fi
grep -a 'T1663 ' $J/run.log | tail -n 12 | cut -c1-240
tail -n 40 $ROOT/job-$JK/setup.jsonl 2> /dev/null | grep -a "\"broker_job\": \"$JOB\"" | grep -aE 'leaf built|build stopped|cache miss' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/run.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg)"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/job-$JK/done ]; then
  say "DONE $JK: $(ls $ROOT/$ARM1 2> /dev/null | grep -c '\.pt$') .pt files in $ROOT/$ARM1, $(head -c 200 $ROOT/job-$JK/done | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/job-$JK/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/run.log | cut -c1-300
exit 6
