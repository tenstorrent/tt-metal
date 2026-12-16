#!/bin/bash
# Task 1940 (copy of task 1936 job1936c.sh, own folder t1940, driver drive1940.py), box side on yyz2-c21u08 (bh-glx-803-c21u08, a broker box with no users): one device job of the ErosMax
# fast arms. It runs only as the command of the broker kit's job.sh (templates/broker-box: tt-buddy's broker, -t 600,
# preemptable, body 570 s at most), never by hand and never as a direct run:
#   job1940c.sh <label> <plan> <env file under $Q/env>
# The body is task 1599's (job1599.sh, the om lane): the same driver (drive1940.py), the same env block and the
# same stop path (a stop goes to the driver as its stop file; SIGTERM after 4 s and SIGUSR1 after 8 s only while the
# driver catches them; never SIGKILL, no timeout(1) around the driver; the driver closes the chips itself and this body
# waits for that). Ends 0 when the plan is done, 7 when stopped on time (the next tag goes on), 75 when nothing was
# opened, 6 on a failure. No reset, no chip write, no sudo; only this job's own child pid is ever signalled.
# One kernel root per kernel cache: build f1d42f712847 compiles into this task's own cache/jit-f1d42f712847.
set -uo pipefail
LABEL=${1:?label}; PLAN=${2:?plan}; MORE=${3:?env file}
Q=$(dirname "$(dirname "$(readlink -f "$0")")"); T=/mnt/raid/smarton/fasth3-c21u08
BK=f1d42f712847; B=$T/build-$BK; W=$T/tree-ba296b215de6; IN=$Q/in; JOB=${BROKER_JOB_TAG:-run}
START=$(date +%s)
say() { echo "job1940c $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)?
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "job1940c: this is $(hostname -s), not yyz2-c21u08"; exit 75; }
case $Q in $T/t1940) ;; *) echo "job1940c: $Q is not the task folder"; exit 75 ;; esac
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 75 ;; esac
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 75 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 75 ;; esac
case $MORE in *..*|*/*|*[!A-Za-z0-9_.-]*) echo "env: a file under $Q/env"; exit 75 ;; esac
J=$Q/jobs/$JOB; ROOT=$Q/out/$LABEL; JIT=$Q/cache/jit-$BK
mkdir -p $J $ROOT $Q/home $Q/tmp $JIT $T/cache/dit || exit 75
end() { echo "$1" > $J/RESULT; say "RESULT $1"; exit "$2"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked: not a broker job; nothing opened"; end "FAILED chips masked, not a broker job" 75; fi
for f in $IN/drive1940.py $IN/post1936.py $IN/export1936.py $IN/export1927.py $IN/export1923.py $IN/prompt.txt $IN/home.png \
  $Q/env/$MORE $T/models/minimax-h3/model_index.json $T/models/upscaler/upscaler.safetensors \
  /mnt/raid/smarton/fasth3-t1936/v1t.safetensors $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/venv/bin/python; do
  [ -e $f ] || { say "missing: $f; nothing opened"; end "FAILED missing $f" 75; }
done
SRC=$IN/drive1940.py
{ grep -q '# READY1205' $SRC && grep -q '_stop_gate' $SRC; } || { say "the driver is not whole or without the stop gate; nothing opened"; end "FAILED driver" 75; }
EXTRA=()
while IFS= read -r l; do case $l in T1599_DRIVER=*) ;; [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $Q/env/$MORE
exec 9> $Q/job.lock
flock -n 9 || { say "another job of this task holds $Q/job.lock; nothing opened"; end "STOPPED another job of the task runs" 75; }
PID=; WHY=; SENT=0; TERMSENT=; DUMPED=
STOPF=$J/stop; rm -f $STOPF
stop() { [ -n "$WHY" ] && return 0; WHY=$1; SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; return 0; }
trap 'stop "signal from the broker or the kit"' TERM HUP INT
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; end "FAILED $N of 32 chips" 75; }
DL=$((${BROKER_JOB_DEADLINE:-$((START + 540))} - 30))
left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { say "only $left s to the deadline; nothing opened"; end "STOPPED too little time" 75; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $SRC $DRV || end "FAILED driver copy" 75
cd $Q/out || { rm -f $DRV; end "FAILED no out folder" 75; }
rm -f $ROOT/stopped $ROOT/done
say "start $JOB: label $LABEL, plan $PLAN, env $MORE, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $BK, load $(cut -d' ' -f1 /proc/loadavg), kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB"
[ -z "$WHY" ] || { rm -f $DRV; end "STOPPED by $WHY before the start, nothing opened" 75; }
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
  ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_PLAN=$PLAN T1205_DEADLINE=$DL T1205_JOB=$JOB T1205_STOP_FILE=$STOPF T1936_IN=$IN "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!   # env execs nice, nice execs python: $! is the driver itself
rc=0
while kill -0 $PID 2> /dev/null; do
  now=$(date +%s)
  # the job's own time limit, 25 s past the driver's deadline (the driver had started a clip it could not end in time)
  if [ -z "$WHY" ] && [ $now -ge $((DL + 25)) ]; then stop "the time limit of the job itself"; fi
  if [ -n "$WHY" ] && [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -n "$WHY" ] && [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
  nap 0.25
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the chips itself"; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 |T1936 ROW|T1940 ' $J/flash.log | tail -n 14 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc${WHY:+, stopped by: $WHY}, kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB, records: $(cd $ROOT && ls built warm-done done-*.json 2> /dev/null | tr '\n' ' ')"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then end "DONE $LABEL $PLAN" 0; fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time"), send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')" 7
fi
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
if [ -n "$WHY" ] && ! grep -aqE 'Traceback|TT_FATAL|TT_THROW' $J/flash.log; then end "STOPPED by $WHY (rc $rc), send it again" 7; fi
end "FAILED rc $rc" 6
