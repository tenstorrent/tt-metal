#!/bin/bash
# t1599, box side (f302 = OM-F3-GBH02, a TYO2 serving box): one FastH3 device job. It runs only as the command of a
# broker job that bin/submit1599.sh queued (preemptable, -t at most 600 s), never by hand and never as a direct run:
#   job1599.sh flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/ with more KEY=VALUE lines>]
# Users first: it gives the chips back at once on SIGTERM (the broker's preempt; passed to the driver as its own stop
# file, never as a SIGKILL: the driver closes the chips and this body waits for that) and when the stop file that sulphur's
# guard names in TTP_YIELD_FILE appears; the driver also stops at its own deadline. Each of those is a clean end:
# exit 0, the clips done and the caches stay, and jobs/<tag>/RESULT says DONE, STOPPED (send it again) or FAILED.
# No reset, no chip write, no sudo; only this job's own child pid is ever signalled.
set -uo pipefail
MODE=${1:?flash}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-flashon-f302}; PLAN=${5:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; MORE=${6:-}
T=$(dirname "$(dirname "$(readlink -f "$0")")"); B=$T/build-f1d42f712847; W=$T/tree-ba296b215de6; O=$T/out
START=$(date +%s)
say() { echo "job1599 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: the broker's SIGTERM is seen without delay
[ "$(hostname -s)" = OM-F3-GBH02 ] || { echo "job1599: this is $(hostname -s), not f302"; exit 2; }
[ -s $T/LANE ] && [ "$(cat $T/LANE)" = "$T" ] || { echo "job1599: $T is not the lane folder"; exit 2; }
[ $MODE = flash ] || { echo "flash"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
end() { echo "$1" > $J/RESULT; say "RESULT $1"; exit "$2"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked: not a broker job; nothing opened"; end "FAILED chips masked, not a broker job" 3; fi
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/drive_flash.py in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; end "FAILED missing $f" 3; }
done
grep -q '# READY1205' $T/in/drive_flash.py || { say "the driver copy is not whole"; end "FAILED driver copy" 3; }
# only the driver of the proven stop path (task 1598, STOPPATH ecd815daadbf): its gate reads the stop file before the device open
grep -q '_stop_gate' $T/in/drive_flash.py || { say "the driver is not the one with the gate before the device open; nothing opened"; end "FAILED driver without the stop gate" 3; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; end "FAILED missing tasks/$MORE" 3; }
  while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
# another driver for a task's own arms (task 1713: stock and an arm in the same process, pair by pair): a line
# T1599_DRIVER=drive_flash<digits>.py in the tasks/ file, the file under in/. It must be whole and carry the stop gate.
SRC=$T/in/drive_flash.py
for l in "${EXTRA[@]}"; do case $l in T1599_DRIVER=*)
  v=${l#T1599_DRIVER=}
  case $v in *[!a-z0-9_.]*) say "driver name: $v; nothing opened"; end "FAILED driver name" 3 ;; drive_flash[0-9]*.py) SRC=$T/in/$v ;; *) say "driver name: $v; nothing opened"; end "FAILED driver name" 3 ;; esac ;;
esac; done
{ grep -q '# READY1205' $SRC 2> /dev/null && grep -q '_stop_gate' $SRC; } || { say "the driver ${SRC##*/} is missing, not whole or without the stop gate; nothing opened"; end "FAILED driver ${SRC##*/}" 3; }
[ -s $W/COMMIT ] || { say "no staged tree $W"; end "FAILED no tree" 3; }
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; end "STOPPED another FastH3 job runs" 0; }
YF=${TTP_YIELD_FILE:-}
[ -n "$YF" ] && [ -e "$YF" ] && { say "the stop file $YF is already there; nothing opened"; end "STOPPED yield before start" 0; }
HOLD=(); HL=$(sed -n 's/^hold=//p' $T/ROUTE 2> /dev/null | head -n 1)
[ -n "$HL" ] && [ "$HL" != guard ] && read -r -a HOLD <<< "$HL"
PID=; WHY=; SENT=0; TERMSENT=; DUMPED=
STOPF=$J/stop; rm -f $STOPF
stop() { [ -n "$WHY" ] && return 0; WHY=$1; SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; return 0; }
trap 'stop "signal from the broker or the guard"' TERM HUP INT
holdck() { timeout 20 "${HOLD[@]}" > $J/hold.out 2>&1 & wait $!; }   # wait: a trapped signal ends it at once
# users who came while this job waited in the broker go first: nothing is opened
if [ ${#HOLD[@]} -gt 0 ]; then
  holdck; hr=$?
  [ -z "$WHY" ] || end "STOPPED by $WHY before the start, nothing opened" 0
  [ $hr = 0 ] || { say "users first: the hold check is busy before the start (rc $hr: $(tail -n 1 $J/hold.out | cut -c1-140)); nothing opened"; end "STOPPED users first before the start, send it again in the next idle window" 0; }
fi
# all 32 chips or no job: fewer is told to sulphur and Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; end "FAILED $N of 32 chips" 4; }
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $SRC $DRV || end "FAILED driver copy" 3
cd $O || end "FAILED no out folder" 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), load $(cut -d' ' -f1 /proc/loadavg)"
# Stop path (after job 526 on f202; task 1598's loop, proven on blx04 jobs 464 and 469, STOPPATH ecd815daadbf): a stop
# goes to the driver as a stop file, which it takes without a kernel signal (before the device open its gate skips the
# open); SIGTERM follows after 4 s and a stack dump (SIGUSR1) after 8 s, each only while the driver catches it. This body
# never sends SIGKILL and wraps the driver in no timeout(1): the driver closes the chips itself and this body waits for
# that close. A driver that takes no stop is the broker's to end.
[ -z "$WHY" ] || { rm -f $DRV; end "STOPPED by $WHY before the start, nothing opened" 0; }
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!   # env execs nice, nice execs python: $! is the driver itself
rc=0
# Users first while the job holds the chips: the hold check sulphur named for this box (ROUTE's hold= line; a keyless,
# read-only read of the box's own /health) is read every 2 s. Before the device is open one busy read is enough (the
# driver's gate then skips the open); after it, two busy reads in a row (a user job runs or waits, a stream wants the
# box, or the other F3 box is not serving) and the driver gets its stop file now, long before the broker's limit: it
# closes the chips itself and the job ends 0.
tick=0; busyn=0; lastv=
while kill -0 $PID 2> /dev/null; do
  now=$(date +%s)
  # the job's own time limit, 25 s past the driver's deadline (the driver had started a clip it could not end in time)
  if [ -z "$WHY" ] && [ $now -ge $((DL + 25)) ]; then stop "the time limit of the job itself"; fi
  if [ -n "$WHY" ] && [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -n "$WHY" ] && [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
  # the stop file of sulphur's guard: serving wants the chips, so the driver gets its stop file now
  if [ -z "$WHY" ] && [ -n "$YF" ] && [ -e "$YF" ]; then say "stop file $YF: giving the chips back"; stop "stop file of sulphur's guard"; fi
  if [ -z "$WHY" ] && [ ${#HOLD[@]} -gt 0 ] && [ $((tick % 8)) = 0 ]; then
    holdck; hr=$?
    if [ -z "$WHY" ]; then   # a signal that came during the check has already written the stop file
      v="rc $hr: $(tail -n 1 $J/hold.out | cut -c1-140)"
      [ "$v" = "$lastv" ] || { say "hold check $v"; lastv=$v; }
      if [ $hr = 0 ]; then busyn=0; else busyn=$((busyn + 1)); fi
      if [ $busyn -ge 1 ] && ! grep -aqF 'T1205 body: the device is open' $J/flash.log 2> /dev/null; then
        say "users first: the hold check is busy before the device open, the driver's gate skips the open"; stop "users first, hold check busy before the device open ($v)"
      elif [ $busyn -ge 2 ]; then say "users first: the hold check is busy twice in a row, giving the chips back"; stop "users first, hold check busy ($v)"; fi
    fi
  fi
  tick=$((tick + 1))
  nap 0.25   # a trapped signal ends this wait at once
done
wait $PID; rc=$?
# A stop (the broker's signal, the guard's file, the hold check, the job's own time limit as with job 702) is a clean
# end for the broker (exit 0) once the driver has closed the chips itself; this body waited for that above.
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the chips itself"; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 ' $J/flash.log | tail -n 12 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc${WHY:+, stopped by: $WHY}"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  end "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')" 0
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time"), send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')" 0
fi
if [ -n "$WHY" ]; then
  # a yield is a clean end for the broker (exit 0: no check, no reset); the clips done and the caches stay
  end "STOPPED by $WHY (rc $rc), send it again in the next idle window" 0
fi
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
end "FAILED rc $rc" 6
