#!/bin/bash
# t1598, box side (f202): the body of one FastH3 device job. It runs ONLY as a job of the box's broker, sent by
# gate1598.sh submit (from blx04: tt-project/t1598/submit1598.sh), preemptable, 600 s at most:
#   job1598.sh flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/ with more KEY=VALUE lines>]
# Users first: before it opens a chip and every 5 s after, it reads sulphur's idle signal ($IDLE of lane.env); the
# moment that says busy (a stream hold, a user job running or waiting, or no answer) it stops its driver, which closes
# the device, and ends. It also ends by itself at its budget, and on the broker's SIGTERM.
# No reset, no chip write, no sudo; only this job's own pid is ever signalled. The outcome is the line in jobs/<tag>/RESULT:
#   DONE | STOPPED (on time, send it again) | YIELDED (users) | TERMED (broker) | NOTSTARTED | FAILED | KILLED
# Exit 0 only when the driver ended cleanly (device closed by its own code); else 6 (failed) or 9 (killed), so the
# broker runs its own check before the serving worker gets the box back.
set -uo pipefail
MODE=${1:?flash}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-flashon-f202}; PLAN=${5:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; MORE=${6:-}
T=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P) || exit 2
[ -s $T/lane.env ] || { echo "job1598: $T is not the lane folder (no lane.env)"; exit 2; }
. $T/lane.env
B=$T/build-$BUILD; W=$T/tree-${SHA:0:12}; O=$T/out
START=$(date +%s)
say() { echo "job1598 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: the broker's SIGTERM is seen without delay
[ "$(hostname -s)" = "$HOST_S" ] || { echo "job1598: this is $(hostname -s), not f202"; exit 2; }
[ $MODE = flash ] || { echo "flash"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
res() { echo "$*" > $J/RESULT.new && mv $J/RESULT.new $J/RESULT; say "RESULT $*"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then res "NOTSTARTED the chips are masked: not a broker job"; exit 0; fi
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/drive_flash.py in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { res "NOTSTARTED missing: $f"; exit 0; }
done
grep -q '# READY1205' $T/in/drive_flash.py || { res "NOTSTARTED the driver copy is not whole"; exit 0; }
[ -x "$IDLE" ] || { res "NOTSTARTED no idle signal at $IDLE"; exit 0; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { res "NOTSTARTED missing: tasks/$MORE"; exit 0; }
  while IFS= read -r l; do case $l in TT_VISIBLE_DEVICES=*) ;; [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
# another staged tree of the same build (stage1598.sh tree <commit>): a line T1598_TREE=tree-<12 hex> in the tasks/ file
for l in "${EXTRA[@]}"; do case $l in T1598_TREE=tree-*) h=${l#T1598_TREE=tree-}; case $h in ''|*[!0-9a-f]*) ;; *) W=$T/tree-$h ;; esac ;; esac; done
[ -s $W/COMMIT ] || { res "NOTSTARTED no staged tree $W"; exit 0; }
exec 9> $T/job.lock
flock -n 9 || { res "NOTSTARTED another FastH3 job holds $T/job.lock"; exit 0; }
idle() { timeout 20 "$IDLE" > $J/idle.last 2>&1 & wait $!; }   # wait: a trapped SIGTERM is not held up by a slow check
# users who came while this job waited in the broker go first: nothing is opened
idle || { res "YIELDED before the start, users first: $(head -c 160 $J/idle.last | tr '\n' ' ')"; exit 0; }
# all 32 chips or no job: fewer is told to sulphur by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { res "NOTSTARTED $N of 32 chips in /dev/tenstorrent"; exit 0; }
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $T/in/drive_flash.py $DRV || { res "NOTSTARTED the driver could not be placed"; exit 0; }
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT
# env execs nice, nice execs python: $! is the driver itself. The broker's own TT_VISIBLE_DEVICES, if it sets one, is kept.
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# Stop path (after job 526): the stop goes to the driver as a stop file, which it takes without a kernel signal;
# SIGTERM follows after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes
# the device itself and this body waits for that close. A driver that takes no stop is the broker's to end.
WHY=; SENT=0; KILLED=; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED the broker's SIGTERM"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    elif [ -n "${TTP_YIELD_FILE:-}" ] && [ -e "$TTP_YIELD_FILE" ]; then WHY="YIELDED the stop file of the serving project's yield guard"
    elif [ $((i % 20)) = 0 ] && ! idle; then
      WHY="YIELDED users first: $(head -c 160 $J/idle.last | tr '\n' ' ')"; [ -z "$TERMED" ] || WHY="TERMED the broker's SIGTERM"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s, idle signal clear"   # also keeps the broker's hung watch quiet
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
grep -aE 'T1205 load|T1205 stop|T1205 clip|T1205 warm|T1588 ' $J/flash.log | tail -n 12 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg)"
if [ -n "$KILLED" ]; then res "KILLED ${WHY:-}"; exit 9; fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  if [ -e $ROOT/done ]; then res "DONE $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"
  elif [ -n "$WHY" ]; then res "$WHY"
  else res "STOPPED on time, send it again: $(head -c 200 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; fi
  exit 0
fi
res "FAILED rc $rc ${WHY:+(after: $WHY)}"; say "first error lines, then the last 20 lines"
grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; tail -n 20 $J/flash.log | cut -c1-300
exit 6
