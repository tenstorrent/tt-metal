#!/bin/bash
# Task 1951 on yyz2-c21u08 (order 6516: this box first): the plain ErosMax fast first + last clip on serving's ladder,
# block-table floor off against on, both processes in this one job. The command of a broker job sent with
# templates/broker-box/send.sh (never a direct run, no lock of ours on the chips).
#   job1951c.sh <label> check   no chips: are the files there
#   job1951c.sh <label> warm    both processes, untimed clips only (fills the kernel cache)
#   job1951c.sh <label> run     both processes, seeds 42-44 timed after an untimed clip per block
# Process `off` (as served): blocks long (rung 79872), short (77824), fine (78080). Process `on` (floor named for
# rungs 77824 and 79872): long, and short when `off` got through it. `off` ends early enough to leave `on` its load and
# its blocks; a block that does not fit is cut by the driver, never the long pair.
# Task 1946's staging (tree, build, weights, inputs, env block) is only read. This task writes under $T/t1951 only.
# Stop path as task 1946's body: a stop file, SIGTERM only once the driver catches it, never SIGKILL.
set -uo pipefail
LABEL=${1:?label}; MODE=${2:?run, warm or check}
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1951; S=$T/t1946; BK=91b739f8f40b; TREE=c43101b15110
B=$T/build-$BK; W=$T/tree-$TREE; IN=$S/in; JOB=${BROKER_JOB_TAG:-run}; JIT=$Q/cache/jit-$BK; ENVF=$S/env/c21.env
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
START=$(date +%s)
say() { echo "job1951c $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)?
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 75 ;; esac
case $MODE in run|warm|check) ;; *) echo "mode: run, warm or check"; exit 75 ;; esac
needs() {
  local f
  for f in $ENVF $Q/job/drive1951.py $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib \
    $T/models-t1946/minimax-h3/model_index.json $T/models-t1946/minimax-h3/transformer/config.json \
    $T/models/upscaler/upscaler.safetensors $IN/v1t.safetensors $IN/home.png $IN/prompt.txt \
    $T/cache/dit/minimax-h3/text_encoder $T/venv/bin/python $Q/job.env $LEAF/cache_dict.json; do echo "$f"; done
}
if [ "$MODE" = check ]; then
  miss=0
  while IFS= read -r f; do [ -e "$f" ] || { echo "missing: $f"; miss=1; }; done < <(needs)
  echo "kernel cache: $(du -sm $JIT 2> /dev/null | cut -f1) MB; chips: $(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]') of 32; free disk: $(df -m --output=avail $T | tail -n 1) MB"
  [ "$miss" = 0 ] && { echo "check: all files there"; exit 0; } || { echo "check: files missing"; exit 3; }
fi
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "job1951c: this is $(hostname -s), not yyz2-c21u08"; exit 75; }
case $JOB in ''|*[!A-Za-z0-9_.-]*) echo "job tag: letters, digits, _ . and - only"; exit 75 ;; esac
J=$Q/jobs/$JOB; OUT=$Q/out/$LABEL
mkdir -p $J $OUT/off $OUT/on $Q/home $Q/tmp $Q/cwd $JIT || exit 75
end() { echo "$1" > $J/RESULT; say "RESULT $1"; exit "$2"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked: not a broker job; nothing opened"; end "FAILED chips masked, not a broker job" 75; fi
while IFS= read -r f; do [ -e "$f" ] || { say "missing: $f; nothing opened"; end "FAILED missing $f" 75; }; done < <(needs)
[ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ] || { say "$Q/cwd holds a tree"; end "FAILED cwd holds a tree" 75; }
grep -q 'T1951_FLOOR' $Q/job/drive1951.py || { say "the driver is not task 1951's copy; nothing opened"; end "FAILED driver" 75; }
[ "$(df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9)" -ge 150 ] || { say "/mnt/raid has under 150 G free; nothing opened"; end "FAILED disk under 150 G" 75; }
EXTRA=()
while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $ENVF
exec 9> $Q/job.lock
flock -n 9 || { say "another job of this task holds $Q/job.lock; nothing opened"; end "STOPPED another job of the task runs" 75; }
PID=; WHY=; SENT=0; TERMSENT=; DUMPED=; STOPF=$OUT/off/stop
rm -f $OUT/off/stop $OUT/on/stop
stop() { [ -n "$WHY" ] && return 0; WHY=$1; SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; return 0; }
trap 'stop "signal from the broker or the kit"' TERM HUP INT
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; end "FAILED $N of 32 chips" 75; }
DL=$((${BROKER_JOB_DEADLINE:-$((START + 540))} - 30))
left=$((DL - $(date +%s)))
[ $left -ge 300 ] || { say "only $left s to the deadline; nothing opened"; end "STOPPED too little time" 75; }
FIRST=60; [ "$(du -sm $JIT 2> /dev/null | cut -f1)" -lt 300 ] && FIRST=270
if [ $MODE = run ]; then SEEDS=42,43,44; KEEP_ON=190; else SEEDS=; KEEP_ON=130; fi
AICLK=$(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')
say "start $JOB: label $LABEL, $MODE, $left s to the deadline, first-clip guard $FIRST s, tree $(cut -c1-12 $W/COMMIT), build $BK, load $(cut -d' ' -f1-3 /proc/loadavg), AICLK min max $AICLK, kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB"
cd $Q/cwd || end "FAILED no cwd" 75
RC_ALL=0
proc() {  # proc <off|on> <floor 0|1> <blocks> <deadline>: one driver process; its rc in RC
  local name=$1 floor=$2 blocks=$3 dl=$4 now d passed
  ROOT=$OUT/$name; STOPF=$ROOT/stop; DRV=$Q/job/run_${JOB}_$name.py; LOG=$J/$name.log
  rm -f $ROOT/stopped $ROOT/done $ROOT/failed $ROOT/block-*.done
  [ -z "$WHY" ] || { say "$name: not started ($WHY)"; RC=7; return 0; }
  left=$((dl - $(date +%s)))
  cp $Q/job/drive1951.py $DRV || end "FAILED driver copy" 75
  say "$name: floor $floor, blocks $blocks, $left s to its deadline, load $(cut -d' ' -f1 /proc/loadavg)"
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
    ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
    ${QUIET_SH+QUIET_SH=$QUIET_SH} ${QUIET_DIR+QUIET_DIR=$QUIET_DIR} ${QUIET_TAG+QUIET_TAG=$QUIET_TAG} \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models-t1946/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=0 \
    T1951_ROOT=$ROOT T1951_FLOOR=$floor T1951_BLOCKS=$blocks T1951_DEADLINE=$dl T1951_IN=$IN T1951_SEEDS=$SEEDS T1951_FIRST_S=$FIRST \
    "${EXTRA[@]}" \
    nice -n 5 $T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 20)) \
    "$DRV" -k test_t1951 > $LOG 2>&1 &
  PID=$!   # env execs nice, nice execs python: $! is the driver itself
  while kill -0 $PID 2> /dev/null; do
    now=$(date +%s)
    # the process's own time limit, 25 s past the driver's deadline (the driver had started a clip it could not end in time)
    if [ -z "$WHY" ] && [ $now -ge $((dl + 25)) ] && [ ! -e $STOPF ]; then echo "the time limit of process $name" > $STOPF; say "$name: stop file, its time limit"; fi
    if [ -z "$WHY" ] && [ $now -ge $((DL + 25)) ]; then stop "the time limit of the job itself"; fi
    if [ -n "$WHY" ] && [ ! -e $STOPF ]; then echo "$WHY" > $STOPF; fi
    if [ -n "$WHY" ] && [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
      say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
    elif [ -n "$WHY" ] && [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
      say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
    fi
    nap 0.25
  done
  wait $PID; RC=$?; PID=
  if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "$name: the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $RC: it closed the chips itself"; fi
  rm -f $DRV
  cat $LOG >> $ROOT/run.log
  passed=$(grep -acE '^=+ 1 passed' $LOG)
  grep -aE 'packed sequence' $LOG | sed 's/.*packed sequence/packed sequence/' | sort | uniq -c | cut -c1-200
  say "$name: ended after $(($(date +%s) - START)) s of the job, rc $RC, passed $passed, blocks done: $(cd $ROOT && ls block-*.done 2> /dev/null | tr '\n' ' '), clip rows $(grep -c '"kind": "clip"' $ROOT/rows.jsonl 2> /dev/null), cut rows $(grep -c '"kind": "cut"' $ROOT/rows.jsonl 2> /dev/null), kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB"
  if [ $RC != 0 ] || [ "$passed" -lt 1 ]; then
    say "$name FAILED rc $RC; first error lines, then the last 20 lines"
    grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $LOG | head -n 3 | cut -c1-300; tail -n 20 $LOG | cut -c1-300
    RC_ALL=6
  fi
  return 0
}
proc off 0 long,short,fine $((DL - KEEP_ON))
ONB=long; [ -e $OUT/off/block-short.done ] && ONB=long,short
if [ $RC_ALL = 0 ] && [ -e $OUT/off/block-long.done ] && [ -z "$WHY" ]; then
  proc on 1 $ONB $DL
else
  say "on: not started (off: rc_all $RC_ALL, long block $([ -e $OUT/off/block-long.done ] && echo done || echo not done)${WHY:+, $WHY})"
fi
say "end $JOB after $(($(date +%s) - START)) s, load $(cut -d' ' -f1-3 /proc/loadavg)${WHY:+, stopped by: $WHY}"
[ $RC_ALL = 0 ] || { [ -n "$WHY" ] && ! grep -aqE 'Traceback|TT_FATAL|TT_THROW' $J/off.log $J/on.log 2> /dev/null && end "STOPPED by $WHY, send it again" 7; end "FAILED" 6; }
if [ -e $OUT/on/block-long.done ] && [ -z "$WHY" ]; then end "DONE $LABEL $MODE: off $(cd $OUT/off && ls block-*.done | tr '\n' ' ') on $(cd $OUT/on && ls block-*.done | tr '\n' ' ')" 0; fi
end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time") before the long pair was whole, send it again" 7
