#!/bin/bash
# Task 1949, box side on yyz2-c21u08 (a broker box): one device job of the voice time-split timing (drive1949.py, ErosMax
# fast v1t, one pass 8 forwards, 10 s 1344x768, start + last pictures) on tree c43101b15110 + build 91b739f8f40b. It runs only
# as the command of the broker kit's job.sh (templates/broker-box: tt-buddy's broker, -t 600, preemptable, body 570 s at
# most), never by hand and never direct:
#   job1949c.sh <label> run   <processes joined by +> [<plan letters joined by +>]   the timed job (send it with BROKER_BOX_QUIET=1)
#   job1949c.sh <label> warm  <processes joined by +>      one untimed clip a process, so the kernel cache holds its kernels
#   job1949c.sh <label> check <processes joined by +>      no device: prints every file the body needs that is missing (0 none, 3 some)
# Processes (one model load each, as run1949.sh on blx04): plain (arm p1, t2va), voice8 (arm v18, ref2va, encoder time split
# on), voice (arm v1, ref2va, split off). Task 1946's staging is read only (weights, tree, build, models, pictures, voice,
# env block); its kernel cache t1946/cache/jit-91b739f8f40b is shared and written to (same build and tree; the broker runs
# one job at a time). Mine: t1949/ (bin, job, env, out, jobs, home, tmp, cwd).
# The stop path is task 1946's job1946c.sh: a stop goes to the driver as its stop file (SIGTERM after 4 s and SIGUSR1 after
# 8 s only while the driver catches them; never SIGKILL, no timeout(1) around the driver; the driver closes the chips itself).
# Ends 0 when done, 7 when stopped on time or a process did not start for time (the next tag goes on), 75 when nothing was
# opened, 6 on a failure. No reset, no chip write, no sudo; only this job's own child pid is ever signalled.
set -uo pipefail
LABEL=${1:?label}; MODE=${2:?run, warm or check}; PROCS=${3:?processes joined by +}; PLAN=${4:-w+w+a+a+a+a+a+a+b}; FWD=${5:-8}
[ -n "${6:-}" ] && T1956_CELLS=$6   # task 1956: the cells of plan letter c, kind:seed:n joined by commas
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1956; S=$T/t1946; BK=91b739f8f40b; TREE=c43101b15110
B=$T/build-$BK; W=$T/tree-$TREE; IN=$S/in; JOB=${BROKER_JOB_TAG:-run}; JIT=$S/cache/jit-$BK
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
START=$(date +%s)
say() { echo "job1949c $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)?
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 75 ;; esac
case $MODE in run|warm|check) ;; *) echo "mode: run, warm or check"; exit 75 ;; esac
case $FWD in 8) WM=warm; PER=240 ;; 4) WM=warm4; PER=200 ;; *) echo "forwards: 4 or 8"; exit 75 ;; esac
case $PLAN in ''|*[!abcrw+]*) echo "plan: letters w, a, b, r joined by +"; exit 75 ;; esac
for P in ${PROCS//+/ }; do case $P in plain|voice8|voice) ;; *) echo "process: plain, voice8 or voice"; exit 75 ;; esac; done
needs() {
  local f
  for f in $Q/env/c21.env $Q/job/drive1949.py $Q/job/prompt-long.txt $Q/job.env $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib \
    $T/models-t1946/minimax-h3/model_index.json $T/models-t1946/minimax-h3/transformer_ref/config.json $T/models/upscaler/upscaler.safetensors \
    $IN/v1t.safetensors $IN/voiceB-ref.wav $IN/scene-vd/first.jpg $IN/scene-vd/last.jpg $IN/scene-vd/prompt.txt \
    $T/cache/dit/minimax-h3/text_encoder $T/venv/bin/python $LEAF/cache_dict.json $JIT; do echo "$f"; done
}
if [ "$MODE" = check ]; then
  miss=0
  while IFS= read -r f; do [ -e "$f" ] || { echo "missing: $f"; miss=1; }; done < <(needs)
  grep -q '"b": 52' $Q/job/drive1949.py 2> /dev/null || { echo "missing: the driver with the b seed at 52"; miss=1; }
  grep -q '^MINIMAX_H3_AUDIO_T_SHARD' $Q/env/c21.env 2> /dev/null && { echo "missing: an env block without the split key"; miss=1; }
  echo "kernel cache: $(du -sm $JIT 2> /dev/null | cut -f1) MB; chips: $(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]') of 32; free disk: $(df -m --output=avail $T | tail -n 1) MB; warm: $(cd $Q && ls warm-*.ok 2> /dev/null | tr '\n' ' ')"
  [ "$miss" = 0 ] && { echo "check: all files there"; exit 0; } || { echo "check: files missing"; exit 3; }
fi
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "job1949c: this is $(hostname -s), not yyz2-c21u08"; exit 75; }
case $JOB in ''|*[!A-Za-z0-9_.-]*) echo "job tag: letters, digits, _ . and - only"; exit 75 ;; esac
J=$Q/jobs/$JOB
mkdir -p $J $Q/out/$JOB $Q/home $Q/tmp $Q/cwd || exit 75
end() { echo "$1" > $J/RESULT; say "RESULT $1"; exit "$2"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked: not a broker job; nothing opened"; end "FAILED chips masked, not a broker job" 75; fi
while IFS= read -r f; do [ -e "$f" ] || { say "missing: $f; nothing opened"; end "FAILED missing $f" 75; }; done < <(needs)
[ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ] || { say "$Q/cwd holds a tree"; end "FAILED cwd holds a tree" 75; }
grep -q '"b": 52' $Q/job/drive1949.py || { say "the driver is not the staged copy; nothing opened"; end "FAILED driver" 75; }
[ "$(df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9)" -ge 150 ] || { say "/mnt/raid has under 150 G free; nothing opened"; end "FAILED disk under 150 G" 75; }
EXTRA=()
while IFS= read -r l; do case $l in MINIMAX_H3_AUDIO_T_SHARD=*) ;; [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $Q/env/c21.env
exec 9> $Q/job.lock
flock -n 9 || { say "another job of this task holds $Q/job.lock; nothing opened"; end "STOPPED another job of the task runs" 75; }
PID=; WHY=; SENT=0; TERMSENT=; DUMPED=; STOPF=
stop() { [ -n "$WHY" ] && return 0; WHY=$1; SENT=$(ms); [ -n "$STOPF" ] && echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; return 0; }
trap 'stop "signal from the broker or the kit"' TERM HUP INT
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; end "FAILED $N of 32 chips" 75; }
DL=$((${BROKER_JOB_DEADLINE:-$((START + 540))} - 30))
left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { say "only $left s to the deadline; nothing opened"; end "STOPPED too little time" 75; }
cd $Q/cwd || end "FAILED no cwd" 75
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '; }
say "start $JOB: label $LABEL, $MODE $PROCS, plan $PLAN, $FWD forwards, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $BK, load $(cut -d' ' -f1-3 /proc/loadavg), chip clock min max $(clk), kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB, quiet ${QUIET_SH:+on}${QUIET_SH:-off}"
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $1 | head -n 3 | cut -c1-300; }

run_one() {  # run_one <process> <deadline> <plan with commas>: 0 done, 7 stopped on time, 6 failed
  local P=$1 PDL=$2 plan=$3 proc arms shard ROOT DRV rc passed d t0 pleft
  case $P in plain) proc=plain; arms=p1; [ $FWD = 4 ] && arms=p1,p1s; shard=0 ;; voice8) proc=voice; arms=v18; shard=1 ;; *) proc=voice; arms=v1; shard=0 ;; esac
  ROOT=$Q/out/$JOB/$P; mkdir -p $ROOT || return 6
  STOPF=$ROOT/stop; rm -f $STOPF $ROOT/stopped $ROOT/done
  DRV=$Q/job/run_${JOB}_$P.py; cp $Q/job/drive1949.py $DRV || return 6
  t0=$(date +%s); pleft=$((PDL - t0)); TERMSENT=; DUMPED=
  [ -z "$WHY" ] || { rm -f $DRV; return 7; }
  say "process $P: arm $arms, split key $shard, plan $plan, $pleft s to its deadline, load $(cut -d' ' -f1 /proc/loadavg), chip clock min max $(clk)"
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
    ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
    ${QUIET_SH+QUIET_SH=$QUIET_SH} ${QUIET_DIR+QUIET_DIR=$QUIET_DIR} ${QUIET_TAG+QUIET_TAG=$QUIET_TAG} \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models-t1946/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=0 MINIMAX_H3_AUDIO_T_SHARD=$shard \
    T1949_ROOT=$ROOT T1949_ARMS=$arms T1949_PROC=$proc T1949_DEADLINE=$PDL T1949_PLAN=$plan T1949_IN=$IN/scene-vd \
    T1949_VOICE=$IN/voiceB-ref.wav T1949_SEEDS=42,43,44 T1949_PROMPT=$Q/job/prompt-long.txt T1949_RUNG=79872 T1949_FORWARDS=$FWD ${T1956_CELLS+T1956_CELLS=$T1956_CELLS} "${EXTRA[@]}" \
    nice -n 5 $T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((DL - t0 + 45)) \
    "$DRV" -k test_t1949 > $J/$P.log 2>&1 &
  PID=$!   # env execs nice, nice execs python: $! is the driver itself
  while kill -0 $PID 2> /dev/null; do
    # the job's own time limit, 25 s past the job's deadline (the driver had started a clip it could not end in time)
    if [ -z "$WHY" ] && [ $(date +%s) -ge $((DL + 25)) ]; then stop "the time limit of the job itself"; fi
    if [ -n "$WHY" ] && [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
      say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
    elif [ -n "$WHY" ] && [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
      say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
    fi
    nap 0.25
  done
  wait $PID; rc=$?
  if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the chips itself"; fi
  rm -f $DRV; PID=
  passed=$(grep -acE '^=+ 1 passed' $J/$P.log)
  TOOK=$(($(date +%s) - t0))
  say "process $P ended after $TOOK s, rc $rc, rows $(grep -c . $ROOT/rows.jsonl 2> /dev/null), clips $(ls $ROOT/*.mp4 2> /dev/null | wc -l), load $(cut -d' ' -f1 /proc/loadavg), chip clock min max $(clk), kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB"
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then return 0; fi
  if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then say "process $P stopped on time: $(grep -h -a stopped $ROOT/rows.jsonl 2> /dev/null | tail -n 1 | cut -c1-200)"; return 7; fi
  say "process $P FAILED rc $rc; first error lines, then the last 20 lines"; errs $J/$P.log; tail -n 20 $J/$P.log | cut -c1-300
  if [ -n "$WHY" ] && ! grep -aqE 'Traceback|TT_FATAL|TT_THROW' $J/$P.log; then return 7; fi
  return 6
}

PL=(${PROCS//+/ }); n=${#PL[@]}; i=0; open=; NEED=330; TOOK=0
for P in "${PL[@]}"; do
  i=$((i + 1)); rest=$((n - i)); now=$(date +%s); left=$((DL - now))
  if [ $MODE = warm ]; then
    [ -e $Q/$WM-$P.ok ] && { say "warm $P: done by an earlier job"; continue; }
    # a cold first clip compiles about 240 s: a process starts only with the time a cold one needs, or what the last one took + 60 s
    [ $left -ge $NEED ] || { say "warm $P: only $left s left, $NEED s needed; the next job takes it"; open=1; break; }
    run_one $P $DL w; r=$?
    [ $r = 0 ] && { date +%s > $Q/$WM-$P.ok; NEED=$((TOOK + 60)); [ $NEED -lt 150 ] && NEED=150; [ $NEED -gt 330 ] && NEED=330; }
  else
    [ $left -ge 150 ] || { say "$P: only $left s left; the next job takes it"; open=1; break; }
    PDL=$((DL - rest * PER)); [ $((PDL - now)) -ge 150 ] || PDL=$((now + left / (rest + 1)))
    plan=${PLAN//+/,}; [ $P = plain ] && plan=${plan//,b/}
    run_one $P $PDL $plan; r=$?
  fi
  case $r in 0) ;; 7) open=1; break ;; *) end "FAILED process $P rc $r" 6 ;; esac
done
say "end $JOB after $(($(date +%s) - START)) s${WHY:+, stopped by: $WHY}"
[ -z "$open" ] && end "DONE $LABEL $MODE $PROCS" 0
end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time"), send it again" 7
