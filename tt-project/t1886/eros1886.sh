#!/bin/bash
# eros1886.sh run <tag> <budget s, 150..570> <before|after> <procs file under t1886/in>
# Task 1886, box side (yyz2-d30u08), the eros cell: the ErosMax split recipe (two passes) with a reference voice and
# first + last pictures, on the card's file. A copy of the lane's bin/job1856.sh (structure, env block, stop path,
# exit codes: unchanged), called by voice1886.sh inside the broker kit's job.sh. Against job1856.sh: the tree comes
# from the label, which is the side (before = tree-cfce12888e58, after = tree-7fb3b2075fbd; plain trees, no BUILD
# file needed); Q, the job folder, the rc file and the outputs are under t1886 (out/<side>/eros); the procs file is
# read from t1886/in; the driver is t1886/bin/drive1856.py (the same file as in/t1856/drive1856.py), run where it
# lies with `-p conftest` (as job1749.sh runs its driver) instead of from a copy inside the tree, so nothing is
# written to a tree; the holders check looks at our own account's open files only (the broker kit's rule: no look
# at other accounts' processes by name). Cases and pictures are read from in/t1856, the voices from t1756/in-man.
# What follows is job1856.sh's own header.
# t1856, box side (yyz2-d30u08): one device job that runs the processes of a procs file one after the other under ONE
# budget, each a model load of its own. There is no broker on the box: the caller holds the shared lock, on blx04
# (tt-project/t1783/chain1783.sh does this):
#   ttp lock --timeout 600 <box> -- ssh -o BatchMode=yes <box> <lane folder>/bin/job1783.sh \
#     run <tag> <budget s, 150..570> <label> <procs file under in/t1783> [build]
#   ... job1783.sh holders     (read only: who has a chip open)
#   ... job1783.sh stop <tag>  (stops that running job: SIGTERM to its job body only, which stops its driver)
# Made from tt-project/t1777/job1783.sh (structure, env, stop path, exit codes: unchanged) with the procs file and the
# card's file of tt-project/t1760/job1760.sh. A procs line: <name> <t2va|ref2va> <v1t|card> <tokens joined by commas>
#   t2va = plain requests, ref2va = voice tokens (-va, -vb); v1t = ErosMax's served file, card = the card's ref2va
#   file (ref2va only; its sha256 and header are checked as job1760.sh:41-42 does).
# A process whose done-<name> holds its plan is skipped; a process starts only with 150 s or more to the deadline;
# after a stop no further process starts; after a failed process (6) none either.
# Driver: in/t1856/drive1856.py (task 1783's plus the timed warm_split_voice call). Tree: tree-9d749251aa44. Build: build-a29b7b89691c. Caches: the lane's own cache/jit
# (kernels) and cache/dit (weights). Output: <lane folder>/t1783/out/<label> (one folder for all its processes).
# `build`: a missing transformer weight leaf is converted and written (resumable, several sends) instead of refused.
# No reset, no chip write, no sudo. 570 s at most: a driver stops at the job's deadline (budget - 40 s), pytest-timeout
# at budget - 10 s (a cold first clip that runs over: counted as stopped). Exit 0 every row of every process kept;
# 7 stopped on time, send it again, the plan continues (clips, caches and written tensors stay); 6 failed; 4 fewer
# than 32 chips; 3 an input is missing; 75 busy; 2 usage. A stop (a signal to this body, `stop <tag>`, the budget)
# goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL: this
# body waits for the driver's own device close. Only this job's own driver, and by `stop` its own job body, is ever
# signalled, by pid.
set -uo pipefail
MODE=${1:?run, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; PF=${5:-}; BLD=${6:-}
case $(hostname -s) in
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
bh-glx-803-d35u02) T=/mnt/raid/smarton/fasth3-d35u02 ;;
*) echo "eros1886: this is $(hostname -s), not yyz2-d30u08 or yyz2-d35u02"; exit 2 ;;
esac
# the lane's build: yyz2-d30u08 has a29b7b89691c (the build of task 1712's records), yyz2-d35u02 7521c0d87053; the
# two differ only in the dispatch kernel fix (tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp)
case $T in */fasth3-d30u08) K=a29b7b89691c ;; *) K=7521c0d87053 ;; esac
# W: the tree of the side, set below from the label (WTIP is the same tree: no tip* process here). IN: task 1856's
# cases and pictures (read only). PIN: the procs files. DRVSRC: the driver, run where it lies.
B=$T/build-$K; Q=$T/t1886; IN=$T/in/t1856; PIN=$Q/in; DRVSRC=$Q/bin/drive1856.py; V=$T/models/v1
# the card's ref2va file and its checked sha256, the two voice recordings at -18 LUFS (tt-project/t1760/job1760.sh:12-13, 82)
CARD=$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
# t1856: the key under test, set to the request keys a split voice job is served with
WARMKEYS="MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2"
CARDSHA=de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b
VA=$T/t1756/in-man/voiceA-ref-l18.wav; VB=$T/t1756/in-man/voiceB-ref-l18.wav
START=$(date +%s)
say() { echo "eros1886 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
# the sender reads this file to see the end of a run without asking the broker
[ "$MODE" = run ] && { mkdir -p $Q/jobs; trap 'echo $? > $Q/jobs/rc-${JOB//[!A-Za-z0-9_-]/}' EXIT; }
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
holders() {  # read only: a process of our own account with a chip open (by open file); no look at other accounts
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    # one line, its first 110 characters: a tool is named by the head of its command, never by text deep in a
    # `bash -c` body (job 008 was refused for a health loop whose function text names a chip tool)
    c=$( { tr '\0\n' '  ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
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
  p=$(cat $Q/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} run $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = run ] || { echo "run, stop or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in
before) W=$T/tree-cfce12888e58 ;;
after) W=$T/tree-7fb3b2075fbd ;;
*) echo "label: before or after (the side; it names the tree)"; exit 2 ;;
esac
WTIP=$W
case $PF in ''|.*|*[!A-Za-z0-9_.-]*) echo "procs file: a file name under t1886/in"; exit 2 ;; esac
case $BLD in '') BUILD=0 ;; build) BUILD=1 ;; *) echo "last word: build, or nothing"; exit 2 ;; esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { say "HOLD or NOT-USABLE in $T; nothing opened"; exit 75; }
[ -s $PIN/$PF ] || { say "missing: $PIN/$PF; nothing opened"; exit 3; }
mapfile -t LINES < <(grep -v -e '^#' -e '^$' $PIN/$PF)
NAMES=" "; V1T=0; REF=0; CRD=0; VBN=0
for L in "${LINES[@]}"; do  # <name> <t2va|ref2va> <v1t|card> <tokens>; these characters only, so no word of a line expands
  case $L in *[!a-z0-9,\ -]*) say "$PF: a line holds a-z, 0-9, commas, - and blanks only: ${L:0:60}"; exit 2 ;; esac
  set -- $L
  [ $# = 4 ] || { say "$PF: a line is <name> <t2va|ref2va> <v1t|card> <tokens>: ${L:0:60}"; exit 2; }
  case $1 in *[!a-z0-9]*) say "$PF: process name $1: a-z and 0-9"; exit 2 ;; esac
  case "$NAMES" in *" $1 "*) say "$PF: process $1 twice"; exit 2 ;; esac
  NAMES="$NAMES$1 "
  case $2/$3 in
  t2va/v1t) V1T=1 ;;
  ref2va/v1t) V1T=1; REF=1 ;;
  ref2va/card) CRD=1; REF=1 ;;
  *) say "$PF: process $1: t2va v1t, ref2va v1t or ref2va card"; exit 2 ;;
  esac
  case $4 in *-vb-*) VBN=1 ;; esac
done
[ ${#LINES[@]} -ge 1 ] || { say "$PF names no process"; exit 3; }
XFILE=$V/v1t.safetensors; UPS=$T/models/upscaler/upscaler.safetensors
# what a process of the file needs beside the common inputs: the served file; the reference transformer's folder and
# the voice recordings (job1760.sh:37, 82); the card's file
NEED=; [ $V1T = 1 ] && NEED="$NEED $XFILE"
[ $REF = 1 ] && NEED="$NEED $T/models/minimax-h3/transformer_ref $VA"
[ $VBN = 1 ] && NEED="$NEED $VB"
[ $CRD = 1 ] && NEED="$NEED $CARD"
for f in $W/COMMIT $W/pytest.ini $W/conftest.py $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py \
  $B/build_Release/lib $B/ttnn $T/venv/bin/python $DRVSRC $IN/cases.json $IN/frames/man-first.png \
  $IN/frames/man-last.png $IN/frames/ex2-first.png $IN/frames/ex2-last.png $T/models/minimax-h3/model_index.json $T/models/minimax-h3/text_encoder \
  $T/models/minimax-h3/vae $UPS $NEED; do
  [ -e $f ] || { say "missing: $f; nothing opened"; exit 3; }
done
grep -q '^# READYA1783' $DRVSRC || { say "the driver copy is not whole"; exit 3; }
[ "$(cut -c1-12 $W/COMMIT)" = "${W##*tree-}" ] || { say "$W/COMMIT is not ${W##*tree-}; nothing opened"; exit 3; }
if [ $CRD = 1 ]; then  # the card's file: the checks of job1760.sh:41-42 (task 1749's records on this box)
  grep -q "^$CARDSHA " $T/t1749/card.sha256 2> /dev/null || { say "the card's file is not checked (t1749/card.sha256); nothing opened"; exit 3; }
  { grep -q "only card 0 \[\] only ours 2 \['adaln_basis', 'adaln_mean'\]" $T/t1749/card.hdr 2> /dev/null && grep -q "^dtype or shape differs 0 \[\]" $T/t1749/card.hdr; } \
    || { say "the card's header does not fit v1t's (t1749/card.hdr); nothing opened"; exit 3; }
fi
# the staged tree names its build (stage1783.sh): only the box's build $K serves here
for w in $W $WTIP; do
  case "$NAMES" in *" tip"*) ;; *) [ $w = $W ] || continue ;; esac  # the tip's tree only when a tip* process is named
  [ -s $w/pytest.ini ] && [ -s $w/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py ] || { say "missing: the tree $w; nothing opened"; exit 3; }
  [ "$(cut -c1-12 $w/COMMIT)" = "${w##*tree-}" ] || { say "$w/COMMIT is not ${w##*tree-}; nothing opened"; exit 3; }
  # a plain tree has no BUILD file (the sender names its build); one that has it must name this box's build
  [ ! -e $w/BUILD ] || [ "$(head -c 40 $w/BUILD | tr -d '\n')" = $K ] || { say "$w names another build than $K; nothing opened"; exit 3; }
done
J=$Q/jobs/$JOB; ROOT=$Q/out/$LABEL/eros
mkdir -p $J $ROOT $Q/shapes $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
# the shapes whose kernels task 1783's jobs left in the cache (same build, same kernel sources)
cp -an $T/t1783/shapes/. $Q/shapes/ 2> /dev/null
cp -an $T/t1824/shapes/. $Q/shapes/ 2> /dev/null   # and task 1824's
cp -an $T/t1856/shapes/. $Q/shapes/ 2> /dev/null   # and task 1856's (the same recipe on the same kernel sources)
# the device mask the broker gives its job goes on to the driver as set; set empty means the devices are hidden
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { say "TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; say "device mask from the broker: set"
else MASK=; say "device mask from the broker: not set"; fi
# t1852: the repeat at low host load. T1856_MAX_LOAD=<n>: with the 1-minute load at or over n nothing is opened (exit 75).
if [ -n "${T1856_MAX_LOAD:-}" ]; then
  LD=$(cut -d' ' -f1 /proc/loadavg)
  awk -v l="$LD" -v m="$T1856_MAX_LOAD" 'BEGIN {exit !(l < m)}' || { say "host load $LD is not under $T1856_MAX_LOAD; nothing opened"; exit 75; }
  say "host load $LD, under $T1856_MAX_LOAD"
fi
exec 9> $T/job.lock
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { say "CHIPS: $N of 32; nothing opened"; exit 4; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
DL=$((START + BUDGET - 40)); MINLEFT=150
say "chip clock (AICLK) before the first process: $(clk)"
cd $ROOT || exit 3
rm -f $ROOT/done
say "start $JOB: label $LABEL, procs $PF (${#LINES[@]}:$NAMES), build-leaf $BUILD, $((DL - $(date +%s))) s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $K, kernels $(ls $Q/shapes | tr '\n' ' '), load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|cache miss' $1 | head -n 4 | cut -c1-300; }
WHY=  # the job's stop, once: no process starts after it
run_proc() {  # <name> <t2va|ref2va> <v1t|card> <tokens>: one driver process. 0 its rows are kept, 7 stopped on time, 6 failed
  local n=$1 task=$2 model=$3 plan=$4 xf=$XFILE left DRV PID rc SENT=0 TERMSENT= DUMPED= i=0 now d passed skipped
  local W=$W ROOT=$ROOT  # a tip* process: the tip's tree, and records of its own (a driver skips a clip its folder has)
  case $n in tip*) W=$WTIP; ROOT=$ROOT-tip; mkdir -p $ROOT || return 6 ;; esac
  [ $model = card ] && xf=$CARD
  if [ "$(cat $ROOT/done-$n 2> /dev/null)" = "$plan" ]; then say "proc $n: its rows were kept before this job"; return 0; fi
  left=$((DL - $(date +%s)))
  if [ -n "$TERMED" ] || [ -n "$WHY" ] || [ $left -lt $MINLEFT ]; then
    say "proc $n: not started, $left s to the deadline${WHY:+, $WHY}${TERMED:+, a signal to this job body}: the next job runs it"; return 7
  fi
  rm -f $ROOT/done-$n $ROOT/stopped-$n
  DRV=$DRVSRC  # run where it lies, outside the tree: the tree's conftest.py comes in with `-p conftest`
  say "proc $n starts: tree $(cut -c1-12 $W/COMMIT), task $task, file $model, $left s to the deadline, plan $plan"
  # env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
  # TT_METAL_KERNEL_PATH: the build copy has no models/, the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W.
  # The load keys of job1777.sh (what serving sets for ErosMax): model path, fixed length, traced, the file in ComfyUI
  # layout, attention off, decode overlap 32, the four matmul keys, the latent upscaler. No request key is set here.
  # For a voice process job1760.sh:72-83 sets the same load keys; from it come only the file by process (63, 77: the
  # card's for `card`) and the two voice recordings (82). Its MINIMAX_H3_LOWRES_STEPS=0 (79) is a request key of the
  # driver here, its MINIMAX_H3_PROMPT_KEYFRAMES=1 (79) is not read by a reference job, its
  # MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (75) is read by the tree's warm-up alone, which this driver does not run.
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 $MASK \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$xf \
    H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced \
    MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi \
    MINIMAX_H3_LOWRES_UPSCALER=$UPS \
    MINIMAX_H3_WARMUP_SPLIT_VOICE="$WARMKEYS" \
    A1783_ROOT=$ROOT A1783_LABEL=$LABEL A1783_PLAN=$plan A1783_CASES=$IN/cases.json A1783_FRAMES=$IN/frames \
    A1783_SHA=$(cat $W/COMMIT) A1783_BUILD_KEY=$K A1783_BUILD=$BUILD A1783_KMARK=$Q/shapes A1783_DEADLINE=$DL \
    A1783_JOB=$JOB A1783_STOP_FILE=$STOPF \
    A1783_PROC=$n A1783_TASK=$task A1783_MODEL=$model A1783_VA=$VA A1783_VB=$VB \
    nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 30)) \
    "$DRV" -k test_a1783 > $J/run-$n.log 2>&1 &
  PID=$!
  # Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
  # after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
  # and this body waits for that close, however long it takes (nobody may reset this box for us).
  while kill -0 $PID 2> /dev/null; do
    nap 0.25; i=$((i + 1)); now=$(date +%s)
    if [ -z "$WHY" ]; then
      if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
      elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
      fi
      if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
      [ $((i % 240)) = 0 ] && say "running $((now - START)) s (proc $n)"
    elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
      say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
    elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
      say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
    fi
  done
  wait $PID; rc=$?
  if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
  cat $J/run-$n.log >> $ROOT/run.log
  passed=$(grep -acE '^=+ 1 passed' $J/run-$n.log)
  # a stop that was there before the device open: the driver's gate skips the test, the device was never opened
  skipped=0; if grep -aqF 'A1783 stopped before the device open' $J/run-$n.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/run-$n.log); fi
  grep -aE 'A1783 (loaded|kept|end|stopped|gate|body|build|transformer)' $J/run-$n.log | tail -n 14 | cut -c1-400
  say "proc $n ended $(($(date +%s) - START)) s into the job, rc $rc, load $(cut -d' ' -f1 /proc/loadavg), rows $(cat $ROOT/results.jsonl 2> /dev/null | grep -c .)"
  if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done-$n ]; then
    say "proc $n: every row kept"; return 0
  fi
  if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
    say "proc $n stopped on time: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped-$n 2> /dev/null | tr '\n' ' ')"; return 7
  fi
  if grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' $J/run-$n.log; then
    say "proc $n stopped by the clock (pytest-timeout, rc $rc; the driver closed the device in its teardown)"; return 7
  fi
  say "proc $n FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs $J/run-$n.log; tail -n 20 $J/run-$n.log | cut -c1-300
  return 6
}
R=0
for L in "${LINES[@]}"; do
  [ $R = 6 ] && break  # nothing after a failed process; after a stopped one the next starts only with $MINLEFT s left
  set -- $L
  run_proc $1 $2 $3 $4; r=$?
  [ $r = 0 ] || R=$r
done
say "chip clock (AICLK) at the end, chips idle: $(clk)"
say "end $JOB after $(($(date +%s) - START)) s, rc $R, load $(cut -d' ' -f1 /proc/loadavg), rows $(cat $ROOT/results.jsonl 2> /dev/null | grep -c .)"
case $R in
0) echo "$PF" > $ROOT/done; say "DONE $LABEL: every row of $PF kept in $ROOT"; exit 0 ;;
7) say "STOPPED on time, send it again: the plan continues${WHY:+ ($WHY)}"; exit 7 ;;
esac
say "FAILED: a process failed (its lines are above); no later process ran"
exit 6
