#!/bin/bash
# t1769, box side (yyz2-d30u08 or yyz2-d35u02): one ErosMax or Mystic device job as a direct run. There is no broker
# on these boxes: the caller holds the shared lock, on blx04 (tt-project/t1769/chain1769.sh does this):
#   ttp lock --timeout 600 <box> -- ssh -o BatchMode=yes <box> <lane folder>/bin/job1769.sh \
#     run <tag> <budget s, 150..570> <label> <plan> [<file under tasks/> | -] [build]
#   ... job1769.sh holders     (read only: who has a chip open)
#   ... job1769.sh stop <tag>  (stops that running job: SIGTERM to its job body only, which stops its driver)
# Structure and stop path: tt-project/t1738/job1738.sh. Load keys and the model by label: tt-project/t1712/jobA1712.sh
# (what serving sets for these models): label em-<x> = ErosMax, file v1t; mys<x> = Mystic 0.25 fuse, file v1tm025.
# Driver: in/t1769/drive1769.py. Tree: tree-3dba04a274bc, or the line T1588_TREE=tree-<12 hex> of the tasks file (no
# other line is taken: the env list below is fixed). Build: build-7521c0d87053. Caches: the lane's own cache/jit
# (kernels) and cache/dit (weights), as job1738.sh and job1735d.sh. Output: <lane folder>/t1769/out/<label>.
# `build`: a missing transformer weight leaf is converted and written (resumable, several sends) instead of refused.
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (budget - 40 s), pytest-timeout
# at budget - 10 s (a cold first clip that runs over: counted as stopped, as jobA1712.sh does). Exit 0 every row
# kept; 7 stopped on time, send it again (clips, caches and written tensors stay); 6 failed; 4 fewer than 32 chips;
# 3 an input is missing; 75 busy; 2 usage. A stop (a signal to this body, `stop <tag>`, the budget) goes to the driver
# as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL: this body waits for the
# driver's own device close. Only this job's own driver, and by `stop` its own job body, is ever signalled, by pid.
set -uo pipefail
MODE=${1:?run, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}; BLD=${7:-}
case $(hostname -s) in
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
bh-glx-803-d35u02) T=/mnt/raid/smarton/fasth3-d35u02 ;;
*) echo "job1769: this is $(hostname -s), not yyz2-d30u08 or yyz2-d35u02"; exit 2 ;;
esac
# the lane's build: yyz2-d30u08 has a29b7b89691c (the build of task 1712's records), yyz2-d35u02 7521c0d87053; the
# two differ only in the dispatch kernel fix (tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp)
case $T in */fasth3-d30u08) K=a29b7b89691c ;; *) K=7521c0d87053 ;; esac
B=$T/build-$K; W=$T/tree-3dba04a274bc; Q=$T/t1769; IN=$T/in/t1769; V=$T/models/v1
START=$(date +%s)
say() { echo "job1769 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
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
  p=$(cat $T/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} run $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = run ] || { echo "run, stop or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in *[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $LABEL in
em-[a-z0-9]*) MODEL=v1t ;;
mys|mys[a-z0-9-]*) MODEL=v1tm025 ;;
*) echo "label: em-<x> (ErosMax, v1t) or mys<x> (Mystic, v1tm025)"; exit 2 ;;
esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
[ "$MORE" = - ] && MORE=
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "tasks file: a file under $T/tasks, or -"; exit 2 ;; esac
case $BLD in '') BUILD=0 ;; build) BUILD=1 ;; *) echo "last word: build, or nothing"; exit 2 ;; esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { say "HOLD or NOT-USABLE in $T; nothing opened"; exit 75; }
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; exit 3; }
  while IFS= read -r l; do
    case $l in
    T1588_TREE=tree-[0-9a-f]*) l=${l#T1588_TREE=}; case $l in *[!a-z0-9-]*) say "bad tree line in tasks/$MORE"; exit 3 ;; esac; W=$T/$l ;;
    [A-Z]*=*) say "tasks/$MORE: only a T1588_TREE=tree-<hex> line is taken here, not ${l%%=*}"; exit 3 ;;
    esac
  done < $T/tasks/$MORE
fi
XFILE=$V/$MODEL.safetensors; UPS=$T/models/upscaler/upscaler.safetensors
for f in $W/COMMIT $W/pytest.ini $W/conftest.py $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py \
  $B/build_Release/lib $B/ttnn $T/venv/bin/python $IN/drive1769.py $IN/cases.json $IN/frames/ex4-first.png \
  $IN/frames/ex4-last.png $T/models/minimax-h3/model_index.json $T/models/minimax-h3/text_encoder \
  $T/models/minimax-h3/vae $XFILE $UPS; do
  [ -e $f ] || { say "missing: $f; nothing opened"; exit 3; }
done
grep -q '^# READYA1769' $IN/drive1769.py || { say "the driver copy is not whole"; exit 3; }
# the staged tree names its build (stage1769.sh): only the box's build $K serves here
if [ -s $W/BUILD ]; then
  [ "$(head -c 40 $W/BUILD | tr -d '\n')" = $K ] || { say "$W names another build than $K; nothing opened"; exit 3; }
fi
J=$T/jobs/$JOB; ROOT=$Q/out/$LABEL
mkdir -p $J $ROOT $Q/shapes $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { say "CHIPS: $N of 32; nothing opened"; exit 4; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
DL=$((START + BUDGET - 40))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_a1769_${LABEL//-/_}_${JOB//-/_}.py
cp $IN/drive1769.py $DRV || exit 3
cd $ROOT || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL ($MODEL), build-leaf $BUILD, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), build $K, kernels $(ls $Q/shapes | tr '\n' ' '), load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# Mystic on serving's galaxies also carries these three (h3.py:179 SOL_ENV; attention stays off)
MYS=(); [ $MODEL = v1tm025 ] && MYS=(H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160)
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
# TT_METAL_KERNEL_PATH: the build copy has no models/, the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W.
# The load keys of serving for both models (jobA1712.sh:60-70): model path, fixed length, traced, the file in ComfyUI
# layout, attention off, decode overlap 32, the four matmul keys, the latent upscaler. No request key is set here.
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$XFILE \
  H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced \
  MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi \
  MINIMAX_H3_LOWRES_UPSCALER=$UPS ${MYS[@]+"${MYS[@]}"} \
  A1769_ROOT=$ROOT A1769_LABEL=$LABEL A1769_PLAN=$PLAN A1769_CASES=$IN/cases.json A1769_FRAMES=$IN/frames \
  A1769_SHA=$(cat $W/COMMIT) A1769_BUILD_KEY=$K A1769_BUILD=$BUILD A1769_KMARK=$Q/shapes A1769_DEADLINE=$DL \
  A1769_JOB=$JOB A1769_STOP_FILE=$STOPF \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 30)) \
  "$DRV" -k test_a1769 > $J/run.log 2>&1 &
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
skipped=0; if grep -aqF 'A1769 stopped before the device open' $J/run.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/run.log); fi
grep -aE 'A1769 (loaded|kept|end|stopped|gate|body|build|transformer|stage)' $J/run.log | tail -n 26 | cut -c1-400
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|cache miss' $J/run.log | head -n 4 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg), rows $(cat $ROOT/results.jsonl 2> /dev/null | grep -c .)"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  say "DONE $LABEL: every row kept in $ROOT"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
if grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' $J/run.log; then
  say "STOPPED by the clock (pytest-timeout, rc $rc; the driver closed the device in its teardown), send it again"; exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/run.log | cut -c1-300
exit 6
