#!/bin/bash
# t1637, box side (yyz2-d30u08 or yyz2-c21u08): one FastH3 device job as a direct run. A copy of
# tt-project/t1612/job1612.sh for the tree of ltx-rt e6b750851e27 on the build a29b7b89691c and the driver
# drive1637.py (stage1637.sh puts them there and marks DONE-stage1637), plus a profile mode. The caller holds the
# lane's shared lock, on blx04:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job1637.sh \
#     flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/ with more KEY=VALUE lines>]
#   ... job1637.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again, the
# clips done and the caches stay), `timeout` ends it 25 s later, and only this job's own pids are ever signalled.
#
# Profile mode: the tasks/ file has the line T1637_PROFILE=1 (and may have T1637_FIFO_MB=<1 2 4 8 16 32 64>,
# T1637_PRIME=1). The FIFO size must be a power of two (rtoptions.cpp ends the process on any other number); 32 MiB
# is the default: task 1491's job 030 kept the last 3 forwards with it and its close took 130 s.
# The plan is then ONE clip. The job runs under the streaming profiler with its own kernel cache cache/jit_prof1637
# (profiled kernels are other programs: about 227 s of compile on a first clip). The clip ends when its audio
# section starts, the op names go to out/<label>/prof.<tag>.json, and the mesh close writes out/<label>/ops.<tag>.csv
# (about 4 s per MiB of FIFO; a line every 30 s tells the CSV's size). The time of that close is kept inside the job:
#   close = 5 s per MiB + 30 s (32 MiB: 190 s);  clip = 285 s with a cold cache (262 s measured), 60 s with a warm one
#   the driver starts the clip only with clip + close left before the deadline (start + budget - 30 s), and stops a
#   clip that is still running when only the close is left. So the close ends by the deadline, 20 s before pytest's
#   own time limit and 25 s before `timeout`.
# A prime job (T1637_PRIME=1, or by itself when a cold clip cannot fit or an earlier job of the clip stopped on
# time): the same profiler env with a 1 MiB FIFO and no CSV, so nearly the whole job is there to compile. It exits 7.
# Exit: 0 done, 7 stopped on time or primed (send it again, new tag, same label), 75 busy, 6 failed, 3 a file is
# missing, 4 not 32 chips, 2 bad arguments.
set -uo pipefail
MODE=${1:?flash or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-u1637}; PLAN=${5:-wmos-n243-f6-t-s44,mos-n243-f6-t-s44}; MORE=${6:-}
case $(hostname -s) in  # the lane folder of the box this runs on, and the seconds its model load takes (measured:
# yyz2-d30u08 job tx101-105834 was loaded 28 s after its start, yyz2-c21u08 61 s)
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08; LOAD_S=65 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08; LOAD_S=30 ;;
*) echo "job1637: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
B=$T/build-a29b7b89691c; W=$T/tree-e6b750851e27; O=$T/out
START=$(date +%s)
say() { echo "job1637 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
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
[ $MODE = flash ] || { echo "flash or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
for f in DONE-small DONE-build-a29b7b89691c DONE-venv DONE-check DONE-flash DONE-base DONE-stage1637 in/drive1637.py \
  in/prof1637.py in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json \
  models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1205' $T/in/drive1637.py || { say "the driver copy is not whole"; exit 3; }
(cd $T && sha256sum -c --quiet DONE-stage1637 > /dev/null 2>&1) || { say "a staged file is not the one stage1637.sh sent (DONE-stage1637); nothing opened"; exit 3; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; exit 3; }
  while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
PROFILE=0; PRIME=0; FIFO=32
for l in ${EXTRA[@]+"${EXTRA[@]}"}; do case $l in
  T1637_PROFILE=1) PROFILE=1 ;;
  T1637_PRIME=1) PRIME=1 ;;
  T1637_FIFO_MB=*) FIFO=${l#T1637_FIFO_MB=} ;;
esac; done
case $FIFO in 1|2|4|8|16|32|64) ;; *) echo "T1637_FIFO_MB: a power of two, 1..64 MiB"; exit 2 ;; esac
if [ $PROFILE = 1 ]; then case $PLAN in *,*|w*) echo "profile mode: one clip that is no warm-up"; exit 2 ;; esac; fi
[ -s $W/COMMIT ] && [ "$(cat $W/BUILD 2> /dev/null)" = a29b7b89691c ] || { say "no staged tree $W of the build a29b7b89691c"; exit 3; }
[ -s $B/ttnn/ttnn/_ttnn.so ] || { say "no finished build $B"; exit 3; }
J=$T/jobs/$JOB; ROOT=$O/$LABEL; PJ=$T/cache/jit_prof1637; CSV=$ROOT/ops.$JOB.csv
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $T/in/drive1637.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
JIT=$T/cache/jit; PEX=(); HOW=unprofiled
if [ $PROFILE = 1 ]; then
  mkdir -p $PJ || exit 3
  JIT=$PJ; CLOSE_S=$((5 * FIFO + 30)); CLIP_S=285; WARM=cold
  if [ -e $PJ/warm.$PLAN ]; then CLIP_S=60; WARM=warm; fi
  if [ $WARM = cold ] && { [ -e $PJ/prime.$PLAN ] || [ $((left - LOAD_S)) -lt $((CLIP_S + CLOSE_S)) ]; }; then PRIME=1; fi
  if [ $PRIME = 1 ]; then FIFO=1; CLOSE_S=35; CLIP_S=60; fi
  NEED=$((CLIP_S + CLOSE_S))
  PEX=(TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_FIFO_MB=$FIFO T1637_PROF=$T/in/prof1637.py
    T1637_PROF_STOP=audio T1637_PROF_NEED=$NEED T1637_PROF_CLOSE=$CLOSE_S)
  [ $PRIME = 1 ] || PEX+=(TT_METAL_STREAMING_PROFILER_OPS_CSV=$CSV)
  HOW="profile ($WARM cache$([ $PRIME = 0 ] || echo ', PRIME: no CSV'), FIFO $FIFO MiB, clip needs $NEED s left, close keeps $CLOSE_S s)"
  rm -f $CSV $ROOT/prof.$JOB.json
fi
say "start $JOB: label $LABEL, plan $PLAN, $HOW, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load $(cut -d' ' -f1-3 /proc/loadavg), $(uptime | sed 's/^ *//' | cut -c1-90)"
trap 'true' TERM HUP INT
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors \
  ${EXTRA[@]+"${EXTRA[@]}"} ${PEX[@]+"${PEX[@]}"} \
  nice -n 5 timeout -s TERM -k 15 $((left + 25)) \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
HB=
if [ $PROFILE = 1 ]; then
  # a line every 30 s: the mesh close writes the CSV with no other output. Its own process, stopped by its own pid.
  ( exec 9>&-
    n=0
    while kill -0 $PID 2> /dev/null; do
      sleep 1; n=$((n + 1)); [ $((n % 30)) = 0 ] || continue
      if [ -e $ROOT/prof.$JOB.json ] || [ -e $ROOT/stopped ]; then what="mesh close, ops csv $(stat -c %s $CSV 2> /dev/null || echo 0) bytes"; else what="clip"; fi
      echo "job1637 watch $(TZ=America/Toronto date '+%H:%M:%S EST'): $what, $((DL - $(date +%s))) s to the deadline, load $(cut -d' ' -f1 /proc/loadavg)"
    done ) &
  HB=$!
fi
rc=0
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
END=$(date +%s)
if [ -n "$HB" ]; then kill $HB 2> /dev/null; wait $HB 2> /dev/null; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
if [ $PROFILE = 1 ]; then  # the cache markers, before any line is written (a lost ssh must not lose them)
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ] && [ -s $ROOT/prof.$JOB.json ]; then
    touch $PJ/warm.$PLAN; rm -f $PJ/prime.$PLAN
  elif [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ ! -e $PJ/warm.$PLAN ]; then
    touch $PJ/prime.$PLAN
  fi
fi
grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 |T1637 prof' $J/flash.log | tail -n 12 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $((END - START)) s ($((DL - END)) s before the deadline), rc $rc, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  if [ $PROFILE = 0 ]; then say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0; fi
  [ -s $ROOT/prof.$JOB.json ] || { say "FAILED profile: the clip ended but there is no prof.$JOB.json"; exit 6; }
  if [ $PRIME = 1 ]; then say "PRIMED $PLAN: the profiled kernels are in cache/jit_prof1637 (no CSV in a prime job); send it again"; exit 7; fi
  rows=0; [ ! -s $CSV ] || rows=$(wc -l < $CSV)
  [ "$rows" -gt 1000 ] || { say "FAILED profile: prof.$JOB.json is there but ops.$JOB.csv has $rows lines (the close did not write it)"; tail -n 6 $J/flash.log | cut -c1-240; exit 6; }
  say "DONE profile $PLAN: $ROOT/prof.$JOB.json $(stat -c %s $ROOT/prof.$JOB.json) bytes, ops.$JOB.csv $rows lines $(stat -c %s $CSV) bytes"; exit 0
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  say "STOPPED on time, send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
