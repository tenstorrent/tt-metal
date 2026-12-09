#!/bin/bash
# t1672, box side (a lane of harness/bin/fasth3-lanes.txt): one device job of the Flash 10 s text timing, our tip
# against the author's branch (RULE-1672.md). A job runs one or two arms, each its own process with the device closed
# in between, under one budget:
#   o = our tip: tree-f45ee407c95d on build-a29b7b89691c, driver t1672/in/drive_ours1672.py (task 1652's, unchanged)
#   h = his branch: t1672/tree-4bf18ea1f153 on t1672/main-87a83b29395d, driver t1672/in/drive_his1672.py, no switch set
# The caller holds the lane's lock, on the project host:
#   ttp lock <lock> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/abjob1672.sh <tag> <budget s> <arms: h|o|oh|ho> <n> [all]
# `ho all`: his arm has the whole budget (his kernels may still need compiling: 1641 of them, a time nobody has
# measured on a lane); ours follows only when 110 s are left, enough for its load, its warm-up and 3 timed clips.
# Labels: ss1672o<n> and ss1672h<n> (out/<label>/). The stop path is task 1652's (commit 610bb9728a6a): a stop (a
# signal to this body, or the budget) goes to the driver as its stop file, SIGTERM 4 s later if it is caught, a stack
# dump at 8 s, never SIGKILL: the driver closes the device itself. No reset, no chip write, no sudo. 150..570 s.
# Exit: 0 every arm done, 7 an arm stopped on time (its clips stay), 75 busy, 4 fewer than 32 chips, 6 failed
# (a later arm is then not started), 3 input missing, 2 bad use.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/out; X=$T/t1672
START=$(date +%s)
say() { echo "abjob1672 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
case $T in */fasth3-[a-z0-9]*) ;; *) echo "abjob1672: $T is no lane folder"; exit 2 ;; esac
case $(hostname -s) in *-"${T##*/fasth3-}") ;; *) echo "abjob1672: this is $(hostname -s), not the box of $T"; exit 2 ;; esac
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
JOB=${1:-}; BUDGET=${2:-570}; ARMS=${3:-}; NUM=${4:-}; MODE=${5:-}
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $ARMS in h|o|oh|ho) ;; *) echo "arms: h, o, oh or ho"; exit 2 ;; esac
case $NUM in [1-9]) ;; *) echo "n: 1..9"; exit 2 ;; esac
case $ARMS/$MODE in */|ho/all) ;; *) echo "the fifth word is nothing, or all with ho"; exit 2 ;; esac
PLAN=wex4s-n243-f6-t-s44,ex4s-n243-f6-t-s44,ex4s-n243-f6-t-s42,ex4s-n243-f6-t-s43,ex4s-n243-f6-t-s44-r2,ex4s-n243-f6-t-s42-r2,ex4s-n243-f6-t-s43-r2
WO=$T/tree-f45ee407c95d; BO=$T/build-a29b7b89691c; WH=$X/tree-4bf18ea1f153; BH=$X/main-87a83b29395d
for f in DONE-check-a29b7b89691c DONE-build-a29b7b89691c DONE-venv DONE-small DONE-flash DONE-base in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json \
  t1672/DONE-stage1672 t1672/in/drive_ours1672.py t1672/in/drive_his1672.py t1672/in/SHA256SUMS tree-f45ee407c95d/COMMIT \
  build-a29b7b89691c/ttnn/ttnn/_ttnn.so t1672/tree-4bf18ea1f153/COMMIT t1672/main-87a83b29395d/ttnn/ttnn/_ttnn.so \
  t1672/main-87a83b29395d/build_Release/lib t1672/main-87a83b29395d/runtime/sfpi t1672/dit/minimax-h3 \
  t1672/in/dit-manifest.txt t1672/CACHE-OK; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
(cd $X/in && sha256sum -c --quiet SHA256SUMS) || { say "a driver copy is not whole; nothing opened"; exit 3; }
# his tree's weight cache: every file his tree read on the project host is there with its size (cachefix1672.sh made
# it so; job 1 found a file missing only with the device open)
LEFT=$(LC_ALL=C comm -23 <(LC_ALL=C sort $X/in/dit-manifest.txt) <(cd $X/dit/minimax-h3 && find -L . -type f -printf '%s %P\n' | LC_ALL=C sort) | wc -l)
[ "$LEFT" = 0 ] || { say "his weight cache lacks $LEFT of $(wc -l < $X/in/dit-manifest.txt) files; nothing opened"; exit 3; }
[ ! -e $BO/KERNELS-1652 ] || { say "$BO carries another task's kernel files: not the tip; nothing opened"; exit 3; }
J=$T/jobs/$JOB
mkdir -p $J $T/home $T/tmp/job $T/cache/jit $T/cache/dit $X/jit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|[Tt]imed? ?out' $1 | head -n 4 | cut -c1-300; }
STOPF=$J/stop-request; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
stoploop() {  # stoploop <the second the budget stop is due> <its name>: waits for $PID, the driver; sets rc and WHY
  WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
  while kill -0 $PID 2> /dev/null; do
    nap 0.25; i=$((i + 1)); now=$(date +%s)
    if [ -z "$WHY" ]; then
      if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
      elif [ $now -ge $1 ]; then WHY="STOPPED $2"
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
}
END=$((START + BUDGET - 30))   # the last arm's deadline; the budget stop follows 25 s later
arm() {  # arm <o|h> <deadline second>: one process; sets ARC (0 done, 7 stopped on time, 6 failed, 75 busy, 4 chips)
  local a=$1 DL=$2 W B LABEL ROOT DRV left H N passed t0 l0
  LABEL=ss1672$a$NUM; ROOT=$O/$LABEL; mkdir -p $ROOT || { ARC=6; return; }
  H=$(holders)
  if [ -n "$H" ]; then say "arm $a not started, the chips are held:"; echo "$H" | head -n 8; ARC=75; return; fi
  # all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
  N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
  [ "$N" = 32 ] || { say "arm $a not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; ARC=4; return; }
  left=$((DL - $(date +%s)))
  [ $left -ge 60 ] || { say "arm $a not started: $left s to its deadline"; ARC=7; return; }
  if [ $a = o ]; then W=$WO; B=$BO; else W=$WH; B=$BH; fi
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
  if [ $a = o ]; then cp $X/in/drive_ours1672.py $DRV; else cp $X/in/drive_his1672.py $DRV; fi || { ARC=6; return; }
  rm -f $ROOT/stopped $ROOT/done $STOPF
  t0=$(date +%s); l0=$(cut -d' ' -f1 /proc/loadavg)
  say "start arm $a of $JOB: label $LABEL, $left s to its deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load1 $l0"
  # env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
  # TT_METAL_KERNEL_PATH: neither build copy has models/; a tree's own kernels are in $W.
  if [ $a = o ]; then
    # our tip as RULE-1672.md names it: task 1652's four switches and prompt reuse off, every other switch at the tree's default
    env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
      TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
      PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
      MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
      MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_PROMPT_REUSE=0 \
      T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
      T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
      T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \
      T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
      T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors \
      nice -n 5 \
      $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
      "$DRV" -k test_t1205 > $J/flash-$a.log 2>&1 &
  else
    # his branch as he runs it: no H3_, MINIMAX_H3_, TT_DIT_ or LTX_ switch, only the model and cache paths
    env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
      TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
      PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$X/jit TT_DIT_CACHE_DIR=$X/dit \
      MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
      T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
      T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
      T1205_JOB=$JOB T1205_STOP_FILE=$STOPF \
      nice -n 5 \
      $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
      "$DRV" -k test_t1205 > $J/flash-$a.log 2>&1 &
  fi
  PID=$!
  stoploop $((DL + 25)) "arm $a's deadline in the budget of $BUDGET s"
  rm -f $DRV
  cat $J/flash-$a.log >> $ROOT/run.log
  passed=$(grep -acE '^=+ 1 (passed|skipped)' $J/flash-$a.log)
  grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 ' $J/flash-$a.log | tail -n 10 | cut -c1-240
  echo "$a $LABEL start=$t0 load1_start=$l0 end=$(date +%s) load1_end=$(cut -d' ' -f1 /proc/loadavg) rc=$rc passed=$passed" >> $J/arms.txt
  say "end arm $a of $JOB after $(($(date +%s) - t0)) s, rc $rc"
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
    say "DONE arm $a: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | wc -l) clip records"; ARC=0; return
  fi
  if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
    say "STOPPED arm $a on time: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; ARC=7; return
  fi
  say "FAILED arm $a rc $rc; first error lines, then the last 20 lines"; errs $J/flash-$a.log; tail -n 20 $J/flash-$a.log | cut -c1-300
  ARC=6
}
cd $O || exit 3
: > $J/arms.txt; rm -f $J/result
say "start $JOB: arms $ARMS${MODE:+ $MODE}, n $NUM, budget $BUDGET s, load1 $(cut -d' ' -f1 /proc/loadavg), $(nproc) cpus"
OUT=0
case $ARMS in
o|h) arm $ARMS $END; OUT=$ARC ;;
oh|ho)
  # the first arm leaves the second its time: ours needs about 150 s, his about 300 s with his kernels compiled
  a1=${ARMS:0:1}; a2=${ARMS:1:1}
  if [ $a1 = o ]; then D1=$((START + 200)); elif [ "$MODE" = all ]; then D1=$END; else D1=$((END - 190)); fi
  arm $a1 $D1; OUT=$ARC
  if [ $ARC = 0 ] || [ $ARC = 7 ]; then
    if [ -n "$TERMED" ]; then say "arm $a2 not started: a stop was asked"; OUT=7
    elif [ "$MODE" = all ] && [ $((END - $(date +%s))) -lt 110 ]; then
      say "arm $a2 not started: $((END - $(date +%s))) s left, under the 110 s its load, warm-up and 3 timed clips need"
    else
      for i in 1 2 3 4 5 6 7 8 9 10; do [ -z "$(holders)" ] && break; nap 1; done   # the first arm's device close
      arm $a2 $END; [ $ARC = 0 ] || OUT=$ARC
    fi
  else say "arm $a2 not started: arm $a1 ended with $ARC"
  fi ;;
esac
say "end $JOB after $(($(date +%s) - START)) s, exit $OUT"
echo "rc=$OUT start=$START end=$(date +%s)" > $J/result   # the chain reads it back when its ssh was cut mid-job
exit $OUT
