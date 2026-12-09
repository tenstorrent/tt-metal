#!/bin/bash
# t1660 (from task 1622's job script: several canvases a job, the pictures picked per clip), box side (yyz2-c21u08 or yyz2-d30u08): one FastH3 device job as a direct run. There is no broker on this box: the caller
# holds the shared lock, on blx04:
#   ttp lock yyz2-c21u08 -- ssh -o BatchMode=yes yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/job1660.sh \
#     flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/ with more KEY=VALUE lines>]
#   ... job1660.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again,
# the clips done and the caches stay), a stop (a signal to this body, `stop <tag>` or the
# budget) goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL
# (t1658: the stop path of commit 610bb9728a6a). The body waits for the driver's own device close; only this job's
# own driver, and by `stop` its own job body, is ever signalled, by pid.
set -uo pipefail
MODE=${1:?flash, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-flashon-c21}; PLAN=${5:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; MORE=${6:-}
case $(hostname -s) in
  bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
  bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
  *) echo "job1660: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
B=$T/build-f1d42f712847; W=$T/tree-ba296b215de6; O=$T/out
START=$(date +%s)
say() { echo "job1660 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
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
  case $c in *"${0##*/} flash $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
[ $MODE = flash ] || { echo "flash, stop or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
# t1660: the pictures are fitted to each canvas beforehand; every token names its canvas (z<width>x<height>)
Z=$(echo "$PLAN" | grep -o 'z[0-9]*x[0-9]*' | sort -u)
[ -n "$Z" ] || { echo "plan: a canvas (z1536x672 or z768x1344) in every token"; exit 2; }
for z in $Z; do case $z in z1536x672|z768x1344) ;; *) echo "plan: canvases z1536x672 and z768x1344 only, got '$z'"; exit 2 ;; esac; done
[ "$(echo "$PLAN" | tr ',' '\n' | grep -c .)" = "$(echo "$PLAN" | tr ',' '\n' | grep -c -- '-z[0-9]*x[0-9]*-')" ] || { echo "plan: a token without a canvas"; exit 2; }
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
PICS=(); for z in $Z; do PICS+=(in/frames/ex4-first-$z.png in/frames/ex4-last-$z.png); done
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/drive_flash1660.py in/cases.json \
  "${PICS[@]}" models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1205' $T/in/drive_flash1660.py || { say "the driver copy is not whole"; exit 3; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; exit 3; }
  while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
# another staged tree of the same build (stage1593.sh tree <commit>): a line T1593_TREE=tree-<12 hex> in the tasks/ file.
# another build on the box (build1593.sh; marker DONE-build-<key>): a line T1593_BUILD=build-<12 hex key>, with a tree
# of a commit that build serves (stage1593.sh tree <commit> <key>)
DB=DONE-build
for l in "${EXTRA[@]}"; do case $l in
  T1593_TREE=tree-[0-9a-f]*) W=$T/${l#T1593_TREE=} ;;
  T1593_BUILD=build-[0-9a-f]*) B=$T/${l#T1593_BUILD=}; DB=DONE-${l#T1593_BUILD=} ;;
esac; done
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { say "no staged tree $W"; exit 3; }
[[ ${B##*/} =~ ^build-[0-9a-f]{12}$ ]] && [ -e $T/$DB ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { say "no finished build $B"; exit 3; }
J=$T/jobs/$JOB; ROOT=$O/$LABEL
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
cp $T/in/drive_flash1660.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first-z@.png \
  T1205_END=$T/in/frames/ex4-last-z@.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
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
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1588 ' $J/flash.log | tail -n 12 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
