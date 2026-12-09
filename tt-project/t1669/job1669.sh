#!/bin/bash
# Lane side of task 1669 (a lane box has no broker): one process as a direct run. A copy of task 1634's job1634c.sh
# and job1634.sh in one file; changed: everything of ours lives in <lane folder>/t1669/ (the staged tree, out/, jobs/,
# tasks/, stop/), the lane must have its READY file, the arms are base|fac|wide|ff1|qkv with their own key and
# `Flash factored:` check, a label is done when the timed clips of THIS plan exist (so two plans can fill one label),
# and the mode `spike` runs test_t1669_spike.py on the same staged tree.
# The caller holds the lane's lock on the project host:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/t1669/job1669.sh \
#     flash <tag> <budget s, 150..570> <label ending in -base|-fac|-wide|-ff1|-qkv> <plan> <file under t1669/tasks/>
#   ... job1669.sh spike <tag> <budget s, 150..570> spike - <file under t1669/tasks/>
#   ... job1669.sh stop <tag>   (SIGTERM to that job's body only; its loop stops the driver)
#   ... job1669.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again, the
# clips done and the caches stay). A stop (a signal to this body, `stop <tag>`, the file t1669/stop/<tag> or the
# budget) goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL
# (t1658: the stop path of commit 610bb9728a6a). The body waits for the driver's own device close; only this job's
# own driver, and by `stop` its own job body, is ever signalled, by pid.
# Exit: 0 done, 7 stopped on time, 6 the arm failed (or ran the wrong keys: ROWS-FAILED), 75 busy, 4 fewer than 32
# chips, 3 a file is missing, 2 usage.
set -uo pipefail
MODE=${1:?flash, spike, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "job1669: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
Q=$T/t1669; B=$T/build-a29b7b89691c; W=$Q/tree-unset; O=$Q/out   # W: only from the env file's T1593_TREE line
START=$(date +%s)
job_say() { echo "job1669 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }  # a sleep that a trapped signal ends at once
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
  job_say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), READY $([ -e $T/READY ] && echo yes || echo NO)"
  exit 0
fi
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  p=$(cat $Q/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) job_say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} flash $JOB "*|*"${0##*/} spike $JOB "*) ;; *) job_say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  job_say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
case $MODE in flash|spike) ;; *) echo "flash, spike, stop or holders"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
ARM=${LABEL##*-}
if [ $MODE = spike ]; then
  [ "$LABEL" = spike ] && [ "$PLAN" = - ] || { echo "spike: label spike, plan -"; exit 2; }
else
  case $ARM in base|fac|wide|ff1|qkv) ;; *) echo "label must end in -base, -fac, -wide, -ff1 or -qkv"; exit 2 ;; esac
  case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
fi
[ -n "$MORE" ] || { echo "the env file under t1669/tasks/ is required (it names the staged tree)"; exit 2; }
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $Q/tasks"; exit 2 ;; esac
[ -e $T/READY ] || { job_say "the lane has no READY file: nothing opened"; exit 3; }
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json \
  models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json t1669/drive_flash1669.py \
  t1669/test_t1669_spike.py t1669/tasks/$MORE; do
  [ -e $T/$f ] || { job_say "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1205' $Q/drive_flash1669.py || { job_say "the driver copy is not whole"; exit 3; }
EXTRA=()
while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $Q/tasks/$MORE
for l in "${EXTRA[@]}"; do case $l in T1593_TREE=tree-[0-9a-f]*) W=$Q/${l#T1593_TREE=} ;; esac; done
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { job_say "no staged tree $W"; exit 3; }
[ -e $T/DONE-build-a29b7b89691c ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B"; exit 3; }
ROOT=$O/$LABEL; [ $MODE = spike ] && ROOT=$O/spike-${W##*/tree-}
J=$Q/jobs/$JOB
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit $Q/stop || exit 3
if [ $MODE = spike ]; then
  [ -e $ROOT/spike.complete ] && { job_say "DONE spike: was done before, nothing opened"; exit 0; }
else
  todo=
  for k in ${PLAN//,/ }; do case $k in w*) ;; *) [ -e $ROOT/$LABEL-$k.mp4 ] || todo=1 ;; esac; done
  [ -n "$todo" ] || { job_say "DONE flash: the timed clips of this plan were there for $LABEL, nothing opened"; exit 0; }
fi
[ -e $Q/stop/$JOB ] && { job_say "stop file of $JOB is there, nothing opened"; exit 7; }
exec 9> $T/job.lock
flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then job_say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
TD=$W/models/tt_dit/tests/models/minimax_h3
cd $O || exit 3
left=$((DL - $(date +%s)))
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
BASE=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_DYNAMIC_LENGTH=0)
if [ $MODE = spike ]; then
  DRV=$TD/test_t1669_spike_${JOB//-/_}.py; LOG=$J/spike.log; KEY=test_t1669_spike
  cp $Q/test_t1669_spike.py $DRV || exit 3
  before=$(wc -l < $ROOT/spike.jsonl 2> /dev/null || echo 0)
  RUN=(T1669_OUT=$ROOT T1669_ROWS=9728 T1669_END=$DL T1669_FLASH=$T/models/flash/fl2va_bf16 T1669_SHA=$(cat $W/COMMIT)
    T1669_JOB=$JOB)
else
  DRV=$TD/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py; LOG=$J/flash.log; KEY=test_t1205
  cp $Q/drive_flash1669.py $DRV || exit 3
  rm -f $ROOT/stopped $ROOT/done
  RUN=(MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
    MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
    T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png
    T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL
    T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$J/stop
    T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
    T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}")
fi
job_say "start $JOB ($MODE): label $LABEL, plan $PLAN, $left s to the deadline, overlay commit $(cat $W/COMMIT) (${W##*/}), ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (nothing in between)
env -i "${BASE[@]}" "${RUN[@]}" nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k $KEY > $LOG 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# 4 s later only if the driver still runs and catches it (the spike test has no stop file: it takes that SIGTERM),
# a stack dump (SIGUSR1) at 8 s; never SIGKILL: the driver's own exit closes the device, and this body waits for it.
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ -e $Q/stop/$JOB ]; then WHY="TERMED the stop file t1669/stop/$JOB"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; job_say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && job_say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    job_say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    job_say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); job_say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $J/pid
rm -f $DRV
cat $LOG >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $LOG)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $LOG; then skipped=$(grep -acE '^=+ 1 skipped' $LOG); fi
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $LOG | head -n 3 | cut -c1-300; }
if [ $MODE = spike ]; then
  after=$(wc -l < $ROOT/spike.jsonl 2> /dev/null || echo 0)
  grep -aE '^\[t1669\] (grid|end|wide)' $LOG | tail -n 8 | cut -c1-300
  job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc, rows $before -> $after, load $(cut -d' ' -f1 /proc/loadavg)"
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/spike.complete ]; then job_say "DONE spike"; exit 0; fi
  if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then job_say "STOPPED on time, send it again${WHY:+: $WHY}"; exit 7; fi
  if [ "$after" -gt "$before" ] && grep -aq 'KeyboardInterrupt' $LOG; then job_say "STOPPED by a signal with new rows, send it again"; exit 7; fi
  job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
  exit 6
fi
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1588 |T1669 pins|T1669 keys|Flash factored|FLASH_FACTORED' $LOG | tail -n 28 | cut -c1-420
# what this arm ran, checked when the process rendered a clip: its keys as the driver read them and the load line of
# the factored weights (base: absent or zero; fac, wide: both layers; ff1: ff1 only; qkv: to_qkv only)
keys=$(grep -a 'T1669 keys ' $LOG | tail -n 1 | sed 's/.*T1669 keys //' | cut -c1-300)
fline=$(grep -aoE 'Flash factored: ff1 [0-9]+ blocks, to_qkv [0-9]+ blocks' $LOG | tail -n 1)
nff=0; nqk=0
[[ $fline =~ ff1\ ([0-9]+)\ blocks,\ to_qkv\ ([0-9]+)\ blocks ]] && { nff=${BASH_REMATCH[1]}; nqk=${BASH_REMATCH[2]}; }
# the wide arm: the load line names the dtype between a pair's halves (float32 with the wide key, else bfloat16)
between=$(grep -aoE 'Flash factored: .*(float32|bfloat16) between' $LOG | tail -n 1 | grep -oE '(float32|bfloat16) between' | cut -d' ' -f1)
npins=$(grep -ac 'T1669 pins' $LOG); nclip=$(grep -ac 'T1205 clip' $LOG); bad=
job_say "arm $ARM ($LABEL): T1669 keys ${keys:-none}; ${fline:-no Flash factored line}; between the halves: ${between:-not said}; $npins T1669 pins lines; $nclip clip lines"
if [ "$nclip" -ge 1 ]; then
  case $ARM in
    base) kf=null; kw=null; wf=0; wq=0 ;;
    fac) kf='"1"'; kw=null; wf=1; wq=1 ;;
    wide) kf='"1"'; kw='"1"'; wf=1; wq=1 ;;
    ff1) kf='"ff1"'; kw=null; wf=1; wq=0 ;;
    qkv) kf='"to_qkv"'; kw=null; wf=0; wq=1 ;;
  esac
  case $keys in
    *"\"MINIMAX_H3_FLASH_FACTORED\": $kf"*"\"MINIMAX_H3_FLASH_FACTORED_WIDE\": $kw"*) ;;
    *) bad="keys are not the arm's (FACTORED $kf, WIDE $kw)" ;;
  esac
  [ $((nff > 0)) = $wf ] && [ $((nqk > 0)) = $wq ] \
    || bad="${bad:+$bad; }factored load line '${fline:-none}' is not the arm's (ff1 kept: $wf, to_qkv kept: $wq)"
  case $ARM:$between in
    wide:bfloat16|fac:float32|ff1:float32|qkv:float32) bad="${bad:+$bad; }the load line says $between between a pair's halves" ;;
    wide:) job_say "arm wide: the load line does not name the dtype between the halves: the wide path is NOT confirmed by the log" ;;
  esac
fi
if [ -n "$bad" ]; then
  echo "$JOB $LABEL $bad" >> $ROOT/ROWS-FAILED
  job_say "ROWS FAILED for $LABEL in $JOB: $bad (written to $ROOT/ROWS-FAILED; its rows are marked, not compared)"; exit 6
fi
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  job_say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  job_say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
exit 6
