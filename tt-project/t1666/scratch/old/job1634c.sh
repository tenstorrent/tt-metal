#!/bin/bash
# Box side of task 1634's clip A/B (a lane box without a broker): one arm's process as a direct run. A copy of task
# 1633's job1633.sh; changed: the lane is read from the host name, own folder t1634c/, the env file is required and
# must name the staged tree, a label that is done is not run again, a stop file or SIGTERM ends the driver early and
# cleanly, and after the run the arm's keys, pins and `Flash factored:` line are checked (a wrong arm: ROWS-FAILED).
# The caller holds the lane's shared lock on the project host:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/t1634c/job1634c.sh \
#     flash <tag> <budget s, 150..570> <label ending in -base|-fac|-bal|-facbal> <plan> <file under tasks/>
#   ... job1634c.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again, the
# clips done and the caches stay), `timeout` ends it 25 s later, and only this job's own pids are ever signalled.
set -uo pipefail
MODE=${1:?flash or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "job1634c: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
B=$T/build-a29b7b89691c; W=$T/tree-unset; O=$T/out   # W: only from the env file's T1593_TREE line (the staged HEAD)
START=$(date +%s)
job_say() { echo "job1634c $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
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
  job_say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), DONE $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  exit 0
fi
[ $MODE = flash ] || { echo "flash or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
ARM=${LABEL##*-}
case $ARM in base|fac|bal|facbal) ;; *) echo "label must end in -base, -fac, -bal or -facbal"; exit 2 ;; esac
[ -n "$MORE" ] || { echo "the arm's env file under tasks/ is required"; exit 2; }
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base t1634c/drive_flash1634c.py in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
  [ -e $T/$f ] || { job_say "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1205' $T/t1634c/drive_flash1634c.py || { job_say "the driver copy is not whole"; exit 3; }
EXTRA=()
if [ -n "$MORE" ]; then
  [ -f $T/tasks/$MORE ] || { job_say "missing: tasks/$MORE"; exit 3; }
  while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
fi
# another staged tree of the same build (stage1593.sh tree <commit>): a line T1593_TREE=tree-<12 hex> in the tasks/ file.
# another build on the box (build1593.sh; marker DONE-build-<key>): a line T1593_BUILD=build-<12 hex key>, with a tree
# of a commit that build serves (stage1593.sh tree <commit> <key>)
DB=DONE-build-a29b7b89691c
for l in "${EXTRA[@]}"; do case $l in
  T1593_TREE=tree-[0-9a-f]*) W=$T/${l#T1593_TREE=} ;;
  T1593_BUILD=build-[0-9a-f]*) B=$T/${l#T1593_BUILD=}; DB=DONE-${l#T1593_BUILD=} ;;
esac; done
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { job_say "no staged tree $W"; exit 3; }
[[ ${B##*/} =~ ^build-[0-9a-f]{12}$ ]] && [ -e $T/$DB ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B"; exit 3; }
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit $T/t1634c/stop || exit 3
[ -e $ROOT/done ] && { job_say "DONE flash: $LABEL was done before, nothing opened"; exit 0; }
[ -e $T/t1634c/stop/$JOB ] && { job_say "stop file of $JOB is there, nothing opened"; exit 7; }
exec 9> $T/job.lock
flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then job_say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $T/t1634c/drive_flash1634c.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
job_say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPREQ=; SENT=
trap 'true' HUP; trap 'STOPREQ=1' TERM INT
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}" \
  nice -n 5 timeout -s TERM -k 15 $((left + 25)) \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# a stop (SIGTERM to this script, or the file t1634c/stop/<tag>): SIGTERM once to the driver itself (timeout's child;
# to timeout only when the child is not listed), so the driver ends its test, closes the device and exits by itself
while kill -0 $PID 2> /dev/null; do
  sleep 2
  if [ -z "$SENT" ] && { [ -n "$STOPREQ" ] || [ -e $T/t1634c/stop/$JOB ]; }; then
    c=$(cat /proc/$PID/task/$PID/children 2> /dev/null)
    job_say "stop asked: SIGTERM to the driver (pid ${c:-$PID})"; kill -TERM ${c:-$PID} 2> /dev/null; SENT=1
  fi
done
wait $PID; rc=$?
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|T1588 |T1634 pins|T1634 keys|Flash factored' $J/flash.log | tail -n 28 | cut -c1-420
# t1634: what this arm ran. Checked when the process rendered a clip: its two keys as the driver read them, at least
# one pins line, and the load line of the factored weights (non-zero in fac and facbal, absent or zero in the others).
keys=$(grep -a 'T1634 keys ' $J/flash.log | tail -n 1 | sed 's/.*T1634 keys //' | cut -c1-200)
fline=$(grep -aoE 'Flash factored: ff1 [0-9]+ blocks, to_qkv [0-9]+ blocks' $J/flash.log | tail -n 1)
npins=$(grep -ac 'T1634 pins' $J/flash.log); nclip=$(grep -ac 'T1205 clip' $J/flash.log); bad=
job_say "arm $ARM ($LABEL): T1634 keys ${keys:-none}; ${fline:-no Flash factored line}; $npins T1634 pins lines; $nclip clip lines"
if [ "$nclip" -ge 1 ]; then
  case $ARM in fac|facbal) kf='"MINIMAX_H3_FLASH_FACTORED": "1"' ;; *) kf='"MINIMAX_H3_FLASH_FACTORED": null' ;; esac
  case $ARM in bal|facbal) kb='"MINIMAX_H3_AGMM_MODE": "balanced"' ;; *) kb='"MINIMAX_H3_AGMM_MODE": null' ;; esac
  case $keys in *"$kf"*"$kb"*) ;; *) bad="keys are not the arm's ($kf, $kb)" ;; esac
  zero='ff1 0 blocks, to_qkv 0 blocks'
  case $ARM in
    fac|facbal) { [ -n "$fline" ] && [ "${fline#*: }" != "$zero" ]; } || bad="${bad:+$bad; }no non-zero 'Flash factored:' load line" ;;
    *) { [ -z "$fline" ] || [ "${fline#*: }" = "$zero" ]; } || bad="${bad:+$bad; }'$fline' in an arm that must not factor" ;;
  esac
  [ "$npins" -ge 1 ] || bad="${bad:+$bad; }no T1634 pins line"
fi
if [ -n "$bad" ]; then
  echo "$JOB $LABEL $bad" >> $ROOT/ROWS-FAILED
  job_say "ROWS FAILED for $LABEL in $JOB: $bad (written to $ROOT/ROWS-FAILED; its rows are marked, not compared)"; exit 6
fi
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  job_say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  job_say "STOPPED on time, send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
