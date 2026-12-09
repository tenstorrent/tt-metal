#!/bin/bash
# t1626, box side (a yyz2 lane; the lane folder is where this file lies, <lane>/in/t1626/): one decode-only device job as a direct run, after task 1588's job1588.sh (the same
# job.lock, the same holders check, the same environment). There is no broker on this box: the caller holds the shared
# lock and starts it as:
#   ttp lock yyz2-<lane> -- ssh -o BatchMode=yes yyz2-<lane> /mnt/raid/smarton/fasth3-<lane>/in/t1626/job1626.sh \
#     run <tag> <budget s, 150..570> <label> <file under tasks/ with T1626_PLAN= and T1626_TREE= lines>
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again, the arms
# done and the caches stay), `timeout` ends it 25 s later, and only this job's own pid is ever signalled.
set -uo pipefail
MODE=${1:?run}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-dec1626}; MORE=${5:-}
T=$(cd "$(dirname "$0")/../.." && pwd); B=$T/build-f1d42f712847; W=; O=$T/out; I=$T/in/t1626
START=$(date +%s)
job_log1626() { echo "job1626 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
case $T in /mnt/raid/smarton/fasth3-[a-z][0-9][0-9]u[0-9][0-9]) ;; *) echo "job1626: $T is no lane folder"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-${T##*-} ] || { echo "job1626: this is $(hostname -s), not the box of $T"; exit 2; }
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
[ $MODE = run ] || { echo "run"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $MORE in ''|*..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
for f in READY DONE-build DONE-venv DONE-check DONE-flash DONE-base in/t1626/drive_t1626.py in/t1626/st.npy \
  in/t1592/m10.npy models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json tasks/$MORE; do
  [ -e $T/$f ] || { job_log1626 "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1626' $I/drive_t1626.py || { job_log1626 "the driver copy is not whole"; exit 3; }
EXTRA=()
while IFS= read -r l; do case $l in T1626_[A-Z0-9_]*=*) EXTRA+=("$l") ;; esac; done < $T/tasks/$MORE
for l in "${EXTRA[@]}"; do case $l in T1626_TREE=tree-[0-9a-f]*) W=$T/${l#T1626_TREE=} ;; esac; done
[ -n "$W" ] && [ -s $W/COMMIT ] || { job_log1626 "no staged tree (T1626_TREE=tree-<12 hex> in tasks/$MORE)"; exit 3; }
# a staged tree whose commit needs a build of its own (stage1588.sh tree <commit> <build key>) names it in its BUILD file
if [ -s $W/BUILD ]; then
  K=$(head -c 40 $W/BUILD | tr -d '\n'); case $K in ''|*[!0-9a-f]*) job_log1626 "bad BUILD file in $W"; exit 3 ;; esac
  B=$T/build-$K
  for f in DONE-build-$K DONE-check-$K build-$K/build_Release/lib; do
    [ -e $T/$f ] || { job_log1626 "missing: $f (the build of $W); nothing opened"; exit 3; }
  done
fi
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { job_log1626 "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_log1626 "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
H=$(holders)
if [ -n "$H" ]; then job_log1626 "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1626_${LABEL//-/_}_${JOB//-/_}.py
cp $I/drive_t1626.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
job_log1626 "start $JOB: label $LABEL, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT) on ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg)"
trap 'true' TERM HUP INT
# TT_METAL_KERNEL_PATH: the build copy has no models/, the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  H3_VAE_TILE_OVERLAP=32 \
  T1626_ROOT=$ROOT T1626_LABEL=$LABEL T1626_COMMIT=$(cat $W/COMMIT) T1626_DEADLINE=$DL T1626_JOB=$JOB \
  T1626_FLASH=$T/models/flash T1626_STLAT=$I/st.npy T1626_M10LAT=$T/in/t1592/m10.npy \
  "T1626_LOAD_KEYS=MINIMAX_H3_FLASH_PATH MINIMAX_H3_MODEL_PATH H3_VAE_TILE_OVERLAP H3_SOL_ATTN LTX_TRACED" "${EXTRA[@]}" \
  nice -n 5 timeout -s TERM -k 15 $((left + 25)) \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1626 > $J/dec.log 2>&1 &
PID=$!
rc=0
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
rm -f $DRV
cat $J/dec.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/dec.log)
grep -aE 'T1626 load|T1626 stopped|T1626 arm' $J/dec.log | tail -n 14 | cut -c1-260
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/dec.log | head -n 3 | cut -c1-300; }
job_log1626 "end $JOB after $(($(date +%s) - START)) s, rc $rc, load $(cut -d' ' -f1 /proc/loadavg)"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  job_log1626 "DONE: $(cd $ROOT && ls *.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  job_log1626 "STOPPED, send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_log1626 "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/dec.log | cut -c1-300
exit 6
