#!/bin/bash
# Box side of the op-level spike: test_t1634_spike.py as one direct device job on the lane's staged build and
# tree. A lane has no broker, so the caller must hold the lane's shared lock for the whole job:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job1634.sh spike <tag> <budget s, 150..570>
#   ... job1634.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the test stops before its deadline (exit 7 = send it again, the
# rows done stay in out/t1634-spike/spike.jsonl), `timeout` ends it 25 s later, and only this job's own pid is
# ever signalled.
set -uo pipefail
MODE=${1:?spike or holders}; JOB=${2:-x}; BUDGET=${3:-570}
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "job1634: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
B=$T/build-a29b7b89691c; W=$T/tree-a29b7b89691c; O=$T/out; ROOT=$O/t1634-spike
START=$(date +%s)
say() { echo "job1634 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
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
  say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), rows $(wc -l < $ROOT/spike.jsonl 2> /dev/null || echo 0)"
  exit 0
fi
[ $MODE = spike ] || { echo "spike or holders"; exit 2; }
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
for f in DONE-build DONE-venv DONE-flash in/test_t1634_spike.py models/flash/fl2va_bf16/config.json \
  models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
[ -s $W/COMMIT ] || { say "no staged tree $W"; exit 3; }
[ -s $B/ttnn/ttnn/_ttnn.so ] || { say "no finished build $B"; exit 3; }
J=$T/jobs/$JOB
mkdir -p $J $ROOT $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t1634_spike_${JOB//-/_}.py
cp $T/in/test_t1634_spike.py $DRV || exit 3
cd $O || exit 3
left=$((DL - $(date +%s)))
before=$(wc -l < $ROOT/spike.jsonl 2> /dev/null || echo 0)
say "start $JOB: $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load $(cut -d' ' -f1 /proc/loadavg), rows so far $before"
trap 'true' TERM HUP INT
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_DYNAMIC_LENGTH=0 \
  T1634_OUT=$ROOT T1634_ROWS=9728 T1634_END=$DL T1634_FLASH=$T/models/flash/fl2va_bf16 \
  nice -n 5 timeout -s TERM -k 15 $((left + 25)) \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1634_spike > $J/spike.log 2>&1 &
PID=$!
rc=0
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
rm -f $DRV
cat $J/spike.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/spike.log)
after=$(wc -l < $ROOT/spike.jsonl 2> /dev/null || echo 0)
grep -aE '^\[t1634\] (grid|end)' $J/spike.log | tail -n 3 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/spike.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc, rows $before -> $after, load $(cut -d' ' -f1 /proc/loadavg)"
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/spike.complete ]; then say "DONE spike"; exit 0; fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then say "STOPPED on time, send it again"; exit 7; fi
if [ "$after" -gt "$before" ] && grep -aq 'KeyboardInterrupt' $J/spike.log; then
  say "STOPPED by a signal with new rows, send it again"; exit 7
fi
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/spike.log | cut -c1-300
exit 6
