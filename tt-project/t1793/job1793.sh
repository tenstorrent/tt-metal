#!/bin/bash
# t1793, box side (yyz2-d30u08; from tt-project/t1789/job1789.sh).
# One device job of one cell of HyperFlow H3 Flash: the cell with its reference (mode ref, task ref2va), then its plain
# first + last twin (mode fl, task t2va), each a model load of its own, on the tip's Python tree over build a29b7b89691c.
# Built as the serving project's rule builds Flash: mode ref takes MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0, mode fl the
# tree's speed defaults; fsdp off in both (the driver).
#   job1793.sh <voice|pics> <budget s 150..570>
# Exit 0: both modes done (a mode that raised counts as done: its row is the error). 7: stopped at a clip boundary, in
# the leaf writer or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
TAG=${1:?cell}; BUDGET=${2:?budget}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7
DRV=$Q/bin/drive1793.py; F=$Q/flash
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1793: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $TAG in
voice) NEED="$Q/in/voice/voice.wav" ;;
pics) NEED="$Q/in/pics/sheet.png" ;;
*) echo "cell voice|pics"; exit 2 ;;
esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/$TAG/first.png $Q/in/$TAG/last.png $Q/in/$TAG/prompt.txt $NEED \
  $F/ref2va_bf16/config.json $F/fl2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
mkdir -p $Q/cwd $Q/out/$TAG $Q/home $T/tmp/job $T/cache/jit $T/cache/dit
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1793"
echo "job1793 cell $TAG budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for MODE in ref fl; do
  O=$Q/out/$TAG/$MODE; mkdir -p $O; rm -f $O/stop
  { [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1793 $TAG $MODE: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; continue; }
  left=$((DL - $(date +%s)))
  [ $left -ge 120 ] || { echo "job1793 $TAG $MODE: $left s left, not started"; exit 7; }
  case $MODE in
  ref) extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
  *) extra="" ;;
  esac
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
    MINIMAX_H3_FLASH_PATH=$F T1793_FLASH=$F T1793_CELL=$TAG T1793_ROOT=$O T1793_IN=$Q/in/$TAG T1793_MODE=$MODE T1793_DEADLINE=$DL \
    T1793_SHA=b5fe2096ada7 T1793_BUILD=a29b7b89691c \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1793 (ROW|loaded|stops|FAILED|leaf)|packed sequence" $RUNLOG | cut -c1-520 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1793 $TAG $MODE rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
