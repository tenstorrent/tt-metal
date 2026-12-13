#!/bin/bash
# t1786, box side (yyz2-d30u08; from tt-project/t1768/job1768.sh and the ErosMax keys of tt-project/t1761/jobda1761.sh:46-53).
# One device job of one cell: ErosMax v1t, one pass, 6 forwards, on the tip's Python tree over build a29b7b89691c (the
# tip's build differs only by the profiler terminate at mesh close). It runs the cell's reference process, then its
# plain first + last twin, each a model load of its own.
#   job1786.sh <pictures|video> <budget s 150..570>
# Exit 0: both modes done (a mode that raised counts as done: its row is the error). 7: stopped at a clip boundary or
# by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
CELL=${1:?cell}; BUDGET=${2:?budget}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1786; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7; DRV=$Q/drive1786.py
XFILE=$T/models/v1/v1t.safetensors
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1786: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $CELL in pictures | video) ;; *) echo "cell pictures|video"; exit 2 ;; esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/sheet.png $Q/in/first.png $Q/in/last.png $Q/in/vref/073.jpg $Q/in/prompt-$CELL-ref.txt $Q/in/prompt-$CELL-fl.txt \
  $W/COMMIT $W/pytest.ini $B/build_Release/lib $XFILE $T/models/minimax-h3/transformer_ref $T/models/minimax-h3/transformer \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
mkdir -p $Q/cwd $Q/out/$CELL $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1786"
echo "job1786 cell $CELL budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for MODE in ref fl; do
  O=$Q/out/$CELL/$MODE; mkdir -p $O; rm -f $O/stop
  { [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1786 $CELL $MODE: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; continue; }
  left=$((DL - $(date +%s)))
  [ $left -ge 120 ] || { echo "job1786 $CELL $MODE: $left s left, not started"; exit 7; }
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    H3_TRANSFORMER_FILE=$XFILE H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced \
    MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 \
    MINIMAX_H3_PROMPT_KEYFRAMES=1 \
    T1786_ROOT=$O T1786_IN=$Q/in T1786_CELL=$CELL T1786_MODE=$MODE T1786_DEADLINE=$DL T1786_SHA=b5fe2096ada7 T1786_BUILD=a29b7b89691c \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1786 (ROW|loaded|stops|FAILED)|packed sequence" $RUNLOG | cut -c1-420 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1786 $CELL $MODE rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
