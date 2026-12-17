#!/bin/bash
# Task 2005, body of one blx04 broker job: bash run2005.sh <budget s> <label p<N>-<try>> <prime|prof> [fifo MiB, default 32] [cells, default es10,fl10]
# The decode-only op profile of drive2005.py (ErosMax two-pass 10 s 1344x768 clips es10 + fl10, saved latents), on the tree
# and build task 1995 used (tree 43af2ee2c2d5, build 91b739f8f40b), env block of run1995.sh.
#   prime: the streaming profiler with a 1 MiB FIFO and no CSV, so the profiled kernels compile into $Q/jit_prof (the profiled
#          kernels are not the unprofiled ones; a cold compile can take minutes); it gives the op ids of the decodes (prof json).
#   prof:  the profiler with a <fifo> MiB FIFO and the ops CSV; the CSV is written at mesh close (about 4 s per MiB of FIFO),
#          that time is kept inside the budget; a line every 30 s says so.
# Exit: 0 done (prime: primed), 7 stopped or out of time in prime (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label p<N>-<try>}; MODE=${3:?prime|prof}; FIFO=${4:-32}
Q=/home/smarton/fasth3/data/t2005; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$Q/job/drive2005.py; W=/home/smarton/fasth3/data/t1995/tree-43af2ee2c2d5
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2005: budget $BUDGET is outside 150..570"; exit 2; }
case "$MODE" in prime) FIFO=1 ;; prof) ;; *) echo "T2005: mode $MODE"; exit 2 ;; esac
case $FIFO in 1|2|4|8|16|32|64) ;; *) echo "T2005: FIFO a power of two, 1..64"; exit 2 ;; esac
case "$L" in p[0-9]-[0-9]|p[0-9][0-9]-[0-9]) ;; *) echo "T2005: label $L is not p<N>-<try>"; exit 2 ;; esac
J=${L%-*}
for f in $DRV $Q/job/drive1971.py $Q/job/prof1637.py $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt \
    $V/v1t.safetensors $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc \
    $Q/out/lat-es10-s44.pt $Q/out/lat-fl10-s44.pt; do
  [ -e $f ] || { echo "T2005: missing $f"; exit 3; }
done
O=$Q/out/$J; PJ=$Q/jit_prof; CSV=$O/ops.$L.csv
mkdir -p $Q/cwd $Q/tmp $O $PJ
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T2005: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
export TT_METAL_CACHE=$PJ TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_FIFO_MB=$FIFO
[ "$MODE" = prime ] || export TT_METAL_STREAMING_PROFILER_OPS_CSV=$CSV
CLOSE_S=$((4 * FIFO + 25)); [ "$MODE" = prime ] && CLOSE_S=40
DL=$((START + BUDGET - 30)); DDL=$((DL - CLOSE_S))  # the driver's own deadline leaves the mesh close its time
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1971_IN=$IN T1971_ROOT=$O T1971_DEADLINE=$DDL T1971_JOB=$L T1971_LABEL=$L T1971_EXPORT=0
export T2005_PROF=$Q/job/prof1637.py T2005_CELLS=${5:-${T2005_CELLS:-es10,fl10}} T2005_REPS=${T2005_REPS:-1} T2005_WARM=${T2005_WARM:-1} T2005_SEED=44
[ "$MODE" = prime ] && export T2005_PRIME=1
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2005"
rm -f $O/stop $O/failed $O/done $CSV
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
left=$((DL - $(date +%s)))
echo "T2005 $L: $MODE, FIFO $FIFO MiB, tree $(cat $W/COMMIT), cells $T2005_CELLS, $left s to the deadline (close kept: $CLOSE_S s), load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$L-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
STOP=0; trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
# no SIGKILL inside the close: the timeout is the job's cap less 30 s, then SIGTERM, 20 s later SIGKILL
( cd $Q/cwd && timeout --foreground -k 20 $((DL - START)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!
( n=0; while kill -0 $PID 2> /dev/null; do sleep 1; n=$((n + 1)); [ $((n % 30)) = 0 ] || continue
    if [ -e $O/done ]; then w="mesh close, ops csv $(stat -c %s $CSV 2> /dev/null || echo 0) bytes"; else w="decodes"; fi
    echo "T2005 watch $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $w, $((DL - $(date +%s))) s to the deadline, load $(cut -d' ' -f1 /proc/loadavg)"
  done ) &
HB=$!
wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
kill $HB 2> /dev/null; wait $HB 2> /dev/null
echo "T2005 $L: pytest rc $r, log $RUNLOG, $(TZ=America/Los_Angeles date '+%H:%M:%S PST'), $(( $(date +%s) - START )) s"
tail -n +$((N0 + 1)) $O/rows.jsonl 2>/dev/null | grep -E '"row": "(load|cut|done|failed)"' | cut -c1-300
if [ -e $O/done ] && [ $r = 0 ]; then
  if [ "$MODE" = prime ]; then touch $PJ/primed; echo "T2005 $L: PRIMED: the profiled kernels are in $PJ (no CSV); prof json $(stat -c %s $O/prof.$L.json) bytes"; exit 0; fi
  rows=0; [ ! -s $CSV ] || rows=$(wc -l < $CSV)
  [ "$rows" -gt 1000 ] || { echo "T2005 $L: FAILED: decodes done but $CSV has $rows lines"; tail -n 6 $RUNLOG | cut -c1-240; exit 6; }
  echo "T2005 $L: DONE: $O/prof.$L.json, $CSV $rows lines $(stat -c %s $CSV) bytes"; exit 0
fi
if [ "$MODE" = prime ] && [ ! -e $O/failed ] && [ ! -e $O/done ]; then
  echo "T2005 $L: prime out of time or stopped before the decodes ended: the cache keeps what compiled, send again"; tail -3 $RUNLOG | cut -c1-240; exit 7
fi
if [ -e $O/failed ] || [ ! -e $O/done ]; then
  echo "T2005 $L: failed or stopped. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TT_FATAL" $RUNLOG | cut -c1-300
  echo "T2005 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 6
