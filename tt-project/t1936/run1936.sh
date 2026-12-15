#!/bin/bash
# Task 1936, body of one blx04 broker job: bash run1936.sh <budget s> <label> <fast|speedoff> <arms> [check]
# ErosMax fast (v1t) on the ltx-rt tip tree c43101b15110 (build 91b739f8f40b), the Momo start+end picture job, seeds
# 42-44, one process, one label folder that a re-sent job goes on in (a saved clip is not rendered again).
# fast: the load-time switches as served. speedoff: every speed default of ours off at load (the three matmul
# fidelities at HiFi4, the attention mode accurate, the VAE's own tile overlap of 64).
# Exit: 0 every clip is saved, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; MODE=${3:?fast or speedoff}; ARMS=${4:?arms}; CHECK=${5:-}
Q=/home/smarton/fasth3/data/t1936; B=/home/smarton/fasth3/data/builds/91b739f8f40b; DRV=$Q/job/drive1936.py
W=$Q/tree; IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$Q/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1936: budget $BUDGET is outside 150..570"; exit 2; }
{ [ "$MODE" = fast ] || [ "$MODE" = speedoff ]; } || { echo "T1936: mode $MODE"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors \
    $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $Q/dit_cache/minimax-h3/text_encoder $Q/job/unset.inc; do
  [ -e $f ] || { echo "T1936: missing $f"; exit 3; }
done
if [ "$CHECK" != check ]; then   # one box per arm: an arm another box holds is left out here (claim1936.sh)
  if [ $MODE = speedoff ]; then
    [ "$(bash $Q/job/claim1936.sh blx04 speed-off)" = speed-off ] || { echo "T1936 $L: speed-off is another box's arm, nothing to render here"; exit 0; }
  else
    ARMS=$(bash $Q/job/claim1936.sh blx04 $ARMS)
    case $ARMS in ''|base) echo "T1936 $L: every arm of this step is another box's, nothing to render here"; exit 0 ;; esac
  fi
fi
mkdir -p $Q/cwd $Q/tmp $Q/out/$L
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1936: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$Q/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
if [ $MODE = fast ]; then
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
else
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 H3_VAE_TILE_OVERLAP=64
fi
O=$Q/out/$L; JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools T1936_ROOT=$O T1936_IN=$IN T1936_DEADLINE=$DL T1936_ARMS=$ARMS T1936_SEEDS=42,43,44
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1936"
if [ "$CHECK" = check ]; then cd $Q/cwd && exec $PYT --collect-only -q; fi
rm -f $O/stop $O/failed; STOP=0; trap 'STOP=1; touch $O/stop' TERM INT
left=$((DL - $(date +%s)))
echo "T1936 $L: mode $MODE, arms $ARMS, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
echo "T1936 $L: pytest rc $rc, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^frames-.*[0-9]\.npy$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
tail -n 20 $RUNLOG | cut -c1-300
echo "T1936 end after $(($(date +%s) - START)) s"
[ -e $O/done ] && exit 0
{ [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ]; } && exit 7
# a clip that ran into the job's own time limit (a cold kernel cache): the next job goes on with warm kernels
[ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && exit 7
exit 6
