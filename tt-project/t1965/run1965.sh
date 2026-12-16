#!/bin/bash
# Task 1965, body of one blx04 broker job: bash run1965.sh <budget s> <label> [check]
# ErosMax fast (v1t), plain first + last pictures, 10 s 1344x768, 3 small + learned upscale + 2 full forwards, LCM,
# on the tree of $W/COMMIT (the land head, build 91b739f8f40b: the head changes only models/). One process runs both
# arms of drive1965.py's A/B (blocks off / on / on / off, seeds 42-44); rows go to out/<label>/rows.jsonl.
# The env block, weights, DiT cache and inputs are task 1946's run1946.sh.
# To reuse for another cut: export its tree to data/t1965/tree-<sha> and pass it as T1965_TREE.
# Exit: 0 done, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; CHECK=${3:--}
Q=/home/smarton/fasth3/data/t1965; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$Q/job/drive1965.py; W=${T1965_TREE:-$Q/tree-d2770f22abba}
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1965: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors \
    $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc; do
  [ -e $f ] || { echo "T1965: missing $f"; exit 3; }
done
O=$Q/out/$L
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1965: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1965_IN=$IN T1965_ROOT=$O T1965_DEADLINE=$DL T1965_MODE=${T1965_MODE:-ab} T1965_EXPORT=${T1965_EXPORT:-1}
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1965"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1965_ROOT=$O/check exec $PYT --collect-only -q; fi
[ -e $O/done ] && { echo "T1965 $L: done already"; exit 0; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed
left=$((DL - $(date +%s)))
echo "T1965 $L: tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T1965 $L: pytest rc $r, rows $(grep -c '"row": "clip"' $O/rows.jsonl 2>/dev/null), log $RUNLOG, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
grep -h '"row": "\(load\|cut\|done\)"' $O/rows.jsonl 2>/dev/null | cut -c1-300
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && ! grep -q '"row": "cut"' $O/rows.jsonl 2>/dev/null; }; then
  echo "T1965 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T1965 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
