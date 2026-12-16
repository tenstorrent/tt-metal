#!/bin/bash
# Task 1967: one blx04 broker job, one process: short references first, then the first long reference of the process.
#   bash run1967.sh <budget s> <label> [run | check]
# ErosMax fast (v1t, serving's keys), base pipeline, ref2va, a voice + first + last, encoder split on, 4 forwards,
# the tree's defaults for the condition buffer (MINIMAX_H3_CONDITION_SHORT_ROWS is never set).
# Steps: drive1967.py. From task 1957's run1957.sh (same build, inputs, caches and keys; its `voice` process).
set -uo pipefail
BUDGET=${1:?budget s}; L=${2:?label}; MODE=${3:-run}
START=$(date +%s); STOP=0
Q=/home/smarton/fasth3/data/t1967; S=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree
IN=/home/smarton/fasth3/private/voice-ref/set-woman; VOICE=$S/in/voiceB-ref.wav; DIT=$S/dit_cache
V1T=/home/sulphur/models/v1/v1t.safetensors; UPS=/home/sulphur/models/v1/upscaler.safetensors
MP=/home/smarton/models/minimax-h3
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1967.py
LEAF=$DIT/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget $BUDGET outside 150..570"; exit 2; }
NEED="$DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $PYBIN/python $Q/job/unset.inc $MP/transformer_ref"
NEED="$NEED $IN/first.jpg $IN/last.jpg $Q/job/prompt-long.txt $V1T $UPS $VOICE $LEAF/proj_in.weight.tensorbin $DIT/minimax-h3/text_encoder"
for f in $NEED; do [ -e $f ] || { echo "missing $f"; exit 3; }; done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
O=$Q/out/$L
mkdir -p $Q/cwd $Q/tmp $O
[ -z "$(ls $Q/cwd | grep -E '^(ttnn|tt_metal)$')" ] || { echo "$Q/cwd holds a package folder"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc; unset MINIMAX_H3_WARMUP_SPLIT_VOICE MINIMAX_H3_CONDITION_SHORT_ROWS MINIMAX_H3_PROMPT_KEYFRAMES MINIMAX_H3_DRAM_PROBE
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_MODEL_PATH=$MP
DL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1967"
if [ "$MODE" = check ]; then cd $Q/cwd && T1967_ROOT=$Q/tmp T1967_IN=$IN exec $PYT --collect-only -q; fi
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
[ -e $O/done ] && { echo "T1967 $L: done already"; exit 0; }
rm -f $O/stop $O/failed $O/stopped
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { touch $O/stopped; echo "T1967 $L: $left s left, not started"; exit 7; }
echo "T1967 $L: tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && export T1967_ROOT=$O T1967_DEADLINE=$DL
  export T1967_IN=$IN T1967_VOICE=$VOICE T1967_PROMPT=$Q/job/prompt-long.txt T1967_RUNG=79872 MINIMAX_H3_AUDIO_T_SHARD=1 \
    TT_DIT_CACHE_DIR=$DIT H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_LOWRES_UPSCALER=$UPS H3_SOL_ATTN=0 \
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
    MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
  exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T1967 $L: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
tail -n 20 $RUNLOG | cut -c1-300
echo "T1967 end after $(($(date +%s) - START)) s, rc $r"
[ -e $O/done ] && exit 0
{ [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && exit 7
[ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && exit 7
exit 6
