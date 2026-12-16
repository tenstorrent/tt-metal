#!/bin/bash
# Task 1980 check B: bash run1980.sh <budget s> <erosmax|old10eros> <seed>
# One 10 s 1344x768 first + last clip of the voice tests' spoken line (task 1966's kit: tree c43101b15110, build
# 91b739f8f40b, set-woman pictures, prompts/long.txt) with the sound stages saved by drive1980.py. erosmax: the served
# v1t file with the served 'fast' recipe (arm p31: 3 small + 1 full, Euler, learned upscaler, serving's matmul
# switches). old10eros: serving's q7a file, one pass, 8 forwards, MINIMAX_H3_LOWRES_STEPS=0, tree matmul defaults; its
# DiT cache is serving's own leaf, read through a link (a miss fails the job: nothing is converted or written).
# MINIMAX_H3_AUDIO_T_SHARD=0 as serving sets it. No seconds row is taken. The job ends itself inside <budget> (at most
# 570 s). Exit: 0 done, 7 stopped or out of time, 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; M=${2:?model}; SEED=${3:?seed}
Q=/home/smarton/fasth3/data/t1980; S=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$S/tree
IN=/home/smarton/fasth3/private/voice-ref/set-woman; VOICE=$S/in/voiceB-ref.wav; UPS=/home/sulphur/models/v1/upscaler.safetensors
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1980.py
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1980: budget $BUDGET is outside 150..570"; exit 2; }
case $M in
  erosmax) FILE=/home/sulphur/models/v1/v1t.safetensors; SIZE=40222982712; CACHE=$S/dit_cache; LEAF=comfy_pruned_v1t_40222982712_resident_adaln; ARM=p31; FW=4 ;;
  old10eros) FILE=/home/sulphur/models/q7/q7a.safetensors; SIZE=40265608072; CACHE=$Q/dit_cache; LEAF=comfy_pruned_q7a_40265608072_resident_adaln; ARM=p1; FW=8 ;;
  *) echo "T1980: model $M is not erosmax or old10eros"; exit 2 ;;
esac
for f in $DRV $Q/job/drive1966.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $UPS $VOICE $PYBIN/python \
    $CACHE/minimax-h3/text_encoder $Q/job/unset.inc $Q/job/prompts/long.txt $MP/transformer $FILE \
    $CACHE/minimax-h3/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; do
  [ -e $f ] || { echo "T1980: missing $f"; exit 3; }
done
[ "$(stat -L -c %s $FILE)" = $SIZE ] || { echo "T1980: the size of $FILE is not $SIZE"; exit 3; }
[ -z "$(find $CACHE -maxdepth 4 -xtype l | head -n 1)" ] || { echo "T1980: a broken link in $CACHE"; exit 3; }
[ "$(cat $W/COMMIT | cut -c1-12)" = c43101b15110 ] || { echo "T1980: tree $(cat $W/COMMIT) is not c43101b15110"; exit 3; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1980: $Q/cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc; unset MINIMAX_H3_WARMUP_SPLIT_VOICE T1949_PLAN T1956_CELLS T1949_FORWARDS QUIET_SH T1964_CELLS
export T1949_PROMPT=$Q/job/prompts/long.txt T1949_RUNG=79872 T1980_MODEL=$M
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
if [ $M = erosmax ]; then
  export MINIMAX_H3_LOWRES_UPSCALER=$UPS
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
fi
export PYTHONPATH=$W:$B/ttnn:$B/tools T1949_IN=$IN T1949_VOICE=$VOICE T1949_SEEDS=$SEED T1964_PROMPTS=$Q/job/prompts
export MINIMAX_H3_MODEL_PATH=$MP T1966_NO_FRAMES=1
export TT_DIT_CACHE_DIR=$CACHE H3_TRANSFORMER_FILE=$FILE
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; O=$Q/out/$M; mkdir -p $O; rm -f $O/stop $O/failed $O/done
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "T1980 $M: $left s left, nothing started"; exit 7; }
export T1949_ROOT=$O T1949_DEADLINE=$JDL T1949_PROC=plain T1966_FRAMES=243 T1949_ARMS=$ARM MINIMAX_H3_AUDIO_T_SHARD=0 T1949_FORWARDS=$FW
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1949"
echo "T1980 $M: arm $ARM, seed $SEED, tree $(cat $W/COMMIT), job $JOB, $left s, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T1980 $M: pytest rc $r, clips $(ls $O 2>/dev/null | grep -c '^clip-.*[0-9]\.mp4$'), stage files $(ls $O 2>/dev/null | grep -c '^\(lat\|proj\|wav\)-.*\.npy$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -n "T1980 stage" $RUNLOG | cut -c1-400
tail -n 6 $RUNLOG | cut -c1-300
echo "T1980 end after $(($(date +%s) - START)) s"
if [ -e $O/done ]; then exit 0; elif [ -e $O/failed ]; then exit 6; else exit 7; fi
