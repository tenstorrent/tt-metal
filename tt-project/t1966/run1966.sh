#!/bin/bash
# Task 1966, body of the one blx04 broker job: bash run1966.sh <budget s> <label> <cells> [check]
# the card's ref2va file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, read through task 1952's link named v1t.safetensors, its DiT cache leaf, text encoder and other module caches in task 1952's dit_cache, read only) on tree c43101b15110 (build 91b739f8f40b; tree, kernel-side DiT cache and
# voice are task 1942's staged ones, read only), request form ref2va: voice B as recorded + first + last pictures of
# set-woman (not offset), 10 s 1344x768, one pass (Euler), MINIMAX_H3_PROMPT_KEYFRAMES=1. Every other setting is
# run1949.sh's voice8 process (the kit task 1956 ran: the voice encoder's time split on, serving's 2048-row ladder,
# the sound trace as the preset has it). One process for the whole job; <cells> is a list prompt:seed:forwards with
# the prompt read from job/prompts/<prompt>.txt (drive1966.py). No frames file is kept, no seconds row is taken.
# A resend goes on after the cells already saved. The job ends itself inside its budget (at most 570 s).
# Exit: 0 every clip is saved, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; CELLS=${3:?cells}; CHECK=${4:--}
Q=/home/smarton/fasth3/data/t1966; S=/home/smarton/fasth3/data/t1942; C=/home/smarton/fasth3/data/t1952; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$S/tree
IN=/home/smarton/fasth3/private/voice-ref/set-woman; DIT=$C/dit_cache; VOICE=$S/in/voiceB-ref.wav
V1T=$C/ref2va/as-v1t/v1t.safetensors; UPS=/home/sulphur/models/v1/upscaler.safetensors
MP=/home/smarton/models/minimax-h3
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1966.py
LEAF=$DIT/minimax-h3/comfy_pruned_v1t_40222934056_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1966: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $V1T $UPS $VOICE $PYBIN/python \
    $LEAF/proj_in.weight.tensorbin $DIT/minimax-h3/text_encoder $Q/job/unset.inc $MP/transformer_ref; do
  [ -e $f ] || { echo "T1966: missing $f"; exit 3; }
done
for c in ${CELLS//,/ }; do
  [ -s $Q/job/prompts/${c%%:*}.txt ] || { echo "T1966: missing prompt of cell $c"; exit 3; }
done
[ "$(stat -L -c %s $V1T)" = 40222934056 ] || { echo "T1966: $V1T is not the card file by its size"; exit 3; }
[ "$(cat $W/COMMIT | cut -c1-12)" = c43101b15110 ] || { echo "T1966: tree $(cat $W/COMMIT) is not c43101b15110"; exit 3; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
O=$Q/out/$L/voice8
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1966: $Q/cwd holds a tree"; exit 3; }
source $PYBIN/activate
export T1949_PROMPT=$Q/job/prompts/long.txt T1949_RUNG=79872
source $Q/job/unset.inc; unset MINIMAX_H3_WARMUP_SPLIT_VOICE T1949_PLAN T1956_CELLS T1949_FORWARDS QUIET_SH
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$DIT H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$UPS H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
DL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools T1949_IN=$IN T1949_VOICE=$VOICE T1949_DEADLINE=$DL T1949_SEEDS=43,46,44
export T1964_CELLS=$CELLS T1964_PROMPTS=$Q/job/prompts
export T1949_ROOT=$O T1949_PROC=voice T1949_ARMS=v18 MINIMAX_H3_MODEL_PATH=$MP MINIMAX_H3_AUDIO_T_SHARD=1
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1949"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1949_ROOT=$Q/out/$L/check exec $PYT --collect-only -q; fi
STOP=0; PID=
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed $O/done
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { touch $O/stopped; echo "T1966: $left s left, nothing started"; exit 7; }
echo "T1966 $L: cells $CELLS, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T1966 $L: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^clip-.*[0-9]\.mp4$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
tail -n 12 $RUNLOG | cut -c1-300
echo "T1966 end after $(($(date +%s) - START)) s"
[ -e $O/done ] && exit 0
{ [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && exit 7
[ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && exit 7
exit 6
