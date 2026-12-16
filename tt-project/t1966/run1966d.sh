#!/bin/bash
# Task 1966 job C copy of run1966b.sh with two more stage fields (<file>/<proc>/<fw>/<cells>/<s>/<tag>/<frames>: tag names the folder, frames 145 = 6 s, rung check only at 243): bash run1966d.sh <budget s> <label> <stage>...
# stage = <file>/<proc>/<forwards>/<cells or seeds>/<stage s>: file card (the card's ref2va file, read through task
# 1952's link, its DiT cache) or hybrid (the served v1t file, task 1942's cache); proc voice (ref2va, voice B + first +
# last, cells prompt:seed:forwards read from job/prompts) or plain (t2va, first + last, long prompt, arm p1, cells =
# seeds 43,46,44). Tree c43101b15110 (build 91b739f8f40b), the kit of run1966.sh/run1964.sh otherwise: one pass
# (Euler), MINIMAX_H3_PROMPT_KEYFRAMES=1 (4 forwards plain also MINIMAX_H3_LOWRES_STEPS=0), serving's 2048-row ladder.
# Each stage is one process in its own folder out/<label>/<file>-<proc><forwards>; a stage never gets more than its
# <stage s>, nor the job's budget (at most 570 s). No seconds row is taken. Exit: 0 all stages done, 7 a stage stopped
# or out of time, 6 a stage failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2; [ $# -ge 1 ] || { echo "T1966: no stage"; exit 2; }
Q=/home/smarton/fasth3/data/t1966; S=/home/smarton/fasth3/data/t1942; C=/home/smarton/fasth3/data/t1952; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$S/tree
IN=/home/smarton/fasth3/private/voice-ref/set-woman; VOICE=$S/in/voiceB-ref.wav; UPS=/home/sulphur/models/v1/upscaler.safetensors
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1966.py
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1966: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.jpg $IN/last.jpg $IN/prompt.txt $UPS $VOICE $PYBIN/python \
    $C/dit_cache/minimax-h3/text_encoder $S/dit_cache/minimax-h3/text_encoder $Q/job/unset.inc $MP/transformer $MP/transformer_ref \
    $C/ref2va/as-v1t/v1t.safetensors /home/sulphur/models/v1/v1t.safetensors; do
  [ -e $f ] || { echo "T1966: missing $f"; exit 3; }
done
[ "$(stat -L -c %s $C/ref2va/as-v1t/v1t.safetensors)" = 40222934056 ] || { echo "T1966: the card file's size is not 40222934056"; exit 3; }
[ "$(cat $W/COMMIT | cut -c1-12)" = c43101b15110 ] || { echo "T1966: tree $(cat $W/COMMIT) is not c43101b15110"; exit 3; }
for st in "$@"; do
  IFS=/ read -r F P FW CELLS SEC TAG NF <<< "$st"
  { [[ $F = card || $F = hybrid ]] && [[ $P = voice || $P = plain ]] && [[ $FW = 4 || $FW = 8 || $FW = 31 ]] && [ -n "${SEC:-}" ]; } || { echo "T1966: bad stage $st"; exit 2; }
  [ $P = plain ] || for c in ${CELLS//,/ }; do [ -s $Q/job/prompts/${c%%:*}.txt ] || { echo "T1966: missing prompt of cell $c"; exit 3; }; done
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1966: $Q/cwd holds a tree"; exit 3; }
source $PYBIN/activate
export T1949_PROMPT=$Q/job/prompts/long.txt T1949_RUNG=79872
source $Q/job/unset.inc; unset MINIMAX_H3_WARMUP_SPLIT_VOICE T1949_PLAN T1956_CELLS T1949_FORWARDS QUIET_SH T1964_CELLS
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_LOWRES_UPSCALER=$UPS H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
export PYTHONPATH=$W:$B/ttnn:$B/tools T1949_IN=$IN T1949_VOICE=$VOICE T1949_SEEDS=43,46,44 T1964_PROMPTS=$Q/job/prompts
export MINIMAX_H3_MODEL_PATH=$MP T1966_NO_FRAMES=1
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
worst=0
for st in "$@"; do
  IFS=/ read -r F P FW CELLS SEC TAG NF <<< "$st"
  O=$Q/out/$L/$F-$P$FW${TAG:+-$TAG}; mkdir -p $O; rm -f $O/stop $O/failed $O/done; CUR=$O
  DL=$((JDL < $(date +%s) + SEC ? JDL : $(date +%s) + SEC)); left=$((DL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then touch $O/stopped; echo "T1966 $F-$P$FW: $left s left, nothing started"; [ $worst = 6 ] || worst=7; continue; fi
  if [ $F = card ]; then
    export TT_DIT_CACHE_DIR=$C/dit_cache H3_TRANSFORMER_FILE=$C/ref2va/as-v1t/v1t.safetensors
  else
    export TT_DIT_CACHE_DIR=$S/dit_cache H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
  fi
  export T1949_ROOT=$O T1949_DEADLINE=$DL T1949_PROC=$P T1966_FRAMES=${NF:-243}; if [ "${NF:-243}" = 243 ]; then export T1949_RUNG=79872; else export T1949_RUNG=0; fi
  if [ $P = voice ]; then export T1949_ARMS=v18 MINIMAX_H3_AUDIO_T_SHARD=1 T1964_CELLS=$CELLS; unset T1949_FORWARDS
  else export T1949_ARMS=p1 MINIMAX_H3_AUDIO_T_SHARD=0 T1949_FORWARDS=$FW; [ $FW != 31 ] || export T1949_ARMS=p31 T1949_FORWARDS=4; unset T1964_CELLS; export T1949_SEEDS=$CELLS; fi
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1949"
  echo "T1966 $L $F-$P$FW: $CELLS, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1966 $F-$P$FW: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^clip-.*[0-9]\.mp4$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then :; elif [ -e $O/failed ]; then worst=6; elif [ $worst != 6 ]; then worst=7; fi
done
echo "T1966 end after $(($(date +%s) - START)) s, worst $worst"
exit $worst
