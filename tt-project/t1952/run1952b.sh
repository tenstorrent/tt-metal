#!/bin/bash
# Task 1952, body of one blx04 broker job: bash run1952b.sh <budget s> <label> <build|run> <card-file arms or -> <hybrid arms or -> [check]
# Modelled on task 1947's run1947.sh: the same build, tree (the ltx-rt tip c43101b15110 kept in data/t1942/tree),
# serving flags, voice B and module caches (read in place from data/t1942); outputs go to data/t1952.
# build: the DiT cache leaf of the card's ref2va file, with the resumable writer (drive1952b.py); a job that runs out
#        of time ends with 7 and the next one goes on.
# run:   the voice process (ref2va) with the card's file (out/<label>-r/voice), then with the served hybrid v1t
#        (out/<label>-a/voice): both in one job, so the seconds of a clip stand beside each other from the same job.
# The card's file is read through a link named v1t.safetensors: the tree's ErosMax fast tables are keyed by the stem.
# Exit: 0 every clip is saved (or the leaf is built), 7 stopped or out of time (send again), 6 failed, 3 a file is
# missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; MODE=${3:?build|run}; RARMS=${4:?card-file arms or -}; AARMS=${5:?hybrid arms or -}; CHECK=${6:--}
Q=/home/smarton/fasth3/data/t1952; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
W=$T/tree; IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1; VOICE=$T/in/voiceB-ref.wav
CARD=$Q/ref2va/as-v1t/v1t.safetensors; SCENE=/home/smarton/fasth3/private/voice-ref/set-woman
RLEAF=$Q/dit_cache/minimax-h3/comfy_pruned_v1t_40222934056_resident_adaln
ALEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1952: budget $BUDGET is outside 150..570"; exit 2; }
case $MODE in build) DRV=$Q/job/drive1952b.py; K=test_t1952b ;; run) DRV=$Q/job/drive1952.py; K=test_t1952 ;; *) echo "T1952: mode $MODE"; exit 2 ;; esac
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors $CARD \
    $V/upscaler.safetensors $VOICE $ALEAF/proj_in.weight.tensorbin $Q/dit_cache/minimax-h3/text_encoder $T/job/unset.inc $SCENE/first.jpg; do
  [ -e $f ] || { echo "T1952: missing $f"; exit 3; }
done
[ "$(stat -L -c %s $CARD)" = 40222934056 ] || { echo "T1952: $CARD is not the card's file by its size"; exit 3; }
if [ $MODE = run ] && [ "$RARMS" != - ] && ! ls $RLEAF/*/proj_in.weight.tensorbin > /dev/null 2>&1; then echo "T1952: the card file's leaf is not built: $RLEAF"; exit 3; fi
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1952: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1952_IN=$IN T1952_VOICE=$VOICE T1952_DEADLINE=$DL T1952_SEEDS=42,43,44 T1952_SCENE=$SCENE T1952_JOB=$JOB
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k $K"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1952_ROOT=$Q/out/check T1952_PROC=voice T1952_ARMS=st H3_TRANSFORMER_FILE=$CARD TT_DIT_CACHE_DIR=$Q/dit_cache exec $PYT --collect-only -q; fi
STOP=0; PID=; OUTS=
trap 'STOP=1; for o in $OUTS; do touch $o/stop 2>/dev/null; done' TERM INT
run_proc() {  # <r|a|build> <arms> <deadline>
  local P=$1 A=$2 D=$3 O=$Q/out/$L-$1/voice FILE=$CARD CACHE=$Q/dit_cache FIN=done
  [ "$A" = - ] && return 0
  [ $P = a ] && { FILE=$V/v1t.safetensors; CACHE=$T/dit_cache; }
  [ $P = build ] && { O=$Q/out/build; FIN=built; }
  mkdir -p $O; OUTS="$OUTS $O"
  [ -e $O/$FIN ] && [ "$(cat $O/done.arms 2>/dev/null)" = "$A" ] && return 0
  rm -f $O/stop $O/failed $O/done $O/built $O/stopped
  local left=$((D - $(date +%s)))
  [ $left -ge 120 ] || { touch $O/stopped; return 7; }
  echo "T1952 $L/$P: arms $A, file $FILE, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  local WARM= EXTRA=
  case ",$A," in *,st,* | *,sd-af,* | *,wo-af,*) WARM="MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=3" ;; esac
  [ $P = build ] && { WARM=; EXTRA=1; }
  local RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && T1952_ROOT=$O T1952_PROC=voice T1952_ARMS=$A T1952_DEADLINE=$D T1952_FIRST_S=75 H3_TRANSFORMER_FILE=$FILE TT_DIT_CACHE_DIR=$CACHE \
      T1588_BUILD=$EXTRA MINIMAX_H3_WARMUP_SPLIT_VOICE="$WARM" \
      timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; local r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1952 $L/$P: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^audio-.*\.npy$'), $FIN=$([ -e $O/$FIN ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1588|T1952 ROW" $RUNLOG | tail -n 6 | cut -c1-300
  tail -n 12 $RUNLOG | cut -c1-300
  [ -e $O/$FIN ] && { echo "$A" > $O/done.arms; return 0; }
  { [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && return 7
  [ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && return 7
  return 6
}
if [ $MODE = build ]; then
  run_proc build leaf $DL; r1=$?; r2=0
else
  # the card-file process gets the time up to the point where the hybrid process still has its 150 s
  RDL=$((DL - 150)); [ "$AARMS" = - ] && RDL=$DL
  run_proc r "$RARMS" $RDL; r1=$?
  r2=0; [ $STOP = 1 ] || { run_proc a "$AARMS" $DL; r2=$?; }
fi
echo "T1952 end after $(($(date +%s) - START)) s, first rc $r1, second rc $r2"
{ [ $r1 = 6 ] || [ $r2 = 6 ]; } && exit 6
[ $r1 = 0 ] && [ $r2 = 0 ] && exit 0
exit 7
