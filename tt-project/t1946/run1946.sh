#!/bin/bash
# Task 1946, body of one blx04 broker job: bash run1946.sh <budget s> <label> - v-start,v-text [check]
# A copy of task 1942's run1942.sh: same tree (c43101b15110, kept in data/t1942/tree), build, weights, DiT cache and voice B;
# outputs go to data/t1946. The voice process only (arms v-start and v-text).
# ErosMax fast (v1t) on the ltx-rt tip tree c43101b15110 (build 91b739f8f40b), the Momo start+end picture job (10 s
# 1344x768), seeds 42-44. Two processes one after the other in this job (a pipeline's task is a load-time property:
# plain arms on t2va, voice arms on ref2va), one label folder per job series; a saved clip is not rendered again.
# A 6th argument names another voice file (5th: check or -).
# Exit: 0 every clip is saved, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; PARMS=${3:?plain arms or -}; VARMS=${4:?voice arms or -}; CHECK=${5:--}; VOICEFILE=${6:-}
Q=/home/smarton/fasth3/data/t1946; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b; DRV=$Q/job/drive1946.py
W=$T/tree
# label prefix picks the tree: s- = served tree 54bc1bd94258 (build a29b7b89691c), o- = the 12-13 tree a03c58046a92 (build 7521c0d87053)
case "$L" in
  s-*) W=$Q/tree-54bc1bd94258; B=/home/smarton/fasth3/data/builds/a29b7b89691c ;;
  o-*) W=$Q/tree-a03c58046a92; B=/home/smarton/fasth3/data/builds/7521c0d87053 ;;
esac
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
VOICE=${VOICEFILE:-$T/in/voiceB-ref.wav}
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1946: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors \
    $V/upscaler.safetensors $VOICE $LEAF/proj_in.weight.tensorbin $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc; do
  [ -e $f ] || { echo "T1946: missing $f"; exit 3; }
done
mkdir -p $Q/cwd $Q/tmp $Q/out/$L
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1946: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1946_IN=$IN T1946_VOICE=$VOICE T1946_DEADLINE=$DL T1946_SEEDS=42,43,44
case "$L" in c-home*) export T1946_SCENE=$Q/scenes/home ;; c-vd*) export T1946_SCENE=$Q/scenes/vd ;; esac  # task 1946 follow-up: 1942's scene, the woman with a voice-describing prompt
if [[ "$VARMS" == *-af* || "$VARMS" == *-al* ]]; then export T1946_SCENE=${T1946_SCENE:-/home/smarton/fasth3/private/voice-ref/set-woman}; [ -e $T1946_SCENE/first.jpg ] || { echo "T1946: missing $T1946_SCENE/first.jpg"; exit 3; }; fi
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1946"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1946_ROOT=$Q/out/$L/check T1946_PROC=plain T1946_ARMS=p83 exec $PYT --collect-only -q; fi
STOPPED=0; STOP=0; rc=0; PID=
trap 'STOP=1; for p in plain voice; do touch $Q/out/$L/$p/stop 2>/dev/null; done' TERM INT
run_proc() {  # <proc> <arms> <deadline>
  local P=$1 A=$2 D=$3 O=$Q/out/$L/$1
  [ "$A" = - ] && return 0
  mkdir -p $O; [ -e $O/done ] && [ -z "$(for a in ${A//,/ }; do for s in 42 43 44; do [ -e $O/done-$a-s$s.json ] || echo x; done; done)" ] && return 0
  rm -f $O/stop $O/failed $O/done
  local left=$((D - $(date +%s)))
  [ $left -ge 120 ] || { touch $O/stopped; return 7; }
  echo "T1946 $L/$P: arms $A, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  local WARM=
  case ",$A," in *,vs,*) WARM="MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=3" ;; esac
  [ $P = voice ] || WARM=
  local RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && T1946_ROOT=$O T1946_PROC=$P T1946_ARMS=$A T1946_DEADLINE=$D MINIMAX_H3_WARMUP_SPLIT_VOICE="$WARM" \
      timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; local r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1946 $L/$P: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^frames-.*[0-9]\.npy$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  tail -n 12 $RUNLOG | cut -c1-300
  [ -e $O/done ] && return 0
  { [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && return 7
  [ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && return 7
  return 6
}
# the plain process gets the time up to the point where the voice process still has its 300 s
PDL=$((DL - 300)); [ "$VARMS" = - ] && PDL=$DL
run_proc plain "$PARMS" $PDL; r1=$?
r2=0; [ $STOP = 1 ] || { run_proc voice "$VARMS" $DL; r2=$?; }
echo "T1946 end after $(($(date +%s) - START)) s, plain rc $r1, voice rc $r2"
{ [ $r1 = 6 ] || [ $r2 = 6 ]; } && exit 6
[ $r1 = 0 ] && [ $r2 = 0 ] && exit 0
exit 7
