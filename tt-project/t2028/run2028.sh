#!/bin/bash
# Task 2028 (the kit of task 2001, on Harry's clip at 5 s): one blx04 broker job = the stages named, one model load (one process) per stage.
# usage: run2028.sh <budget s, 150..570> <label> <model:arms:seeds>...
#   model: v1t (ErosMax fast file, on the fix head d9b4f57fe8db) | q7a (old 10Eros) | base (full H3) |
#          lx (LightX2V first + last adapter on base) | hf (HyperFlow adapter on base); all but v1t on the serve line c3aa12b56948
# exit: 0 all stages done, 7 a stage stopped or out of time, 6 a stage failed, 3 a file is missing, 2 usage
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
Q=/home/smarton/fasth3/data/t2028; B=/home/smarton/fasth3/data/builds/91b739f8f40b
UPS=/home/sulphur/models/v1/upscaler.safetensors; V1T=/home/sulphur/models/v1/v1t.safetensors; Q7A=/home/sulphur/models/q7/q7a.safetensors
AD=/home/smarton/models/lightx2v-h3-turbo; LX=$AD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; HF=$AD/minimax_h3_hyperflow_8step_v1.0.safetensors
FL=/home/sulphur/models/hyperflow-flash  # serving's copy, read only (MINIMAX_H3_FLASH_PATH as served)
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2028.py; C=$Q/dit_cache
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t2028: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t2028: no stage"; exit 2; }
for f in $DRV $Q/job/unset.inc $Q/in/prompt.txt $Q/in/first.png $Q/in/last.png $B/build_Release/lib $MP $C/minimax-h3; do
  [ -e $f ] || { echo "t2028: missing $f"; exit 3; }
done
tree() { case $1 in v1t) echo d9b4f57fe8db ;; *) echo c3aa12b56948 ;; esac; }
for st in "$@"; do
  m=${st%%:*}
  case $m in
    base) need= ;;
    v1t) need="$V1T $UPS" ;;
    q7a) need=$Q7A ;;
    lx) need=$LX ;;
    hf) need=$HF ;;
    fl) need=$FL/fl2va_bf16/config.json ;;
    *) echo "t2028: unknown model in $st"; exit 2 ;;
  esac
  w=$Q/trees/$(tree $m)
  for f in $need $w/COMMIT; do [ -e $f ] || { echo "t2028: missing $f"; exit 3; }; done
  [ "$(cut -c1-12 $w/COMMIT)" = "$(tree $m)" ] || { echo "t2028: $w is not $(tree $m)"; exit 3; }
done
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t2028: cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$C T2028_IN=$Q/in
MM="MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  M=${st%%:*}; R=${st#*:}; ARMS=${R%%:*}; SEEDS=${R#*:}
  O=$Q/out/$M; mkdir -p $O; CUR=$O; W=$Q/trees/$(tree $M)
  miss=0; for a in ${ARMS//,/ }; do for s in ${SEEDS//,/ }; do [ -e $O/done-$a-s$s.json ] || miss=1; done; done
  [ $miss = 1 ] || { echo "t2028: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t2028: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_LOWRES_STEPS $MM
  unset MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT T2028_ADAPTER T2028_FLASH
  export T2028_KIND=plain
  case $M in
    base) : ;;  # base H3 weights, the tree's full-checkpoint defaults (HiFi2), as serving builds 'h3'
    v1t) export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T MINIMAX_H3_LOWRES_UPSCALER=$UPS
         export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
    q7a) export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$Q7A MINIMAX_H3_LOWRES_STEPS=0 ;;
    lx) export T2028_KIND=turbo T2028_ADAPTER=$LX MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0 MINIMAX_H3_LOWRES_STEPS=0 ;;
    hf) export T2028_KIND=turbo T2028_ADAPTER=$HF MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LOWRES_STEPS=0 ;;
    fl) export T2028_KIND=flash T2028_FLASH=$FL ;;  # HyperFlow Flash's own weights, no adapter, no shift keys
  esac
  export PYTHONPATH=$W:$B/ttnn:$B/tools T2028_ROOT=$O T2028_DEADLINE=$JDL T2028_ARMS=$ARMS T2028_SEEDS=$SEEDS
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2028"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t2028: $st: start, $left s left, tree $(tree $M), log $RUNLOG"
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t2028: $st: done"; echo "$(tree $M) $L ${BROKER_JOB_ID:-}" > $O/tree-$ARMS.txt
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t2028: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t2028: $st: failed (rc $r)"; RC=6; fi
done
echo "t2028: job $L exit $RC after $(( $(date +%s) - START )) s"
exit $RC
