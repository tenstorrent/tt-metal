#!/bin/bash
# Task 2010: one blx04 broker job = the stages named, one model load (one process) per stage; timing only.
# usage: run2010.sh <budget s, 150..570> <label> <model:arms:seeds>...   model: hf | hfx (hf + ErosMax fidelity/pin env) | v1t | v1p (v1t, plain defaults); arms hf8 (hf*), p4 (v1*)
# exit: 0 all stages done, 7 a stage stopped or out of time, 6 a stage failed, 3 a file is missing, 2 usage
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
S=/home/smarton/fasth3/data/t2001; Q=/home/smarton/fasth3/data/t2010; B=/home/smarton/fasth3/data/builds/91b739f8f40b
UPS=/home/sulphur/models/v1/upscaler.safetensors; V1T=/home/sulphur/models/v1/v1t.safetensors; Q7A=/home/sulphur/models/q7/q7a.safetensors
AD=/home/smarton/models/lightx2v-h3-turbo; LX=$AD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; HF=$AD/minimax_h3_hyperflow_8step_v1.0.safetensors
FL=/home/sulphur/models/hyperflow-flash  # serving's copy, read only (MINIMAX_H3_FLASH_PATH as served)
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2010.py; C=$S/dit_cache
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t2010: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t2010: no stage"; exit 2; }
for f in $DRV $Q/job/unset.inc $S/in/prompt.txt $S/in/first.png $S/in/last.png $B/build_Release/lib $MP $C/minimax-h3; do
  [ -e $f ] || { echo "t2010: missing $f"; exit 3; }
done
tree() { echo d9b4f57fe8db; }  # one tree for all arms: it differs from c3aa12b56948 in pipeline and policy only (sound, LCM defaults), not in the blocks
for st in "$@"; do
  m=${st%%:*}
  case $m in
    hf|hfx) need=$HF ;;
    v1t|v1p) need="$V1T $UPS" ;;
    *) echo "t2010: unknown model in $st"; exit 2 ;;
  esac
  w=$S/trees/$(tree $m)
  for f in $need $w/COMMIT; do [ -e $f ] || { echo "t2010: missing $f"; exit 3; }; done
  [ "$(cut -c1-12 $w/COMMIT)" = "$(tree $m)" ] || { echo "t2010: $w is not $(tree $m)"; exit 3; }
done
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t2010: cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$C T2010_IN=$S/in
MM="MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  M=${st%%:*}; R=${st#*:}; ARMS=${R%%:*}; SEEDS=${R#*:}
  O=$Q/out/$M; mkdir -p $O; CUR=$O; W=$S/trees/$(tree $M)
  miss=0; for a in ${ARMS//,/ }; do for s in ${SEEDS//,/ }; do [ -e $O/done-$M-$a-s$s.json ] || miss=1; done; done
  [ $miss = 1 ] || { echo "t2010: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t2010: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_LOWRES_STEPS $MM
  unset MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT T2010_ADAPTER T2010_FLASH
  export T2010_KIND=plain
  EM="MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi"
  HFE="T2010_KIND=turbo T2010_ADAPTER=$HF MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LOWRES_STEPS=0"
  V1E="H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T MINIMAX_H3_LOWRES_UPSCALER=$UPS"
  case $M in
    hf) export $HFE ;;           # HyperFlow as served: base H3 weights + adapter, the tree's full-checkpoint defaults (HiFi2, accurate pins)
    hfx) export $HFE $EM ;;      # HyperFlow with ErosMax's served fidelity and pin switches
    v1t) export $V1E $EM ;;      # ErosMax v1t as served (the env of tt-project/t1995/run1995.sh)
    v1p) export $V1E ;;          # ErosMax v1t with the tree's plain defaults (no fidelity or pin switches)
  esac
  export PYTHONPATH=$W:$B/ttnn:$B/tools T2010_ROOT=$O T2010_DEADLINE=$JDL T2010_ARMS=$ARMS T2010_SEEDS=$SEEDS T2010_LABEL=$M
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2010"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t2010: $st: start, $left s left, tree $(tree $M), log $RUNLOG"
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t2010: $st: done"; echo "$(tree $M) $L ${BROKER_JOB_ID:-}" > $O/tree-$M.txt
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t2010: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t2010: $st: failed (rc $r)"; RC=6; fi
done
echo "t2010: job $L exit $RC after $(( $(date +%s) - START )) s"
exit $RC
